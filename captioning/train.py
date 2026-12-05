"""Manifest-driven RSCC training; original Chg2Cap modules, no automatic test access.

Large runs require explicit opt-in. This entry point never downloads data/weights.
"""

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.utils.data import DataLoader

from data.RSCC.rscc import RSCCDataset, build_vocab, sha256_file, validate_splits
from model.model_encoder import Encoder, AttentiveEncoder
from model.model_decoder import DecoderTransformer
from captioning.common import assert_disjoint
from captioning.losses import batch_loss, validation_loss
from captioning.common import check_image_hashes, write_json
from captioning.text_metrics import repetition
from captioning.resume import (validate_resume, restore_training, require_disk_space,
                              random_states, RemainingBatches, DeferredStop,
                              TrainingPause, stoppable_batches, atomic_checkpoint,
                              validate_best_source)


def generate_rows(encoder, attentive, decoder, dataset, indices, vocab):
    encoder.eval()
    attentive.eval()
    decoder.eval()
    inverse = {i: w for w, i in vocab.items()}
    output = []
    with torch.no_grad():
        for i in indices:
            before, after, _, _, _, _, name = dataset[i]
            a, b = encoder(before.unsqueeze(0).cuda(), after.unsqueeze(0).cuda())
            a, b = attentive(a, b)
            ids = decoder.sample(a, b, k=1)
            words = [inverse[j] for j in ids if j not in (0, 2, 3)]
            row = dataset.records[i]
            output.append({'id': name, 'split': row['split'], 'before': row['before'], 'after': row['after'],
                           'reference': row['caption'], 'prediction': ' '.join(words), 'generated_token_ids': ids,
                           'ended_with_eos': ids[-1] == 3, 'output_cap_reached': ids[-1] != 3,
                           'repetition': repetition(words)})
    return output


def run_training(models, optimizer, datasets, vocab, cfg, output, generator,
                 resume_state=None, selected_source=None, cuda=True):
    """Batch-boundary checkpoints; real main uses GPU, tests use tiny CPU models.

    Only completed training updates advance the cursor. Pausing validation
    restarts validation (not training) next time. Only a COMPLETE validation can
    select best.pth or advance patience. No test dataset is ever passed here.
    """
    encoder, attentive, decoder = models
    params = [p for model in (attentive, decoder) for p in model.parameters()]
    loop = {'epoch': 1, 'phase': 'train', 'order': None, 'next_sample': 0,
            'batches': 0, 'total_loss': 0., 'token_count': 0, 'history': [],
            'best_loss': math.inf, 'stale': 0, 'best_checkpoint': None}
    step, prior_wall, best_hash = 0, 0., None
    if resume_state:
        restore_training(resume_state, models, optimizer, generator, cuda=cuda)
        step = resume_state['steps']
        if resume_state.get('session_schema') == 2:
            loop = resume_state['loop']
            prior_wall = resume_state['training_wall_seconds']
        else:
            # Historical resume remains epoch-boundary only and keeps its
            # original code/hash requirements; never infer a partial cursor.
            old = json.loads((selected_source.parent / 'history.json').read_text())
            loop.update(epoch=resume_state['epoch'] + 1,
                        history=[h for h in old if h['epoch'] <= resume_state['epoch']],
                        best_loss=resume_state['validation_loss'],
                        best_checkpoint={'epoch': resume_state['epoch'], 'steps': step,
                                         'validation_loss': resume_state['validation_loss']})
        if selected_source:
            shutil.copy2(selected_source, output / 'best.pth')
            best_hash = sha256_file(output / 'best.pth')
        write_json(output / 'history.json', loop['history'])
        print(json.dumps({'status':'resumed', 'epoch':loop['epoch'], 'phase':loop['phase'],
                          'next_sample':loop['next_sample'], 'restored_steps':step,
                          'max_train_seconds_this_session':cfg['max_train_seconds']}), flush=True)
    initial_step, initial_epochs = step, len(loop['history'])
    # A pause before the first validation still needs an empty, valid history
    # beside last.pth so the normal resume command can verify it.
    write_json(output / 'history.json', loop['history'])
    last_saved = time.monotonic()
    val_loader = DataLoader(datasets['val'], batch_size=cfg['batch_size'], shuffle=False,
                           num_workers=0, generator=torch.Generator().manual_seed(cfg['seed']))
    reason = 'epoch_limit'

    with DeferredStop(cfg['max_train_seconds']) as stop:
        print(json.dumps({'status':'training_started', 'checkpoint_minutes':cfg['checkpoint_minutes'],
                          'pause_policy':'Ctrl+C/SIGTERM: finish current update, save last.pth, then exit.'}), flush=True)
        def snapshot(role):
            completed = loop['history'][-1] if loop['history'] else None
            # At an epoch boundary the weights match the completed epoch;
            # otherwise last is resumable but MUST NOT be evaluated as best.
            full = loop['phase'] == 'train' and loop['order'] is None and completed is not None
            return dict(session_schema=2, checkpoint_role=role,
                encoder_dict=encoder.state_dict(), encoder_trans_dict=attentive.state_dict(),
                decoder_dict=decoder.state_dict(), optimizer_dict=optimizer.state_dict(),
                epoch=completed['epoch'] if full else loop['epoch'], steps=step,
                validation_loss=completed['val_loss'] if completed else None,
                config=cfg, vocab=vocab, full_epoch=full, loop=dict(loop),
                best_checkpoint_sha256=best_hash,
                training_wall_seconds=prior_wall + time.monotonic() - stop.started,
                **random_states(generator, cuda=cuda))

        def save_last():
            nonlocal last_saved
            atomic_checkpoint(output / 'last.pth', snapshot('last'))
            last_saved = time.monotonic()
            print(json.dumps({'status':'last_checkpoint_saved', 'epoch':loop['epoch'],
                'phase':loop['phase'], 'steps':step, 'next_sample':loop['next_sample']}), flush=True)

        try:
            while loop['epoch'] <= cfg['epochs']:
                if stop.requested():
                    reason = stop.reason
                    break
                if loop['stale'] >= cfg['patience']:
                    reason = 'validation_patience'
                    break
                if loop['phase'] == 'train':
                    encoder.eval()
                    attentive.train()
                    decoder.train()
                    if loop['order'] is None:
                        loop['order'] = torch.randperm(len(datasets['train']), generator=generator)
                    sampler = RemainingBatches(loop['order'], loop['next_sample'], cfg['batch_size'])
                    # A separate generator isolates DataLoader's iterator seed
                    # from dropout/global RNG and the saved shuffle RNG.
                    loader = DataLoader(datasets['train'], batch_sampler=sampler, num_workers=0,
                        generator=torch.Generator().manual_seed(cfg['seed'] + loop['epoch']))
                    for batch in loader:
                        if stop.requested():
                            break
                        optimizer.zero_grad(set_to_none=True)
                        loss, n = batch_loss(encoder, attentive, decoder, batch)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                        optimizer.step()
                        if cuda:
                            torch.cuda.synchronize()
                        # Commit AFTER Adam and device synchronization. Signal
                        # handlers only set a flag, so this cannot be half-counted.
                        step += 1
                        loop['batches'] += 1
                        loop['next_sample'] = min(len(datasets['train']),
                                                 loop['next_sample'] + cfg['batch_size'])
                        loop['total_loss'] += loss.item() * n
                        loop['token_count'] += n
                        if step % 25 == 0:
                            progress = {'epoch':loop['epoch'], 'steps':step, 'last_loss':loss.item(),
                                        'wall_seconds':time.monotonic() - stop.started}
                            write_json(output / 'progress.json', progress)
                            print(json.dumps(progress), flush=True)
                        if time.monotonic() - last_saved >= cfg['checkpoint_minutes'] * 60:
                            save_last()
                    if loop['next_sample'] == len(datasets['train']):
                        loop['phase'] = 'validate'
                    if stop.requested():
                        reason = stop.reason
                        break
                # Interrupted validation is safely restarted on the next session.
                try:
                    val_loss = validation_loss(encoder, attentive, decoder,
                                               stoppable_batches(val_loader, stop))
                except TrainingPause:
                    reason = stop.reason
                    break
                if stop.requested():
                    reason = stop.reason
                    break
                epoch = loop['epoch']
                entry = {'epoch':epoch, 'steps':step, 'batches':loop['batches'], 'full_epoch':True,
                         'train_loss':loop['total_loss'] / loop['token_count'], 'val_loss':val_loss,
                         'wall_seconds':prior_wall + time.monotonic() - stop.started}
                if not math.isfinite(val_loss):
                    raise RuntimeError('Non-finite validation loss')
                loop['history'].append(entry)
                improved = val_loss < loop['best_loss']
                if improved:
                    loop['best_loss'], loop['stale'] = val_loss, 0
                    loop['best_checkpoint'] = {'epoch':epoch, 'steps':step, 'validation_loss':val_loss}
                else:
                    loop['stale'] += 1
                loop.update(epoch=epoch + 1, phase='train', order=None, next_sample=0,
                            batches=0, total_loss=0., token_count=0)
                write_json(output / 'history.json', loop['history'])
                print(json.dumps(entry), flush=True)
                if improved:
                    atomic_checkpoint(output / 'best.pth', snapshot('best'))
                    best_hash = sha256_file(output / 'best.pth')
                # Always keep the latest epoch even if it was NOT the best.
                save_last()
                if loop['stale'] >= cfg['patience']:
                    reason = 'validation_patience'
                    break
                if not stop.requested() and (epoch in (1, 3, 5) or epoch % 5 == 0):
                    probes = generate_rows(encoder, attentive, decoder, datasets['val'],
                                          range(min(4, len(datasets['val']))), vocab)
                    write_json(output / f'val-probes-epoch-{epoch:03d}.json', probes)
            if loop['stale'] >= cfg['patience']:
                reason = 'validation_patience'
            elif loop['epoch'] > cfg['epochs']:
                reason = 'epoch_limit'
            elif stop.reason:
                reason = stop.reason
            # Covers manual pauses, budget exhaustion and even a pause before
            # the first full epoch; best may legitimately not exist yet.
            save_last()
        except BaseException:
            # A runtime/device error may have happened inside Adam. Do NOT save
            # uncertain live weights; leave the last committed checkpoint intact.
            reason = 'error_or_interrupt'
            raise
        finally:
            elapsed = time.monotonic() - stop.started
            write_json(output / 'training_budget.json', {
                'wall_seconds_including_validation_and_saving':elapsed,
                'cumulative_training_wall_seconds':prior_wall + elapsed,
                'limit_seconds':cfg['max_train_seconds'], 'steps':step, 'stop_reason':reason})
    selected = loop['best_checkpoint']
    predictions = []
    paused = reason in ('user_interrupt', 'user_terminate', 'time_budget')
    if selected and not paused and not stop.reason and not cfg['skip_final_generation']:
        state = torch.load(output / 'best.pth', map_location='cpu', weights_only=True)
        attentive.load_state_dict(state['encoder_trans_dict'], strict=True)
        decoder.load_state_dict(state['decoder_dict'], strict=True)
        del state
        predictions = generate_rows(encoder, attentive, decoder, datasets['val'],
                                    range(len(datasets['val'])), vocab)
        write_json(output / 'validation_predictions.json', predictions)
    result = {'status':'paused' if paused else 'completed', 'training_steps':step,
              'epochs_executed':len(loop['history']) - initial_epochs,
              'epochs_completed_total':len(loop['history']),
              'selected_epoch':selected['epoch'] if selected else None,
              'selected_step':selected['steps'] if selected else None,
              'best_validation_loss':loop['best_loss'] if selected else None,
              'training_wall_seconds':elapsed, 'cumulative_training_wall_seconds':prior_wall + elapsed,
              'stop_reason':reason, 'test_evaluated':False, 'session_training_steps':step-initial_step,
              'final_generation_skipped':cfg['skip_final_generation'] or paused or stop.reason is not None,
              'validation_predictions':len(predictions), 'checkpoint_sha256':best_hash,
              'last_checkpoint_sha256':sha256_file(output / 'last.pth'),
              'resume_phase':loop['phase'], 'resume_epoch':loop['epoch'],
              'resume_next_sample':loop['next_sample'],
              'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated() if cuda else 0}
    write_json(output / 'result.json', result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--image-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--max-train-seconds', type=float, default=1200)
    parser.add_argument('--patience', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--generation-limit', type=int, default=128)
    parser.add_argument('--allow-large-run', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--resume', type=Path, help='Resume last.pth (latest cursor) or best.pth into a NEW output directory')
    parser.add_argument('--checkpoint-minutes', type=float, default=15,
                        help='Save latest committed batch at this interval, plus every epoch/pause')
    parser.add_argument('--skip-final-generation', action='store_true', help='Save weights/results without generating every validation caption at the end')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists; choose a new run directory')
    if not 1 <= args.epochs <= 1000 or not 120 <= args.max_train_seconds <= 604800:
        parser.error('Require 1..1000 epochs and 120..604800 seconds')
    if not 1 <= args.batch_size <= 32 or not 1 <= args.patience <= 1000 or not 8 <= args.generation_limit <= 551:
        parser.error('Invalid batch size, patience or output limit')
    if not math.isfinite(args.checkpoint_minutes) or not 1 <= args.checkpoint_minutes <= 120:
        parser.error('Checkpoint interval must be 1..120 minutes')
    rows = [json.loads(l) for l in (args.prepared / 'manifest.jsonl').read_text().splitlines()]
    validate_splits(rows)
    assert_disjoint(rows)
    if (len(rows) > 1000 or args.max_train_seconds > 1800 or args.epochs > 50) and not args.allow_large_run:
        parser.error('Large run requires explicit --allow-large-run')
    vocab = json.loads((args.prepared / 'vocab.json').read_text())
    audit = json.loads((args.prepared / 'audit.json').read_text())
    if vocab != build_vocab([r for r in rows if r['split'] == 'train']):
        parser.error('Vocabulary is not exclusively derived from training')
    # Test rows participate in overlap checks only. Their images and captions are not evaluated.
    active = [r for r in rows if r['split'] in ('train', 'val')]
    check_image_hashes(active, args.image_root)
    datasets = {s: RSCCDataset(args.prepared / 'manifest.jsonl', args.image_root, vocab, s, audit['max_length'])
                for s in ('train', 'val')}
    resume_state = None
    resume_sha256 = None
    selected_source = None
    if args.resume:
        if args.resume.name not in ('best.pth','last.pth'):
            parser.error('Resume accepts best.pth/last.pth, not temporary files')
        resume_state = torch.load(args.resume, map_location='cpu', weights_only=True)
        if args.resume.name == 'last.pth' and resume_state.get('session_schema') != 2:
            parser.error('Legacy last.pth has no batch cursor; use its original full-epoch best/source')
        resume_cfg = {'manifest_sha256': sha256_file(args.prepared / 'manifest.jsonl'),
                      'vocab_sha256': sha256_file(args.prepared / 'vocab.json'),
                      'max_length': audit['max_length'], 'batch_size': args.batch_size, 'seed': args.seed,
                      'patience':args.patience, 'generation_limit':args.generation_limit,
                      'train_pairs':len(datasets['train'])}
        validate_resume(resume_state, vocab, resume_cfg, args.epochs)
        old_history = json.loads((args.resume.parent / 'history.json').read_text())
        if resume_state.get('session_schema') == 2:
            saved_history = resume_state['loop']['history']
            if old_history[:len(saved_history)] != saved_history:
                parser.error('Checkpoint/history mismatch')
        else:
            saved_epoch = next(h for h in old_history if h['epoch'] == resume_state['epoch'])
            if not saved_epoch['full_epoch'] or saved_epoch['steps'] != resume_state['steps'] or saved_epoch['val_loss'] != resume_state['validation_loss']:
                parser.error('Source checkpoint/history mismatch or partial epoch')
        for path in ('model/model_encoder.py', 'model/model_decoder.py', 'data/RSCC/rscc.py'):
            if sha256_file(path) != resume_state['config']['code_sha256'][path]:
                parser.error('Resume model/loader/loss source changed: ' + path)
        # New checkpoints must match the active loss/optimizer implementation.
        for path in ('captioning/losses.py', 'captioning/resume.py'):
            expected = resume_state['config']['code_sha256'].get(path)
            if expected and sha256_file(path) != expected:
                parser.error('Resume implementation changed: ' + path)
        if resume_state.get('session_schema') == 2:
            if resume_state['config'].get('torch') != str(torch.__version__) or resume_state['config'].get('rocm') != torch.version.hip:
                parser.error('Session Torch/ROCm environment changed')
            for path, expected in resume_state['config']['code_sha256'].items():
                if sha256_file(path) != expected:
                    parser.error('Session source changed: ' + path)
        # Historical checkpoints require their original source files for hash checks.
        if 'captioning/losses.py' not in resume_state['config']['code_sha256']:
            for path in ('scripts/run_rscc_pilot.py', 'scripts/train_rscc.py'):
                expected = resume_state['config']['code_sha256'].get(path)
                if not expected or sha256_file(path) != expected:
                    parser.error('Legacy resume source missing or changed: ' + path)
        resume_sha256 = sha256_file(args.resume)
        selected_source = validate_best_source(resume_state, args.resume)
        require_disk_space(args.output.parent, args.resume.stat().st_size, copies=3)
    if args.check_only:
        print(json.dumps({'status': 'inputs_validated_no_training', 'train': len(datasets['train']),
                          'val': len(datasets['val']), 'test_evaluated': False, 'vocab_size': len(vocab),
                          'resume_epoch': resume_state['epoch'] if resume_state else None}))
        return
    if not torch.cuda.is_available():
        parser.error('GPU not accessible from this execution environment')
    if resume_state and resume_state.get('session_schema') == 2 and resume_state['config'].get('gpu') != torch.cuda.get_device_name(0):
        parser.error('Session GPU changed; exact continuation not validated')
    cached = Path(torch.hub.get_dir()) / 'checkpoints/resnet101-63fe2227.pth'
    if not cached.is_file():
        parser.error('Cached ResNet101 weights required; downloads disabled')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    generator = torch.Generator().manual_seed(args.seed)
    args.output.mkdir(parents=True)
    code = ['captioning/train.py', 'captioning/resume.py', 'captioning/losses.py',
            'captioning/common.py', 'captioning/text_metrics.py',
            'data/RSCC/rscc.py', 'model/model_encoder.py', 'model/model_decoder.py']
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    cfg.update({'torch': str(torch.__version__), 'rocm': torch.version.hip, 'gpu': torch.cuda.get_device_name(0),
                'max_length': audit['max_length'], 'vocab_size': len(vocab), 'learning_rate': .0001,
                'architecture': 'Original ResNet101 + 3 attentive layers + 1 decoder layer, 8 heads, dropout .1',
                'initialization': 'Cached ImageNet ResNet frozen/eval; attentive encoder and decoder random; no diagnostic checkpoint.',
                'selection': 'Minimum cross-entropy on all validation rows; patience measured in epochs.',
                'session_schema':2, 'train_pairs':len(datasets['train']),
                'batch_order':'Explicit saved permutation/cursor; num_workers=0 and private loader RNG.',
                'test_policy': 'Never evaluated by this script.', 'image_size': 256,
                'normalization': 'ImageNet RGB', 'optimizer': 'Adam', 'grad_clip': 1.,
                'manifest_sha256': sha256_file(args.prepared / 'manifest.jsonl'),
                'vocab_sha256': sha256_file(args.prepared / 'vocab.json'),
                'resnet_weights_sha256': sha256_file(cached), 'code_sha256': {p: sha256_file(p) for p in code}})
    if resume_state:
        cfg.update({'initialization': 'Restored model, Adam, RNG and saved cursor/patience; legacy checkpoints at epoch boundary only.',
                    'resume_sha256': resume_sha256, 'resume_epoch': resume_state['epoch'],
                    'resume_step': resume_state['steps'], 'budget_scope': 'New session only; historical updates excluded from elapsed time.'})
    write_json(args.output / 'config.json', cfg)
    for path in code:
        dest = args.output / 'source_snapshot' / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    for name in ('manifest.jsonl', 'vocab.json', 'audit.json'):
        shutil.copy2(args.prepared / name, args.output / name)
    encoder = Encoder('resnet101').cuda().eval()
    encoder.fine_tune(False)
    attentive = AttentiveEncoder(3, [16, 16, 2048], 8, 512, 2048, .1).cuda()
    decoder = DecoderTransformer(2048, 2048, len(vocab), audit['max_length'], vocab, 8, 1, .1).cuda()
    decoder.max_lengths = args.generation_limit
    params = list(attentive.parameters()) + list(decoder.parameters())
    optimizer = torch.optim.Adam(params, lr=.0001)
    run_training((encoder, attentive, decoder), optimizer, datasets, vocab, cfg,
                 args.output, generator, resume_state, selected_source)


if __name__ == '__main__':
    main()
