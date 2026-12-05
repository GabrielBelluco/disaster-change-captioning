"""Bounded Chg2Cap training and held-out generation for the local RSCC pilot.

The original model classes are used unchanged. This is not the RSCC benchmark.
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
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader

from data.RSCC.rscc import RSCCDataset, SPECIAL_TOKENS, sha256_file, tokenize
from model.model_encoder import Encoder, AttentiveEncoder
from model.model_decoder import DecoderTransformer
from scripts.prepare_rscc_pilot import assert_disjoint


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    temporary.replace(path)


def trim_padding(tokens, lengths):
    """Remove batch padding only: every reference token, including END, remains."""
    maximum = int(lengths.max())
    if maximum > tokens.shape[1] or int(lengths.min()) < 2:
        raise ValueError('Invalid caption lengths')
    return tokens[:, :maximum]


def prepare_inputs(batch):
    before, after, _, _, tokens, lengths, names = batch
    return before.cuda(), after.cuda(), trim_padding(tokens, lengths).cuda(), lengths.cuda(), names


def batch_loss(encoder, attentive, decoder, batch):
    before, after, tokens, lengths, _ = prepare_inputs(batch)
    with torch.no_grad():
        a, b = encoder(before, after)
    a, b = attentive(a, b)
    scores, captions, decoding_lengths, _ = decoder(a, b, tokens, lengths)
    scores = pack_padded_sequence(scores, decoding_lengths, batch_first=True).data
    targets = pack_padded_sequence(captions[:, 1:], decoding_lengths, batch_first=True).data
    loss = torch.nn.functional.cross_entropy(scores, targets)
    if not torch.isfinite(loss):
        raise RuntimeError('Non-finite loss')
    return loss, sum(decoding_lengths)


def validation_loss(encoder, attentive, decoder, loader):
    attentive.eval()
    decoder.eval()
    total, count = 0., 0
    with torch.no_grad():
        for batch in loader:
            loss, n = batch_loss(encoder, attentive, decoder, batch)
            total += loss.item() * n
            count += n
    return total / count


def check_image_hashes(rows, image_root):
    from data.RSCC.rscc import resolve_image
    for row in rows:
        for field, phase in (('before', 'pre'), ('after', 'post')):
            path = resolve_image(image_root, row[field], phase)
            if sha256_file(path) != row[field + '_sha256']:
                raise ValueError('Image checksum mismatch: ' + str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--image-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--max-train-seconds', type=float, default=900)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--generation-limit', type=int, default=128)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists; refusing to overwrite an earlier experiment')
    if not 1 <= args.epochs <= 20 or not 1 <= args.max_train_seconds <= 1500:
        parser.error('Pilot exceeds the bounded epoch/time scope')
    if args.batch_size not in (1, 2) or not 8 <= args.generation_limit <= 256:
        parser.error('Unsupported pilot batch size or generation limit')
    if not torch.cuda.is_available():
        parser.error('GPU not accessible; use the normal host ROCm environment')
    cached = Path(torch.hub.get_dir()) / 'checkpoints/resnet101-63fe2227.pth'
    if not cached.is_file():
        parser.error('Cached ResNet101 weights are required; no automatic download allowed')
    rows = [json.loads(line) for line in (args.prepared / 'manifest.jsonl').read_text().splitlines()]
    assert_disjoint(rows)
    if any(r['source'] != 'EBD' for r in rows) or len(rows) > 256:
        parser.error('Only a bounded EBD-only pilot is permitted')
    check_image_hashes(rows, args.image_root)
    vocab = json.loads((args.prepared / 'vocab.json').read_text())
    audit = json.loads((args.prepared / 'audit.json').read_text())
    datasets = {split: RSCCDataset(args.prepared / 'manifest.jsonl', args.image_root,
                                  vocab, split, audit['max_length']) for split in ('train', 'val', 'test')}
    # Check the training-only vocabulary independently of preparation metadata.
    from data.RSCC.rscc import build_vocab
    if vocab != build_vocab(datasets['train'].records):
        raise ValueError('Vocabulary differs from the training-only vocabulary')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(datasets['train'], batch_size=args.batch_size, shuffle=True,
                              generator=generator, num_workers=0)
    val_loader = DataLoader(datasets['val'], batch_size=args.batch_size, shuffle=False, num_workers=0)
    args.output.mkdir(parents=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update({
        'torch': str(torch.__version__), 'rocm': torch.version.hip, 'gpu': torch.cuda.get_device_name(0),
        'architecture': {'network': 'resnet101', 'attentive_layers': 3, 'heads': 8,
                         'hidden_dim': 512, 'attention_dim': 2048, 'feature_dim': 2048,
                         'decoder_layers': 1, 'dropout': .1, 'feature_grid_capacity': 16},
        'image_size': 256, 'normalization': 'ImageNet RGB', 'max_length': audit['max_length'],
        'vocab_size': len(vocab), 'optimizer': 'Adam', 'learning_rate': 1e-4, 'grad_clip': 1.,
        'initialization': 'ImageNet ResNet101 frozen in eval mode; attentive encoder and decoder random.',
        'selection_rule': 'Lowest validation teacher-forced cross-entropy; test never used for selection.',
        'generation': 'Original DecoderTransformer.sample, greedy, batch_size=1; explicit output cap.',
        'reproducibility': 'Fixed data/splits/seeds/software and recorded weights; bitwise GPU determinism not guaranteed.',
        'splits': audit['splits'],
        'manifest_sha256': sha256_file(args.prepared / 'manifest.jsonl'),
        'vocab_sha256': sha256_file(args.prepared / 'vocab.json'),
        'resnet_weights_sha256': sha256_file(cached),
        'code_sha256': {p: sha256_file(p) for p in [
            'scripts/run_rscc_pilot.py', 'scripts/prepare_rscc_pilot.py', 'data/RSCC/rscc.py',
            'model/model_encoder.py', 'model/model_decoder.py']},
    })
    write_json(args.output / 'config.json', config)
    for name in config['code_sha256']:
        destination = args.output / 'source_snapshot' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(name, destination)
    for name in ('manifest.jsonl', 'vocab.json', 'audit.json'):
        shutil.copy2(args.prepared / name, args.output / name)
    encoder = Encoder('resnet101').cuda().eval()
    encoder.fine_tune(False)
    attentive = AttentiveEncoder(3, [16, 16, 2048], 8, 512, 2048, .1).cuda()
    decoder = DecoderTransformer(2048, 2048, len(vocab), audit['max_length'], vocab, 8, 1, .1).cuda()
    parameters = list(attentive.parameters()) + list(decoder.parameters())
    optimizer = torch.optim.Adam(parameters, lr=1e-4)
    checkpoint = args.output / 'best.pth'
    history, best, global_step = [], math.inf, 0
    train_start = time.monotonic()
    stop_reason = 'epoch_limit'
    try:
        for epoch in range(1, args.epochs + 1):
            attentive.train()
            decoder.train()
            total, token_count, batches = 0., 0, 0
            for batch in train_loader:
                # Leave a conservative margin before the hard training budget.
                if time.monotonic() - train_start >= args.max_train_seconds - 30:
                    stop_reason = 'time_budget'
                    break
                optimizer.zero_grad(set_to_none=True)
                loss, n = batch_loss(encoder, attentive, decoder, batch)
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
                optimizer.step()
                torch.cuda.synchronize()
                global_step += 1
                batches += 1
                total += loss.item() * n
                token_count += n
                progress = {'epoch': epoch, 'steps': global_step, 'last_train_loss': loss.item(),
                            'gradient_norm': float(gradient_norm),
                            'training_wall_seconds': time.monotonic() - train_start}
                write_json(args.output / 'progress.json', progress)
                if global_step == 1 or global_step % 10 == 0:
                    print(json.dumps(progress), flush=True)
            if not batches:
                break
            val_loss = validation_loss(encoder, attentive, decoder, val_loader)
            entry = {'epoch': epoch, 'steps': global_step, 'batches_this_epoch': batches,
                     'full_epoch': batches == len(train_loader),
                     'train_loss': total / token_count, 'val_loss': val_loss,
                     'training_wall_seconds': time.monotonic() - train_start}
            history.append(entry)
            write_json(args.output / 'history.json', history)
            print(json.dumps(entry), flush=True)
            if val_loss < best:
                best = val_loss
                state = {'encoder_dict': encoder.state_dict(), 'encoder_trans_dict': attentive.state_dict(),
                         'decoder_dict': decoder.state_dict(), 'optimizer_dict': optimizer.state_dict(),
                         'epoch': epoch, 'steps': global_step, 'validation_loss': val_loss,
                         'config': config, 'vocab': vocab,
                         'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
                         'data_generator_rng': generator.get_state()}
                temporary = checkpoint.with_suffix('.tmp')
                torch.save(state, temporary)
                temporary.replace(checkpoint)
                del state
            if stop_reason == 'time_budget':
                break
    finally:
        elapsed = time.monotonic() - train_start
        write_json(args.output / 'training_budget.json', {
            'wall_seconds_including_validation_and_saving': elapsed,
            'requested_seconds': args.max_train_seconds, 'user_total_limit_seconds': 1800,
            'steps': global_step, 'stop_reason': stop_reason})
    if not checkpoint.exists():
        raise RuntimeError('No valid checkpoint produced')
    del optimizer, parameters
    torch.cuda.empty_cache()
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    attentive.load_state_dict(state['encoder_trans_dict'], strict=True)
    decoder.load_state_dict(state['decoder_dict'], strict=True)
    selected_epoch, selected_step = state['epoch'], state['steps']
    del state
    attentive.eval()
    decoder.eval()
    # Reference tensors retain their full length; only generated output is capped.
    decoder.max_lengths = args.generation_limit
    inverse = {i: word for word, i in vocab.items()}
    predictions = []
    inference_start = time.monotonic()
    test_loader = DataLoader(datasets['test'], batch_size=1, shuffle=False, num_workers=0)
    with torch.no_grad():
        for index, batch in enumerate(test_loader):
            before, after, _, _, names = prepare_inputs(batch)
            a, b = encoder(before, after)
            a, b = attentive(a, b)
            ids = decoder.sample(a, b, k=1)
            ended = vocab['<END>'] in ids
            output_ids = [i for i in ids if i not in (vocab['<START>'], vocab['<END>'], vocab['<NULL>'])]
            row = datasets['test'].records[index]
            prediction = {'id': names[0], 'split': 'test', 'before': row['before'], 'after': row['after'],
                          'reference': row['caption'], 'prediction': ' '.join(inverse[i] for i in output_ids),
                          'generated_token_ids': ids, 'ended_with_eos': ended,
                          'output_cap_reached': not ended, 'generation_limit': args.generation_limit}
            predictions.append(prediction)
            write_json(args.output / 'predictions.json', predictions)
            print('Held-out generation', index + 1, '/', len(test_loader), flush=True)
    from eval_func.bleu.bleu import Bleu
    from eval_func.rouge.rouge import Rouge
    refs = [[" ".join(tokenize(p['reference'])[1:-1])] for p in predictions]
    hyps = [[p['prediction']] for p in predictions]
    bleu, _ = Bleu(4).compute_score(refs, hyps)
    rouge, _ = Rouge().compute_score(refs, hyps)
    result = {
        'status': 'completed', 'scope': 'Local EBD convenience-sample pilot; not the official RSCC benchmark.',
        'training_steps': global_step, 'selected_epoch': selected_epoch, 'selected_step': selected_step,
        'best_validation_loss': best, 'training_wall_seconds': elapsed,
        'inference_seconds': time.monotonic() - inference_start,
        'held_out_predictions': len(predictions),
        'output_cap_reached_count': sum(p['output_cap_reached'] for p in predictions),
        'diagnostic_metrics_only': {'BLEU_1_to_4': bleu, 'ROUGE_L': rouge},
        'metric_warning': 'Single synthetic reference per pair; tiny internal split. No official or cross-model comparison.',
        'METEOR': None, 'CIDEr_D': None,
        'omitted_metrics_reason': 'Not run in this bounded pilot; missing metrics are not zero scores.',
        'peak_gpu_memory_bytes': torch.cuda.max_memory_allocated(),
        'checkpoint_path': str(checkpoint), 'checkpoint_sha256': sha256_file(checkpoint),
        'manifest_sha256': config['manifest_sha256'], 'vocab_sha256': config['vocab_sha256'],
    }
    write_json(args.output / 'result.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
