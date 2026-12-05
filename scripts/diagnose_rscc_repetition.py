"""Read-only baseline probes plus a bounded four-training-pair learning diagnostic.

Original model, text, vocabulary, Adam state and sampling rule are retained.
No test split is loaded. New weights and logs go to a new diagnostic directory.
"""

import argparse
import hashlib
import json
import random
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.nn.utils.rnn import pack_padded_sequence

from data.RSCC.rscc import RSCCDataset, sha256_file, tokenize
from model.model_decoder import DecoderTransformer
from model.model_encoder import AttentiveEncoder, Encoder
from scripts.run_rscc_pilot import check_image_hashes, write_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def repetition(tokens):
    """Adjacent lexical repeats exclude standalone punctuation; case is retained."""
    words = [t for t in tokens if any(c.isalnum() for c in t)]
    adjacent = sum(a == b for a, b in zip(words, words[1:]))
    trigrams = [tuple(words[i:i + 3]) for i in range(max(0, len(words) - 2))]
    return {'words': len(words), 'adjacent_repeat_fraction': adjacent / max(1, len(words) - 1),
            'repeated_trigram_fraction': 1 - len(set(trigrams)) / len(trigrams) if trigrams else 0.}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_features(encoder, dataset, indices):
    cache = []
    with torch.no_grad():
        for i in indices:
            before, after, _, _, tokens, length, name = dataset[i]
            a, b = encoder(before.unsqueeze(0).cuda(), after.unsqueeze(0).cuda())
            cache.append({'a': a.detach(), 'b': b.detach(), 'tokens': tokens[:int(length)].cuda(),
                          'length': int(length), 'row': dataset.records[i], 'id': name})
    return cache


def forward_cached(attentive, decoder, items):
    a, b = attentive(torch.cat([r['a'] for r in items]), torch.cat([r['b'] for r in items]))
    lengths = torch.tensor([r['length'] for r in items], device='cuda')
    tokens = torch.zeros(len(items), int(lengths.max()), dtype=torch.long, device='cuda')
    for i, row in enumerate(items):
        tokens[i, :row['length']] = row['tokens']
    return decoder(a, b, tokens, lengths)


def teacher_metrics(attentive, decoder, items):
    attentive.eval()
    decoder.eval()
    correct, count, loss_sum = 0, 0, 0.
    with torch.no_grad():
        for item in items:
            scores, captions, lengths, _ = forward_cached(attentive, decoder, [item])
            n = lengths[0]
            scores, target = scores[0, :n], captions[0, 1:n + 1]
            loss_sum += torch.nn.functional.cross_entropy(scores, target, reduction='sum').item()
            correct += (scores.argmax(-1) == target).sum().item()
            count += n
    return {'cross_entropy': loss_sum / count, 'next_token_accuracy': correct / count, 'tokens': count}


def generate(attentive, decoder, items, vocab):
    attentive.eval()
    decoder.eval()
    inverse = {i: w for w, i in vocab.items()}
    output = []
    with torch.no_grad():
        for item in items:
            a, b = attentive(item['a'], item['b'])
            ids = decoder.sample(a, b, k=1)
            words = [inverse[i] for i in ids if i not in (0, 2, 3)]
            reference_ids = item['tokens'].tolist()
            prefix = 0
            for a_id, b_id in zip(ids[1:], reference_ids[1:]):
                if a_id != b_id:
                    break
                prefix += 1
            output.append({'id': item['id'], 'split': item['row']['split'],
                           'reference': item['row']['caption'], 'prediction': ' '.join(words),
                           'generated_ids': ids, 'reference_tokens_including_markers': len(reference_ids),
                           'exact_token_match': ids == reference_ids, 'correct_prefix_tokens': prefix,
                           'ended_with_eos': ids[-1] == 3, 'repetition': repetition(words),
                           'reference_repetition': repetition(tokenize(item['row']['caption'])[1:-1])})
    return output


def summarize(predictions):
    return {'pairs': len(predictions), 'exact_matches': sum(p['exact_token_match'] for p in predictions),
            'ended_with_eos': sum(p['ended_with_eos'] for p in predictions),
            'mean_adjacent_repeat_fraction': sum(p['repetition']['adjacent_repeat_fraction'] for p in predictions) / len(predictions),
            'mean_repeated_trigram_fraction': sum(p['repetition']['repeated_trigram_fraction'] for p in predictions) / len(predictions)}


def check_decoder(attentive, decoder, items, vocab):
    """Compare packed targets and loss, future masking, padding and two greedy paths."""
    attentive.eval()
    decoder.eval()
    with torch.no_grad():
        scores, captions, lengths, order = forward_cached(attentive, decoder, items[:2])
        packed_scores = pack_padded_sequence(scores, lengths, batch_first=True).data
        packed_targets = pack_padded_sequence(captions[:, 1:], lengths, batch_first=True).data
        packed_loss = torch.nn.functional.cross_entropy(packed_scores, packed_targets)
        manual_loss = sum(torch.nn.functional.cross_entropy(scores[i, :n], captions[i, 1:n + 1], reduction='sum')
                          for i, n in enumerate(lengths)) / sum(lengths)
        require(torch.allclose(packed_loss, manual_loss, atol=1e-5), 'Packed target loss mismatch')
        for i, source in enumerate(order.tolist()):
            require(torch.equal(captions[i, :items[source]['length']], items[source]['tokens']), 'Caption/image sorting mismatch')
        max_future_difference, max_padding_difference = 0., 0.
        greedy_matches = []
        for item in items:
            a, b = attentive(item['a'], item['b'])
            tokens = item['tokens'].unsqueeze(0)
            length = torch.tensor([tokens.shape[1]], device='cuda')
            original = decoder(a, b, tokens, length)[0]
            mutated = tokens.clone()
            cutoff = min(10, tokens.shape[1] - 3)
            mutated[:, cutoff + 1:-1] = (mutated[:, cutoff + 1:-1] + 7) % (len(vocab) - 4) + 4
            changed = decoder(a, b, mutated, length)[0]
            future_diff = float((original[:, :cutoff + 1] - changed[:, :cutoff + 1]).abs().max())
            max_future_difference = max(max_future_difference, future_diff)
            require(future_diff < 1e-4, 'Future words leaked into earlier positions')
            padded = torch.nn.functional.pad(tokens, (0, decoder.max_lengths - tokens.shape[1]))
            longer = decoder(a, b, padded, length)[0]
            padding_diff = float((original[:, :-1] - longer[:, :tokens.shape[1] - 1]).abs().max())
            max_padding_difference = max(max_padding_difference, padding_diff)
            require(padding_diff < 1e-4, 'Padding changes valid predictions')
            # Independent greedy rollout through forward(), using only the prefix.
            prefix = [vocab['<START>']]
            for _ in range(decoder.max_lengths):
                t = torch.tensor([prefix], device='cuda')
                s = decoder(a, b, t, torch.tensor([len(prefix)], device='cuda'))[0]
                next_id = int(s[0, -1].argmax())
                prefix.append(next_id)
                if next_id == vocab['<END>']:
                    break
            sampled = decoder.sample(a, b, k=1)
            require(prefix == sampled, 'Forward/sample greedy mismatch')
            greedy_matches.append(item['id'])
    return {'packed_vs_manual_cross_entropy_delta': float(abs(packed_loss - manual_loss)),
            'max_future_token_logit_difference': max_future_difference,
            'max_padding_logit_difference': max_padding_difference,
            'forward_vs_sample_exact_matches': greedy_matches, 'status': 'passed'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, default=Path('output/rscc/pilot-v1'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-steps', type=int, default=1200)
    parser.add_argument('--max-seconds', type=float, default=600)
    args = parser.parse_args()
    require(not args.output.exists(), 'Output already exists')
    require(1 <= args.max_steps <= 1200 and 60 <= args.max_seconds <= 600, 'Diagnostic budget exceeded')
    require(torch.cuda.is_available(), 'GPU access required')
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    seed_all(7)
    cfg, result = read(args.pilot / 'config.json'), read(args.pilot / 'result.json')
    original_checkpoint = args.pilot / 'best.pth'
    require(sha256_file(original_checkpoint) == result['checkpoint_sha256'], 'Pilot checkpoint changed')
    require((Path(torch.hub.get_dir()) / 'checkpoints/resnet101-63fe2227.pth').is_file(), 'Cached weights required')
    protected = {str(p): sha256_file(p) for p in args.pilot.rglob('*') if p.is_file()}
    for filename in cfg['code_sha256']:
        protected[filename] = sha256_file(filename)
        require(protected[filename] == cfg['code_sha256'][filename], 'Pilot code changed')
    vocab = read(args.pilot / 'vocab.json')
    datasets = {split: RSCCDataset(args.pilot / 'manifest.jsonl', cfg['image_root'], vocab, split, cfg['max_length'])
                for split in ('train', 'val')}
    ranked = sorted(range(len(datasets['train'])), key=lambda i: hashlib.sha256(
        ('diagnostic7:' + datasets['train'].records[i]['id']).encode()).hexdigest())
    micro_indices, probe_indices = ranked[:4], ranked[:16]
    require(all(datasets['train'].records[i]['split'] == 'train' for i in probe_indices), 'Nontraining probe')
    selected_rows = [datasets['train'].records[i] for i in probe_indices] + datasets['val'].records
    check_image_hashes(selected_rows, cfg['image_root'])
    args.output.mkdir(parents=True)
    config = {'pilot_checkpoint': str(original_checkpoint), 'pilot_checkpoint_sha256': result['checkpoint_sha256'],
              'origin_epoch': result['selected_epoch'], 'origin_step': result['selected_step'],
              'training_pairs': [datasets['train'].records[i]['id'] for i in micro_indices],
              'train_probe_pairs': [datasets['train'].records[i]['id'] for i in probe_indices],
              'validation_pairs': [r['id'] for r in datasets['val'].records],
              'seed': 7, 'max_steps': args.max_steps, 'max_seconds': args.max_seconds,
              'batch_size': 2, 'learning_rate': .0001, 'optimizer': 'Adam restored from pilot checkpoint',
              'data_policy': 'Four original training pairs, same 1193-token training vocabulary and unmodified references. No test access.',
              'selection': 'First 4 SHA256(diagnostic7:ID) ranked training pairs; first 16 for baseline probe.',
              'stop_rule': 'First scheduled evaluation with all four greedy token sequences exact, or step/time bound.',
              'evaluation_steps': [0, 25, 50, 100, 200, 400, 800, 1200],
              'feature_cache': 'Frozen eval-mode ResNet101 outputs cached once. Attentive encoder and decoder train normally.',
              'generation_limit': 128, 'model_changes': 'none', 'new_download_bytes': 0,
              'torch': str(torch.__version__), 'rocm': torch.version.hip, 'gpu': torch.cuda.get_device_name(0)}
    write_json(args.output / 'config.json', config)
    write_json(args.output / 'protected_before.json', protected)
    for path in [Path(__file__).resolve(), Path('scripts/run_rscc_pilot.py'), Path('data/RSCC/rscc.py'),
                 Path('model/model_encoder.py'), Path('model/model_decoder.py')]:
        dest = args.output / 'source_snapshot' / path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    state = torch.load(original_checkpoint, map_location='cpu', weights_only=True)
    encoder = Encoder('resnet101').cuda().eval()
    encoder.fine_tune(False)
    attentive = AttentiveEncoder(3, [16, 16, 2048], 8, 512, 2048, .1).cuda()
    decoder = DecoderTransformer(2048, 2048, len(vocab), cfg['max_length'], vocab, 8, 1, .1).cuda()
    encoder.load_state_dict(state['encoder_dict'], strict=True)
    attentive.load_state_dict(state['encoder_trans_dict'], strict=True)
    decoder.load_state_dict(state['decoder_dict'], strict=True)
    decoder.max_lengths = 128
    parameters = list(attentive.parameters()) + list(decoder.parameters())
    optimizer = torch.optim.Adam(parameters, lr=.0001)
    optimizer.load_state_dict(state['optimizer_dict'])
    del state
    train_probe = get_features(encoder, datasets['train'], probe_indices)
    micro = train_probe[:4]
    val = get_features(encoder, datasets['val'], list(range(len(datasets['val']))))
    checks = check_decoder(attentive, decoder, micro, vocab)
    write_json(args.output / 'decoder_checks.json', checks)
    baseline = {}
    for name, items in [('train_probe', train_probe), ('validation', val)]:
        predictions = generate(attentive, decoder, items, vocab)
        baseline[name] = {'teacher_forced': teacher_metrics(attentive, decoder, items),
                          'generation_summary': summarize(predictions), 'predictions': predictions}
    write_json(args.output / 'baseline.json', baseline)
    print('Baseline:', json.dumps({k: {f: v[f] for f in ('teacher_forced', 'generation_summary')}
                                  for k, v in baseline.items()}), flush=True)
    # Fix training RNG independently of the diagnostic checks above.
    seed_all(7)
    rng = random.Random(7)
    order, history, step, reason = [], [], 0, 'step_limit'
    start = time.monotonic()
    try:
        while step <= args.max_steps:
            if step in config['evaluation_steps'] or step == args.max_steps:
                predictions = generate(attentive, decoder, micro, vocab)
                entry = {'additional_step': step, 'wall_seconds': time.monotonic() - start,
                         'micro_teacher_forced': teacher_metrics(attentive, decoder, micro),
                         'validation_teacher_forced': teacher_metrics(attentive, decoder, val),
                         'micro_generation_summary': summarize(predictions), 'micro_predictions': predictions}
                history.append(entry)
                write_json(args.output / 'history.json', history)
                print(json.dumps({k: v for k, v in entry.items() if k != 'micro_predictions'}), flush=True)
                if all(p['exact_token_match'] for p in predictions):
                    reason = 'four_exact_training_sequences'
                    break
            if step >= args.max_steps:
                break
            if time.monotonic() - start >= args.max_seconds - 45:
                reason = 'time_limit'
                break
            if not order:
                order = list(range(4))
                rng.shuffle(order)
            batch = [micro[order.pop()], micro[order.pop()]]
            attentive.train()
            decoder.train()
            optimizer.zero_grad(set_to_none=True)
            scores, captions, lengths, _ = forward_cached(attentive, decoder, batch)
            logits = pack_padded_sequence(scores, lengths, batch_first=True).data
            targets = pack_padded_sequence(captions[:, 1:], lengths, batch_first=True).data
            loss = torch.nn.functional.cross_entropy(logits, targets)
            require(bool(torch.isfinite(loss)), 'Nonfinite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize()
            step += 1
            if step % 25 == 0:
                write_json(args.output / 'progress.json', {'additional_step': step, 'last_loss': loss.item(),
                                                          'wall_seconds': time.monotonic() - start})
    finally:
        training_seconds = time.monotonic() - start
        write_json(args.output / 'budget.json', {'wall_seconds_including_periodic_evaluation': training_seconds,
                                                'additional_steps': step, 'stop_reason': reason,
                                                'training_limit_seconds': args.max_seconds, 'new_download_bytes': 0})
    # Final validation is observational: it does not select weights or stopping.
    final = {}
    for name, items in [('micro_train', micro), ('validation', val)]:
        predictions = generate(attentive, decoder, items, vocab)
        final[name] = {'teacher_forced': teacher_metrics(attentive, decoder, items),
                       'generation_summary': summarize(predictions), 'predictions': predictions}
    write_json(args.output / 'final.json', final)
    checkpoint = args.output / 'diagnostic-final.pth'
    torch.save({'encoder_dict': encoder.state_dict(), 'encoder_trans_dict': attentive.state_dict(),
                'decoder_dict': decoder.state_dict(), 'vocab': vocab, 'config': config,
                'additional_steps': step, 'purpose': 'Memorization diagnostic only; not a selected deployment model.'}, checkpoint)
    # Reload in-memory models and verify actual saved-weight generation.
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    attentive.load_state_dict(saved['encoder_trans_dict'], strict=True)
    decoder.load_state_dict(saved['decoder_dict'], strict=True)
    del saved
    replay = generate(attentive, decoder, micro, vocab)
    require([p['generated_ids'] for p in replay] == [p['generated_ids'] for p in final['micro_train']['predictions']],
            'Saved diagnostic weights do not reproduce generation')
    require(all(sha256_file(p) == h for p, h in protected.items()), 'Protected pilot artifacts changed')
    outcome = {'status': 'completed', 'additional_steps': step, 'training_wall_seconds': training_seconds,
               'stop_reason': reason, 'micro_generation_summary': final['micro_train']['generation_summary'],
               'checkpoint_sha256': sha256_file(checkpoint), 'pilot_preserved': True,
               'saved_checkpoint_micro_replay_exact': True, 'test_split_used': False,
               'decoder_checks': checks, 'scope': 'Four-pair memorization, not semantic quality or generalization.'}
    write_json(args.output / 'result.json', outcome)
    print(json.dumps(outcome, indent=2), flush=True)


if __name__ == '__main__':
    main()
