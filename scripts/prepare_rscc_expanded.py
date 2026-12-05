"""Prepare 400 training pairs from the local prefix, preserving pilot splits."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.RSCC.rscc import build_vocab, read_annotations, sha256_file, tokenize, validate_splits
from scripts.prepare_rscc_pilot import assert_disjoint, group_records, ranked, read_complete_pairs
from scripts.run_rscc_pilot import write_json


def expanded_splits(available, previous, seed=17):
    old = {r['id']: r for r in previous}
    if len(old) != len(previous):
        raise ValueError('Duplicate previous ID')
    if not set(old).issubset({r['id'] for r in available}):
        raise ValueError('Previous pairs missing from archive')
    rows, free = [], []
    for group in group_records(available):
        splits = {old[r['id']]['split'] for r in group if r['id'] in old}
        if len(splits) > 1:
            raise ValueError('Group connects different previous splits')
        if splits:
            # Preserve old records exactly; do not put newly connected scenes elsewhere.
            rows.extend(dict(old[r['id']], cohort='pilot') for r in group if r['id'] in old)
        else:
            free.append(group)
    free.sort(key=lambda g: ranked('expanded:' + min(r['id'] for r in g), seed))
    for split, target in [('test', 64), ('val', 64), ('train', 400 - sum(r['split'] == 'train' for r in rows))]:
        count, unused = 0, []
        for group in free:
            if count + len(group) <= target:
                group_id = min(r['id'] for r in group)
                rows.extend(dict(r, split=split, group_id=group_id, cohort='new') for r in group)
                count += len(group)
            else:
                unused.append(group)
        if count != target:
            raise ValueError('Cannot meet expanded split target without splitting groups')
        free = unused
    validate_splits(rows)
    assert_disjoint(rows)
    return sorted(rows, key=lambda r: (r['split'], r['id']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists; use a new directory')
    base = Path('data/RSCC')
    previous = [json.loads(l) for l in (base / 'prepared/pilot-v1/manifest.jsonl').read_text().splitlines()]
    original_audit = json.loads((base / 'prepared/pilot-v1/audit.json').read_text())
    annotations, archive = base / 'raw/RSCC_qvq.jsonl', base / 'raw/EBD.part0.prefix512MiB.gz'
    if sha256_file(annotations) != original_audit['annotations_sha256'] or sha256_file(archive) != original_audit['archive_prefix_sha256']:
        raise ValueError('Source hashes changed')
    pairs, incomplete = read_complete_pairs(archive, read_annotations(annotations))
    rows = expanded_splits([r for r, _ in pairs], previous)
    selected = {r['id'] for r in rows}
    image_root = (base / 'raw/images').resolve()
    for row, blobs in pairs:
        if row['id'] not in selected:
            continue
        for field, data in blobs.items():
            path = (image_root / row[field]).resolve()
            if not path.is_relative_to(image_root):
                raise ValueError('Unsafe path')
            if path.exists():
                if sha256_file(path) != row[field + '_sha256']:
                    raise ValueError('Existing image differs')
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open('xb') as stream:
                    stream.write(data)
    vocab = build_vocab([r for r in rows if r['split'] == 'train'])
    stats = {}
    for split in ('train', 'val', 'test'):
        items = [r for r in rows if r['split'] == split]
        words = [t for r in items for t in tokenize(r['caption'])[1:-1]]
        stats[split] = {'pairs': len(items), 'events': dict(Counter(r['event'] for r in items)),
                        'cohorts': dict(Counter(r['cohort'] for r in items)),
                        'max_tokens': max(len(tokenize(r['caption'])) for r in items),
                        'unknown_tokens': sum(t not in vocab for t in words), 'lexical_tokens': len(words)}
    args.output.mkdir(parents=True)
    with (args.output / 'manifest.jsonl').open('x') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    write_json(args.output / 'vocab.json', vocab)
    audit = {'source_revision': original_audit['source_revision'], 'annotations_sha256': sha256_file(annotations),
             'archive_prefix_sha256': sha256_file(archive), 'incomplete_archive_expected': incomplete,
             'available_complete_pairs': len(pairs), 'selected_pairs': len(rows), 'splits': stats,
             'max_length': original_audit['max_length'], 'vocab_size': len(vocab), 'seed': 17,
             'new_download_bytes': 0, 'old_assignments_preserved': True,
             'split_rule': 'Preserve prior groups; hash-order unused groups; 64 new test, 64 new val, then add train to 400.',
             'test_policy': 'All 80 test pairs remain closed in this run; 16 old pairs were inspected previously.',
             'limitation': 'Convenience prefix, two events; exact identity separation is not geographic independence.'}
    write_json(args.output / 'audit.json', audit)
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
