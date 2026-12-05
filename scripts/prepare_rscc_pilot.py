"""Prepare a bounded EBD-only pilot, not the official RSCC benchmark."""

import argparse
import hashlib
import io
import json
import sys
import tarfile
from collections import Counter, defaultdict, deque
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.RSCC.rscc import (audit, build_vocab, read_annotations, sha256_file,
                            tokenize, validate_splits)
from scripts.prepare_rscc_smoke import ANNOTATIONS_SHA256, REVISION


def ranked(value, seed):
    return hashlib.sha256(f'{seed}:{value}'.encode()).hexdigest()


def read_complete_pairs(archive, records):
    """Retain only complete, valid annotated RGB pairs from a bounded prefix."""
    index = {r[k]: r for r in records if r['source'] == 'EBD' for k in ('before', 'after')}
    pending, complete, seen = {}, [], set()
    incomplete = False
    try:
        with tarfile.open(archive, 'r|gz') as stream:
            for member in stream:
                if not member.isfile() or member.name not in index:
                    continue
                if not 0 < member.size <= 4 * 1024 * 1024:
                    raise ValueError('Unexpected image size')
                if member.name in seen:
                    raise ValueError('Duplicate archive member: ' + member.name)
                seen.add(member.name)
                data = stream.extractfile(member).read()
                if len(data) != member.size:
                    continue
                with Image.open(io.BytesIO(data)) as image:
                    image.load()
                    if image.mode != 'RGB' or image.size != (512, 512):
                        raise ValueError('Expected 512x512 RGB image: ' + member.name)
                    pixel_hash = hashlib.sha256(image.tobytes()).hexdigest()
                pending[member.name] = (data, pixel_hash)
                record = index[member.name]
                if all(record[k] in pending for k in ('before', 'after')):
                    row = dict(record)
                    blobs = {}
                    for k in ('before', 'after'):
                        blobs[k], row[k + '_pixel_sha256'] = pending.pop(record[k])
                        row[k + '_sha256'] = hashlib.sha256(blobs[k]).hexdigest()
                    complete.append((row, blobs))
                if sum(len(v[0]) for v in pending.values()) > 64 * 1024 * 1024:
                    raise ValueError('Unpaired buffer exceeds 64 MiB')
    except (EOFError, tarfile.ReadError):
        incomplete = True
    if not complete:
        raise ValueError('No complete image pairs')
    return complete, incomplete


def group_records(records):
    """Join scenes and identical image pixels, including cross-temporal matches."""
    parents = list(range(len(records)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    owners = {}
    for i, r in enumerate(records):
        keys = [('scene', r['scene_id'])]
        keys += [('pixels', r[k + '_pixel_sha256']) for k in ('before', 'after')]
        for key in keys:
            if key in owners:
                parents[find(i)] = find(owners[key])
            else:
                owners[key] = i
    groups = defaultdict(list)
    for i, row in enumerate(records):
        groups[find(i)].append(row)
    return list(groups.values())


def make_splits(records, max_pairs=160, seed=7):
    if max_pairs < 10 or any(r['source'] != 'EBD' for r in records):
        raise ValueError('Pilot requires EBD-only records and a limit of at least 10')
    groups = group_records(records)
    by_event = defaultdict(list)
    for group in groups:
        event = '+'.join(sorted({r['event'] for r in group}))
        by_event[event].append(group)
    queues = {}
    for event, items in by_event.items():
        queues[event] = deque(sorted(items, key=lambda g: ranked(min(r['id'] for r in g), seed)))
    selected, size = [], 0
    # Round robin balances the events actually available in the archive prefix.
    while any(queues.values()):
        for event in sorted(queues):
            if not queues[event]:
                continue
            group = queues[event].popleft()
            if size + len(group) <= max_pairs:
                selected.append(group)
                size += len(group)
    if len(selected) < 10:
        raise ValueError('Too few independent groups for this pilot')
    selected.sort(key=lambda g: ranked('split:' + min(r['id'] for r in g), seed))
    n_val = max(1, len(selected) // 10)
    n_test = max(1, len(selected) // 10)
    rows = []
    for index, group in enumerate(selected):
        split = 'test' if index < n_test else 'val' if index < n_test + n_val else 'train'
        group_id = min(r['id'] for r in group)
        for row in sorted(group, key=lambda r: r['id']):
            rows.append(dict(row, split=split, group_id=group_id))
    validate_splits(rows)
    assert_disjoint(rows)
    return sorted(rows, key=lambda r: (r['split'], r['id']))


def assert_disjoint(rows):
    owners = {}
    for r in rows:
        for key in [r['scene_id'], r['group_id'], r['before_pixel_sha256'], r['after_pixel_sha256']]:
            previous = owners.setdefault(key, r['split'])
            if previous != r['split']:
                raise ValueError('Scene/group/image shared across pilot splits')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--archive-prefix', type=Path, required=True)
    parser.add_argument('--image-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-pairs', type=int, default=160)
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists; use a new directory')
    if not 10 <= args.max_pairs <= 256:
        parser.error('This pilot is limited to 10..256 pairs')
    if not 0 < args.archive_prefix.stat().st_size <= 600 * 1024 * 1024:
        parser.error('Archive prefix exceeds the bounded pilot scope')
    if sha256_file(args.annotations) != ANNOTATIONS_SHA256:
        parser.error('Unexpected source annotations checksum')
    all_records = read_annotations(args.annotations)
    pairs, incomplete = read_complete_pairs(args.archive_prefix, all_records)
    rows = make_splits([p[0] for p in pairs], args.max_pairs, args.seed)
    selected = {r['id'] for r in rows}
    root = args.image_root.resolve()
    for row, blobs in pairs:
        if row['id'] not in selected:
            continue
        for field, data in blobs.items():
            destination = (root / row[field]).resolve()
            if not destination.is_relative_to(root):
                raise ValueError('Unsafe output path')
            if destination.exists():
                if sha256_file(destination) != row[field + '_sha256']:
                    raise ValueError('Existing image has different contents')
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open('xb') as stream:
                    stream.write(data)
    train = [r for r in rows if r['split'] == 'train']
    vocab = build_vocab(train, min_count=1)
    split_stats = {}
    for split in ('train', 'val', 'test'):
        items = [r for r in rows if r['split'] == split]
        words = [t for r in items for t in tokenize(r['caption'])[1:-1]]
        unknown = sum(t not in vocab for t in words)
        split_stats[split] = {
            'pairs': len(items), 'groups': len({r['group_id'] for r in items}),
            'events': dict(Counter(r['event'] for r in items)),
            'max_tokens': max(len(tokenize(r['caption'])) for r in items),
            'unknown_tokens': unknown, 'lexical_tokens': len(words),
            'unknown_fraction': unknown / len(words),
        }
    report = {
        'source_revision': REVISION, 'annotations_sha256': ANNOTATIONS_SHA256,
        'archive_prefix_sha256': sha256_file(args.archive_prefix),
        'archive_prefix_bytes': args.archive_prefix.stat().st_size,
        'archive_url': f'https://huggingface.co/datasets/BiliSakura/RSCC/resolve/{REVISION}/EBD/EBD.tar.gz-part-0',
        'archive_range': f'bytes=0-{args.archive_prefix.stat().st_size - 1}',
        'incomplete_archive_expected': incomplete,
        'available_complete_pairs': len(pairs),
        'available_events': dict(Counter(p[0]['event'] for p in pairs)),
        'selected_pairs': len(rows), 'selection_seed': args.seed,
        'selection': 'Seeded hash order, scene/pixel groups, round-robin among available events.',
        'split_rule': 'Seeded group order; floor(10%) test, floor(10%) val, remaining train.',
        'splits': split_stats,
        'official_test_exclusion': 'EBD only. The paper defines the official 988-pair test subset in xBD; no xBD pairs used.',
        'official_test_source': 'https://arxiv.org/html/2509.01907v5#S3.SS2',
        'leakage_checks': 'No shared scene, group or identical RGB image pixels across splits.',
        'vocab_source': 'train only, min_count=1, case/punctuation convention preserved',
        'vocab_size': len(vocab),
        'max_length': audit(all_records)['tokens_max'],
        'length_policy': 'Full published corpus length capacity; dynamically remove padding only within batches.',
        'limitation': 'Archive-prefix convenience sample, not representative. Grouping cannot rule out spatial overlap without georeferencing.',
    }
    args.output.mkdir(parents=True)
    with (args.output / 'manifest.jsonl').open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    for name, obj in (('vocab.json', vocab), ('audit.json', report)):
        with (args.output / name).open('x', encoding='utf-8') as stream:
            json.dump(obj, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
