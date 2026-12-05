"""Manual full-data preparation from already extracted images. Never downloads.

EBD-only and all-RSCC are distinct scopes. All-RSCC requires an explicit official
test ID list; never infer the official split from JSONL/archive ordering.
"""

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.RSCC.rscc import read_annotations, sha256_file, resolve_image, tokenize, build_vocab, validate_splits
from captioning.common import group_records, assert_disjoint, ranked
ANNOTATIONS_SHA256 = '96be5cd62f51910caabee011e00ce973fd817dbd256adb338cca154a7924421e'
from captioning.common import write_json


def assign_full_splits(rows, previous, official_test_ids, seed=17, policy='legacy'):
    if policy not in ('legacy','official'):
        raise ValueError('Unknown split policy')
    known = {r['id'] for r in rows}
    if not official_test_ids.issubset(known):
        raise ValueError('Official test list contains IDs absent from this scope')
    reserved = {}
    for row in previous:
        if row['id'] not in known:
            continue
        if row['id'] in reserved and reserved[row['id']] != row['split']:
            raise ValueError('Previous manifests disagree')
        reserved[row['id']] = row['split']
    for pair_id in official_test_ids:
        if pair_id in reserved and reserved[pair_id] != 'test':
            raise ValueError('Official test overlaps a previous train/val assignment')
        reserved[pair_id] = 'test'
    output = []
    for group in group_records(rows):
        fixed = {reserved[r['id']] for r in group if r['id'] in reserved}
        if len(fixed) > 1:
            raise ValueError('Scene/pixel group connects reserved splits; resolve provenance before training')
        group_id = min(r['id'] for r in group)
        bucket = int(ranked('full:' + group_id, seed), 16) % 10
        # Official mode creates no random extra xBD test. Previously held-out EBD
        # and any connected identical pixels remain excluded from train/val.
        if fixed:
            split = next(iter(fixed))
        elif policy == 'official':
            split = 'val' if bucket == 1 else 'train'
        else:
            split = 'test' if bucket == 0 else 'val' if bucket == 1 else 'train'
        output.extend(dict(r, group_id=group_id, split=split,
                           official_test=r['id'] in official_test_ids) for r in group)
    validate_splits(output)
    assert_disjoint(output)
    if {r['split'] for r in output} != {'train', 'val', 'test'}:
        raise ValueError('All three splits must be nonempty')
    return sorted(output, key=lambda r: (r['split'], r['id']))


def bound_model_configs(prepared, image_root, audit):
    """Derived run configs, not edits to historical templates or guessed hashes."""
    root = Path(__file__).resolve().parents[1]
    reference = json.loads((root/'configs/captioning_rsccm.json').read_text())
    chg = json.loads((root/'configs/captioning_rscc_full.json').read_text())
    chg.update(prepared=str(prepared.resolve()),image_root=str(image_root.resolve()),test_set='official')
    write_json(prepared/'chg2cap-config.json',chg)
    for label, template in (('qwen','captioning_qwen.json'),('rsccm','captioning_rsccm.json')):
        config = json.loads((root/'configs'/template).read_text())
        for key in ('prompt','image_size','min_pixels','max_pixels','max_new_tokens','do_sample','num_beams','repetition_penalty'):
            config[key] = reference[key]
        config.update(prepared=str(prepared.resolve()), image_root=str(image_root.resolve()),
                      manifest_sha256=sha256_file(prepared/'manifest.jsonl'),
                      expected_counts=audit['splits'], sources=['EBD','xbd'],
                      test_set='official', expected_test_pairs=audit['official_test_pairs'],
                      metrics_config=str((prepared/'chg2cap-config.json').resolve()))
        config.update(chg2cap_validation='output/rscc/rscc-full-validation-v1/best-predictions.json',
                      chg2cap_test='output/rscc/rscc-full-test-v1/best-predictions.json',
                      chg2cap_validation_scores='output/rscc/rscc-full-validation-v1/scores',
                      chg2cap_test_scores='output/rscc/rscc-full-test-v1/scores')
        write_json(prepared/f'{label}-config.json',config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--image-root', type=Path, required=True)
    parser.add_argument('--scope', choices=['EBD', 'all'], required=True)
    parser.add_argument('--preserve-manifest', type=Path, nargs='*', default=[])
    parser.add_argument('--official-test-ids', type=Path)
    parser.add_argument('--official-test-provenance', type=Path)
    parser.add_argument('--ebd-policy', choices=['preserve','redraw'], help='Explicit decision required for scope all')
    parser.add_argument('--bind-model-configs', action='store_true', help='Generate Qwen/RSCCM configs bound to the verified new manifest')
    parser.add_argument('--max-seconds', type=int, default=7200)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=17)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error('Output exists; choose a fresh preparation directory')
    if args.max_seconds < 60:
        parser.error('Budget must be at least 60 seconds')
    if args.scope == 'all':
        if not args.ebd_policy or not args.official_test_ids or not args.official_test_provenance:
            parser.error('Full RSCC requires explicit --ebd-policy, official IDs and provenance from the published subset')
        if args.ebd_policy == 'preserve' and not args.preserve_manifest:
            parser.error('Preserve policy requires --preserve-manifest')
        if args.ebd_policy == 'redraw' and args.preserve_manifest:
            parser.error('Redraw policy must not mix preserved assignments')
    elif args.ebd_policy or args.official_test_provenance or args.bind_model_configs:
        parser.error('These options are full-RSCC only')
    if args.dry_run:
        print(json.dumps({'scope':args.scope,'ebd_policy':args.ebd_policy,'output':str(args.output),
                          'max_seconds':args.max_seconds,'no_execution':True,'official_test_separate':args.scope=='all'},indent=2))
        return
    from PIL import Image
    deadline = time.monotonic() + args.max_seconds
    started = time.monotonic()
    if sha256_file(args.annotations) != ANNOTATIONS_SHA256:
        parser.error('This preparation is validated for the pinned RSCC_qvq.jsonl revision only')
    official = set()
    provenance = None
    if args.scope == 'all':
        if not args.official_test_ids:
            parser.error('Full RSCC requires --official-test-ids (author-verified canonical IDs, one per line)')
        official_lines = [l.strip() for l in args.official_test_ids.read_text().splitlines() if l.strip()]
        official = set(official_lines)
        if len(official) != 988 or len(official_lines) != 988:
            parser.error('Expected 988 distinct author-verified test pair IDs; do not guess from image count/order')
        provenance = json.loads(args.official_test_provenance.read_text())
        from captioning.extract import XBD_SUBSET_SHA256
        if (provenance.get('status') != 'completed' or provenance.get('pairs') != 988 or
                provenance.get('images') != 1976 or provenance.get('scenes') != 247 or
                provenance.get('subset_sha256') != XBD_SUBSET_SHA256 or
                provenance.get('annotations_sha256') != ANNOTATIONS_SHA256 or
                provenance.get('official_test_ids_sha256') != sha256_file(args.official_test_ids)):
            parser.error('Official ID list/provenance is not bound to the verified published subset')
    elif args.official_test_ids:
        parser.error('Official RSCC test is xBD; do not supply that list for EBD-only scope')
    all_rows = read_annotations(args.annotations)
    rows = [r for r in all_rows if args.scope == 'all' or r['source'] == 'EBD']
    expected = 62351 if args.scope == 'all' else 18215
    if len(rows) != expected:
        parser.error('Unexpected number of source annotations')
    if official and not official <= {r['id'] for r in rows if r['source']=='xbd'}:
        parser.error('Official test IDs must all be known xBD pairs')
    previous = []
    for path in args.preserve_manifest:
        previous.extend(json.loads(l) for l in path.read_text().splitlines() if l.strip())
    if args.scope == 'all' and args.ebd_policy == 'preserve':
        ebd_ids = {r['id'] for r in rows if r['source']=='EBD'}
        if {r['id'] for r in previous} != ebd_ids or len(previous) != len(ebd_ids):
            parser.error('Preserve requires exactly the complete historical EBD manifest, not partial pilots/xBD assignments')
    # Check presence before decoding thousands of files; never skip missing images.
    missing = []
    for row in rows:
        if time.monotonic() >= deadline:
            raise TimeoutError('Preparation budget reached; no prepared directory produced')
        for field, phase in [('before', 'pre'), ('after', 'post')]:
            try:
                resolve_image(args.image_root, row[field], phase)
            except FileNotFoundError:
                missing.append(row[field])
    if missing:
        parser.error(f'Missing {len(missing)} images; no partial full dataset will be produced. First paths: {missing[:5]}')
    for i, row in enumerate(rows):
        if time.monotonic() >= deadline:
            raise TimeoutError('Preparation budget reached; no prepared directory produced')
        for field, phase in [('before', 'pre'), ('after', 'post')]:
            path = resolve_image(args.image_root, row[field], phase)
            row[field + '_sha256'] = sha256_file(path)
            with Image.open(path) as image:
                image.load()
                if image.mode != 'RGB' or image.size != (512, 512):
                    raise ValueError('Expected published 512x512 RGB pair; verify original crop mapping: ' + str(path))
                row[field + '_pixel_sha256'] = hashlib.sha256(image.tobytes()).hexdigest()
                if row['id'] in official and provenance['pixel_sha256'].get(row[field]) != row[field+'_pixel_sha256']:
                    raise ValueError('Official image pixels differ from published subset: '+row[field])
        if (i + 1) % 500 == 0:
            print('Verified image pairs:', i + 1, '/', len(rows), flush=True)
    prepared = assign_full_splits(rows, previous, official, args.seed,
                                  policy='official' if args.scope=='all' else 'legacy')
    vocab = build_vocab([r for r in prepared if r['split'] == 'train'])
    args.output.mkdir(parents=True)
    with (args.output / 'manifest.jsonl').open('x') as stream:
        for row in prepared:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    write_json(args.output / 'vocab.json', vocab)
    report = {'scope': args.scope, 'pairs': len(prepared), 'seed': args.seed,
              'wall_seconds':time.monotonic()-started,'max_seconds':args.max_seconds,
              'budget_scope':'Soft budget checked between image pairs; hashing/decoding one file can overrun.',
              'annotations_sha256': sha256_file(args.annotations),
              'max_length': max(len(tokenize(r['caption'])) for r in all_rows),
              'vocab_size': len(vocab), 'splits': dict(Counter(r['split'] for r in prepared)),
              'events': dict(Counter(r['event'] for r in prepared)),
              'preserve_manifests': {str(p): sha256_file(p) for p in args.preserve_manifest},
              'official_test_ids_sha256': sha256_file(args.official_test_ids) if args.official_test_ids else None,
              'official_test_pairs':sum(r['split']=='test' and r['official_test'] for r in prepared),
              'internal_test_pairs':sum(r['split']=='test' and not r['official_test'] for r in prepared),
              'official_test_provenance_sha256':sha256_file(args.official_test_provenance) if provenance else None,
              'official_test_provenance': 'Archive-derived IDs and exact pixel hashes verified' if provenance else None,
              'ebd_policy':args.ebd_policy,
              'split_policy': 'Connected scene/pixel groups; preserve requested EBD; remaining ~90/10 train/val, official test evaluated separately.' if args.scope=='all' else 'Historical EBD ~80/10/10 hash buckets.',
              'warning': 'Internal splits, not exact reproduction of official training split. No geographic-independence guarantee. No training performed.'}
    write_json(args.output / 'audit.json', report)
    if args.bind_model_configs:
        bound_model_configs(args.output,args.image_root,report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
