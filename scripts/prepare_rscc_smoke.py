"""Audit original RSCC annotations and extract a bounded, smoke-only EBD sample.

This accepts an intentionally partial gzip download. Only complete, verified
images matching the original annotations are written; masks are never inputs.
It does not define a scientific train/validation/test split.
"""

import argparse
import io
import json
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.RSCC.rscc import audit, build_vocab, read_annotations, sha256_file, tokenize

REVISION = '791a00849c3e684f54df38291cf35a7d828d7004'
ANNOTATIONS_SHA256 = '96be5cd62f51910caabee011e00ce973fd817dbd256adb338cca154a7924421e'


def select_complete_pairs(archive, records, limit):
    from PIL import Image
    if not 1 <= limit <= 32:
        raise ValueError('Sample limit must be between 1 and 32 pairs')
    index = {}
    for record in records:
        if record['source'] == 'EBD':
            index[record['before']] = record
            index[record['after']] = record
    pending, complete, seen = {}, [], set()
    incomplete_archive = False
    try:
        with tarfile.open(archive, 'r|gz') as stream:
            for member in stream:
                # Exact allowlist lookup prevents paths outside the image tree.
                if not member.isfile() or member.name not in index:
                    continue
                if member.size > 4 * 1024 * 1024:
                    raise ValueError('Unexpectedly large image member')
                if member.name in seen:
                    raise ValueError('Duplicate image in archive: ' + member.name)
                seen.add(member.name)
                content = stream.extractfile(member).read()
                if len(content) != member.size:
                    continue
                with Image.open(io.BytesIO(content)) as image:
                    if image.size != (512, 512) or image.mode != 'RGB':
                        raise ValueError('Expected original 512x512 RGB image: ' + member.name)
                    image.verify()
                pending[member.name] = content
                record = index[member.name]
                if record['before'] in pending and record['after'] in pending:
                    complete.append((record, pending.pop(record['before']), pending.pop(record['after'])))
                    if len(complete) == limit:
                        break
                if sum(map(len, pending.values())) > 64 * 1024 * 1024:
                    raise ValueError('Unpaired-image buffer exceeded 64 MiB')
    except (EOFError, tarfile.ReadError):
        incomplete_archive = True
    if not complete:
        raise ValueError('No complete annotated image pair found in this archive prefix')
    return complete, incomplete_archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--archive-prefix', type=Path, required=True)
    parser.add_argument('--image-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pairs', type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; use a new directory to preserve prior runs')
    annotation_hash = sha256_file(args.annotations)
    if annotation_hash != ANNOTATIONS_SHA256:
        parser.error('Annotation checksum differs from the audited RSCC revision')
    records = read_annotations(args.annotations)
    report = audit(records)
    selected, ended_early = select_complete_pairs(args.archive_prefix, records, args.pairs)
    sample = []
    for record, before, after in selected:
        row = dict(record, split='smoke')
        for field, content in (('before', before), ('after', after)):
            root = args.image_root.resolve()
            destination = (root / record[field]).resolve()
            if not destination.is_relative_to(root):
                raise ValueError('Image destination escapes the configured root')
            if destination.exists():
                if destination.read_bytes() != content:
                    raise ValueError('Refusing to overwrite a different image: ' + str(destination))
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open('xb') as stream:
                    stream.write(content)
            row[field + '_sha256'] = sha256_file(destination)
        sample.append(row)
    vocab = build_vocab(sample)
    sample_max = max(len(tokenize(r['caption'])) for r in sample)
    report.update({
        'source_url': f'https://huggingface.co/datasets/BiliSakura/RSCC/resolve/{REVISION}/RSCC_qvq.jsonl',
        'source_revision': REVISION,
        'annotations_sha256': annotation_hash,
        'archive_prefix_sha256': sha256_file(args.archive_prefix),
        'archive_prefix_bytes': args.archive_prefix.stat().st_size,
        'archive_prefix_url': f'https://huggingface.co/datasets/BiliSakura/RSCC/resolve/{REVISION}/EBD/EBD.tar.gz-part-0',
        'archive_prefix_range': f'bytes=0-{args.archive_prefix.stat().st_size - 1}',
        'truncated_archive_end_encountered': ended_early,
        'sample_pairs': len(sample),
        'sample_events': sorted({r['event'] for r in sample}),
        'sample_max_tokens': sample_max,
        'sample_vocab_size': len(vocab),
        'sample_selection': 'First complete EBD pairs in archive prefix, matched to original captions.',
        'sample_purpose': 'Technical smoke test only; not a representative evaluation or official split.',
        'image_preparation': 'Original RGB preserved. Loader: bilinear 256x256, ImageNet normalization.',
    })
    args.output.mkdir(parents=True)
    with (args.output / 'manifest.jsonl').open('x', encoding='utf-8') as stream:
        for row in sample:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    for name, value in (('vocab.json', vocab), ('audit.json', report)):
        with (args.output / name).open('x', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
