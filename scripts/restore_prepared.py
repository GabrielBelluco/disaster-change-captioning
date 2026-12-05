"""Rebuild the exact historical manifest and vocabulary from the pinned RSCC text."""

import argparse
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from captioning.common import assert_disjoint, write_json
from data.RSCC.rscc import build_vocab, read_annotations, sha256_file, validate_splits


def restore(annotations, variant, output):
    splits = ROOT / 'data' / 'splits'
    audit_path = splits / f'{variant}-audit.json'
    audit = json.loads(audit_path.read_text())
    specs = json.loads((ROOT / 'checkpoints/artifacts.json').read_text())[variant]
    if sha256_file(annotations) != audit['annotations_sha256']:
        raise ValueError('Annotation SHA-256 differs from the pinned RSCC revision')
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    metadata = {r['id']: r for r in read_annotations(annotations)}
    rows = []
    fields = ('before_sha256', 'before_pixel_sha256', 'after_sha256',
              'after_pixel_sha256', 'group_id', 'split', 'official_test')
    with (splits / f'{variant}.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            identifier, *values = json.loads(line)
            rows.append({**metadata[identifier], **dict(zip(fields, values, strict=True))})
    validate_splits(rows)
    assert_disjoint(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        temporary = Path(directory) / 'prepared'
        temporary.mkdir()
        manifest = temporary / 'manifest.jsonl'
        with manifest.open('w', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        vocab = temporary / 'vocab.json'
        write_json(vocab, build_vocab([r for r in rows if r['split'] == 'train']))
        if sha256_file(manifest) != specs['manifest_sha256'] or sha256_file(vocab) != specs['vocab_sha256']:
            raise ValueError('Restored bytes differ from the recorded manifest or vocabulary')
        shutil.copyfile(audit_path, temporary / 'audit.json')
        temporary.rename(output)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', required=True, type=Path)
    parser.add_argument('--variant', required=True, choices=('ep19', 'ep14'))
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    try:
        count = restore(args.annotations, args.variant, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'Error: {error}\n')
    print(f'Restored and verified {count} pairs in {args.output}')


if __name__ == '__main__':
    main()
