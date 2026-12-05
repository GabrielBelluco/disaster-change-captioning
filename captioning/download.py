"""Explicit opt-in downloads for pinned evaluators/RSCCM, never inference."""
import argparse
import json
import shutil
from pathlib import Path

MODELS = {
    'st5': ('sentence-transformers/sentence-t5-xxl',
            '97f38f2f69860f732f602829da6df76ee5c4c0f9', 'sentence-t5-xxl',
            ['*.json', 'spiece.model', 'model.safetensors', '2_Dense/model.safetensors', 'README.md']),
    'bert': ('FacebookAI/roberta-large',
             '722cf37b1afa9454edce342e7895e588b6ff1d59', 'roberta-large',
             ['*.json', 'vocab.json', 'merges.txt', 'model.safetensors', 'README.md']),
    'rsccm': ('BiliSakura/RSCCM',
              'f6e0bf06a04602dfbe831d4f9c1ee3670cdf2b27', 'RSCCM',
              ['config.json', 'generation_config.json', 'preprocessor_config.json',
               'tokenizer_config.json', 'special_tokens_map.json', 'added_tokens.json',
               'chat_template.json', 'vocab.json', 'merges.txt',
               'model.safetensors.index.json', 'model-*.safetensors', 'README.md']),
}

# Public Hub metadata checked on 2026-10-07. Hashes cover the actual shard bytes.
RSCCM_SHARDS = {
    'model-00001-of-00004.safetensors': (4968243304, '1bcdc1f4ab102fcd5e3a7bb4f0af40300c115310a4c1fcf225832d655ea927e5'),
    'model-00002-of-00004.safetensors': (4991495816, '7a6adeb2a688a5accd9118336caa586ad723fe3d90136a4e49ec59d041275e3d'),
    'model-00003-of-00004.safetensors': (4932751040, '8f77901fa9f48662309688f9cd5cfa46c89fa7219a085748e62e9b044c6514b0'),
    'model-00004-of-00004.safetensors': (1691924384, '1186b082375442cc22a1cd7e2ccdce9b162f5f37261548072e9f75db7a961e53'),
}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=MODELS, required=True)
    p.add_argument('--root', type=Path, default=Path('.venv/rscc-semantic/models'))
    p.add_argument('--execute', action='store_true', help='Authorize network and disk writes')
    a = p.parse_args(argv)
    repo, revision, folder, patterns = MODELS[a.model]
    destination = a.root / folder
    plan = {'model': repo, 'revision': revision, 'destination': str(destination),
            'execute': a.execute, 'patterns': patterns}
    if a.model == 'rsccm':
        plan['weight_bytes'] = sum(size for size, _ in RSCCM_SHARDS.values())
        plan['minimum_free_bytes'] = plan['weight_bytes'] + 3 * 1024**3
    print(json.dumps(plan, indent=2))
    if not a.execute:
        return
    # A fresh target protects existing local evaluators and partial downloads.
    if destination.exists() or destination.is_symlink():
        p.error('Destination exists; inspect it and select a new --root')
    if a.model == 'rsccm':
        # Refuse a disconnected external drive, rather than downloading to Linux.
        if not a.root.is_dir():
            p.error('Create --root on the mounted destination before downloading')
        if shutil.disk_usage(a.root).free < plan['minimum_free_bytes']:
            p.error('Insufficient disk space for RSCCM and a 3 GiB margin')
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=repo, revision=revision, local_dir=destination,
                      allow_patterns=patterns, max_workers=2)
    required = ['config.json']
    if a.model == 'rsccm':
        required += [*RSCCM_SHARDS, 'model.safetensors.index.json', 'preprocessor_config.json',
                     'tokenizer_config.json', 'vocab.json', 'merges.txt', 'chat_template.json']
    else:
        required += ['model.safetensors']
        required += ['modules.json', '2_Dense/model.safetensors', 'spiece.model'] if a.model == 'st5' else ['vocab.json', 'merges.txt']
    if not all((destination / name).is_file() for name in required):
        raise RuntimeError('Incomplete download; preserve files and inspect before using')
    from captioning.protocol import digest
    inventory = dict(plan, files={str(f.relative_to(destination)): digest(f)
                                 for f in destination.rglob('*') if f.is_file() and '.cache' not in f.parts})
    if a.model == 'rsccm':
        for name, (size, expected) in RSCCM_SHARDS.items():
            if (destination / name).stat().st_size != size or inventory['files'][name] != expected:
                raise RuntimeError('RSCCM shard failed size/SHA256 verification: ' + name)
    with (destination / 'download-inventory.json').open('x') as f:
        json.dump(inventory, f, indent=2)


if __name__ == '__main__':
    main()
