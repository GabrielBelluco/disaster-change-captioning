"""Casos externos sem referência: conferir, executar manualmente e comparar.

O padrão só confere entradas. --execute usa processos separados por modelo;
--report-only monta a galeria das saídas completas, sem carregar pesos.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import random
import shlex
import sys
import time

from captioning import qwen as q

MODELS = ('chg2cap', 'qwen', 'rsccm')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', nargs='+', required=True, help='Pastas com manifesto e protocolo de caso')
    p.add_argument('--output', required=True, help='Pasta nova para esta comparação')
    p.add_argument('--model', choices=(*MODELS, 'all'), default='all')
    p.add_argument('--chg-run', default='output/rscc/rscc-full-session-04')
    p.add_argument('--prepared', default='data/RSCC/prepared/rscc-full-v1')
    p.add_argument('--qwen-config', default='data/RSCC/prepared/rscc-full-v1/qwen-config.json')
    p.add_argument('--rsccm-config', default='data/RSCC/prepared/rscc-full-v1/rsccm-config.json')
    p.add_argument('--seconds', type=int, default=1800, help='Limite rígido POR modelo, incluindo preparação')
    action = p.add_mutually_exclusive_group()
    action.add_argument('--execute', action='store_true')
    action.add_argument('--report-only', action='store_true')
    p.add_argument('--refresh-gallery', action='store_true',
                   help='Com --report-only, atualizar só o HTML, preservando a versão anterior')
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    return p


def case_path(root, value):
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError('Imagem fora do caso ou ausente: ' + value)
    return path


def case_records(datasets):
    """Validate pixels/provenance; triage, event and reference never enter prompts."""
    from PIL import Image
    rows, manifests = [], {}
    for value in datasets:
        root = q.local(value).resolve()
        protocol = q.read(root / 'protocolo-proposto.json')
        manifest = root / 'manifest.jsonl'
        hashed = q.digest(manifest)
        if hashed != protocol['manifest_sha256']:
            raise ValueError('Manifesto do caso mudou: ' + str(root))
        records = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
        if not records or len(records) != protocol['pairs']:
            raise ValueError('Contagem do caso incorreta')
        manifests[str(root)] = {'manifest_sha256': hashed,
                               'case_protocol_sha256': q.digest(root / 'protocolo-proposto.json')}
        for row in records:
            if row.get('reference') is not None:
                raise ValueError('Casos exploratórios exigem reference=null')
            # Intentionally select only fields needed for provenance and pixels.
            record = {'id': row['id'], 'dataset': str(root), 'reference': None}
            for side in ('before', 'after'):
                path = case_path(root, row[side])
                if q.digest(path) != row[side + '_sha256']:
                    raise ValueError('Imagem modificada: ' + row['id'])
                with Image.open(path) as im:
                    if im.mode != 'RGB' or list(im.size) != row['image_size']:
                        raise ValueError('Dimensões/modo diferentes do manifesto')
                    im.verify()
                record[side] = str(path)
                record[side + '_sha256'] = row[side + '_sha256']
            rows.append(record)
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('IDs duplicados entre casos')
    return rows, manifests


def chg_metadata(a, verify_weights=False):
    run, prepared = q.local(a.chg_run), q.local(a.prepared)
    result, config = q.read(run / 'result.json'), q.read(run / 'config.json')
    checkpoint = run / 'best.pth'
    if not checkpoint.is_file():
        raise ValueError('Checkpoint ausente')
    if verify_weights and q.digest(checkpoint) != result['checkpoint_sha256']:
        raise ValueError('Checkpoint difere do resultado do treino')
    for field, filename in [('manifest_sha256', 'manifest.jsonl'), ('vocab_sha256', 'vocab.json')]:
        if q.digest(prepared / filename) != config[field]:
            raise ValueError('Dados preparados diferentes do treino: ' + filename)
    for name, expected in config['code_sha256'].items():
        if q.digest(q.local(name)) != expected:
            raise ValueError('Fonte do treino mudou: ' + name)
    return {'checkpoint': str(checkpoint.resolve()), 'epoch': result['selected_epoch'],
            'checkpoint_sha256': result['checkpoint_sha256'], 'prepared': str(prepared.resolve()),
            'manifest_sha256': config['manifest_sha256'], 'vocab_sha256': config['vocab_sha256'],
            'generation_limit': q.read(prepared / 'chg2cap-config.json')['generation_limit'],
            'checkpoint_bytes_hashed': verify_weights}


def preflight(a):
    rows, manifests = case_records(a.dataset)
    models = MODELS if a.model == 'all' else (a.model,)
    configurations = {}
    for model in models:
        if model == 'chg2cap':
            configurations[model] = chg_metadata(a)
        else:
            c = q.configuration(getattr(a, model + '_config'))
            expected = 'BiliSakura/RSCCM' if model == 'rsccm' else 'Qwen/Qwen2.5-VL-3B-Instruct'
            if c['model_id'] != expected:
                raise ValueError('Identidade de modelo/configuração incorreta')
            if not q.local(c['model_dir']).is_dir():
                raise ValueError('Pasta de pesos indisponível; confira conexão/montagem do SSD: '
                                 + str(q.local(c['model_dir'])))
            q.model_inventory(c, verify=False)
            if not (q.local(c['environment']) / 'bin/python').is_file():
                raise ValueError('Ambiente ausente')
            configurations[model] = c
    if a.model == 'all':
        for key in ('prompt', 'image_size', 'min_pixels', 'max_pixels', 'max_new_tokens',
                    'do_sample', 'num_beams', 'repetition_penalty', 'dtype', 'seed'):
            if configurations['qwen'][key] != configurations['rsccm'][key]:
                raise ValueError('Condição VLM diferente entre modelos: ' + key)
    sources = [*sorted((q.ROOT / 'captioning').glob('*.py')),
               q.ROOT/'model/model_encoder.py', q.ROOT/'model/model_decoder.py',
               q.ROOT/'data/RSCC/rscc.py']
    return rows, {'cases': manifests, 'models': configurations, 'pairs': len(rows),
                  'seconds_per_model': a.seconds, 'reference_text_metrics': False,
                  'input': 'before/after pixels and fixed VLM prompt only',
                  'interpretation': 'Previously consulted Brazilian cases; exploratory evaluation',
                  'source_sha256': {str(p.relative_to(q.ROOT)): q.digest(p) for p in sources}}


def load_chg(a, info):
    import torch
    from captioning.evaluate import validate_checkpoint
    from model.model_encoder import Encoder, AttentiveEncoder
    from model.model_decoder import DecoderTransformer
    cached = Path(torch.hub.get_dir()) / 'checkpoints/resnet101-63fe2227.pth'
    if not cached.is_file():
        raise ValueError('ResNet101 precisa estar no cache local; download não permitido aqui')
    state = torch.load(info['checkpoint'], map_location='cpu', weights_only=True)
    prepared = q.local(a.prepared)
    vocab = q.read(prepared / 'vocab.json')
    validate_checkpoint(state, vocab, info['manifest_sha256'], info['vocab_sha256'],
                        q.read(prepared / 'audit.json'), q.local(a.chg_run))
    if state['epoch'] != info['epoch']:
        raise ValueError('Época difere do resultado salvo')
    encoder = Encoder('resnet101').cuda().eval()
    attentive = AttentiveEncoder(3, [16, 16, 2048], 8, 512, 2048, .1).cuda().eval()
    decoder = DecoderTransformer(2048, 2048, len(vocab), state['config']['max_length'], vocab, 8, 1, .1).cuda().eval()
    for module, key in [(encoder, 'encoder_dict'), (attentive, 'encoder_trans_dict'), (decoder, 'decoder_dict')]:
        module.load_state_dict(state[key], strict=True)
        module.requires_grad_(False)
    decoder.max_lengths = info['generation_limit']
    return encoder, attentive, decoder, vocab


def chg_prediction(bundle, images):
    import numpy as np
    import torch
    from PIL import Image
    encoder, attentive, decoder, vocab = bundle
    mean = torch.tensor([.485, .456, .406]).view(3, 1, 1)
    std = torch.tensor([.229, .224, .225]).view(3, 1, 1)
    tensors = []
    for im in images:
        data = np.array(im.resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.
        tensors.append(((torch.from_numpy(data).permute(2, 0, 1) - mean) / std).unsqueeze(0).cuda())
    with torch.inference_mode():
        x, y = encoder(*tensors)
        x, y = attentive(x, y)
        ids = decoder.sample(x, y, k=1)
    inverse = {i: word for word, i in vocab.items()}
    raw = ' '.join(inverse[i] for i in ids if i not in (0, 2, 3))
    return {'raw_prediction': raw, 'generated_token_ids': ids, 'ended_with_eos': ids[-1] == 3,
            'output_cap_reached': ids[-1] != 3, 'effective_image_hw': [[256, 256], [256, 256]]}


def load_vlm(c, out):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, GenerationConfig
    from captioning.qwen_worker import placement_options, generation_options
    processor = AutoProcessor.from_pretrained(str(q.local(c['model_dir'])), local_files_only=True,
        trust_remote_code=False, min_pixels=c['min_pixels'], max_pixels=c['max_pixels'], use_fast=False)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(q.local(c['model_dir'])),
        local_files_only=True, trust_remote_code=False, use_safetensors=True,
        torch_dtype=getattr(torch, c['dtype']), attn_implementation=c['attention'], **placement_options(c)).eval()
    model.requires_grad_(False)
    gen = GenerationConfig(eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=processor.tokenizer.pad_token_id, bos_token_id=model.generation_config.bos_token_id)
    options = generation_options(c)
    gen, unused = model._prepare_generation_config(gen, **options)
    if unused or any(getattr(gen, k) != v for k, v in options.items() if k != 'use_model_defaults'):
        raise ValueError('Configuração efetiva de geração divergente')
    q.write_new(out / 'effective-generation.json', dict(gen.to_dict(), execution_controls=options))
    q.write_new(out / 'model-placement.json', {k: str(v) for k, v in model.hf_device_map.items()})
    return processor, model, gen, options


def vlm_prediction(bundle, images, c):
    import torch
    from PIL import Image
    processor, model, gen, options = bundle
    images = [im.resize((c['image_size'], c['image_size']), Image.Resampling.BICUBIC) for im in images]
    text = processor.apply_chat_template(q.messages(c['prompt']), tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=images, padding=True, return_tensors='pt')
    grids = inputs['image_grid_thw'].tolist()
    if len(grids) != 2:
        raise ValueError('Esperadas duas imagens')
    length = inputs['input_ids'].shape[1]
    cfg = getattr(model.config, 'text_config', model.config)
    if length + c['max_new_tokens'] > cfg.max_position_embeddings:
        raise ValueError('Contexto excedido')
    with torch.inference_mode():
        ids = model.generate(**inputs.to('cuda:0'), generation_config=gen, **options)[0, length:].tolist()
    if not ids:
        raise ValueError('Geração vazia')
    raw = processor.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    eos = gen.eos_token_id if isinstance(gen.eos_token_id, list) else [gen.eos_token_id]
    ended = ids[-1] in eos
    return {'raw_prediction': raw, 'generated_token_ids': ids, 'ended_with_eos': ended,
            'output_cap_reached': not ended and len(ids) >= c['max_new_tokens'],
            'effective_image_hw': [[g[1] * processor.image_processor.patch_size,
                                    g[2] * processor.image_processor.patch_size] for g in grids]}


def worker(a):
    started = time.monotonic()
    rows, plan = preflight(a)
    out = q.local(a.output) / a.model
    q.new_path(out)
    out.mkdir(parents=True)
    done, error, gpu_ready = [], None, False
    try:
        # Record evidence before model loading; preserve partial predictions on any failure.
        c = plan['models'][a.model]
        if a.model == 'chg2cap':
            c.update(chg_metadata(a, verify_weights=True))
        else:
            plan['versions'] = q.versions()
            plan['model_inventory_sha256'] = q.object_digest(q.model_inventory(c))
        import torch
        from PIL import Image
        if not torch.cuda.is_available() or torch.version.hip is None:
            raise ValueError('GPU ROCm indisponível')
        torch.set_num_threads(4)
        torch.manual_seed(7)
        torch.cuda.manual_seed_all(7)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.cuda.reset_peak_memory_stats()
        gpu_ready = True
        plan.update(model=a.model, started_at=q.now(), gpu=torch.cuda.get_device_name(0),
                    test_evaluated=False, torch_version=torch.__version__, hip_version=torch.version.hip)
        q.write_new(out / 'protocol.json', plan)
        bundle = load_chg(a, c) if a.model == 'chg2cap' else load_vlm(c, out)
        with (out / 'predictions.jsonl').open('x') as stream:
            for row in rows:
                if time.monotonic() - started >= a.seconds:
                    raise TimeoutError('Limite entre pares atingido')
                images = []
                for side in ('before', 'after'):
                    if q.digest(Path(row[side])) != row[side + '_sha256']:
                        raise ValueError('Imagem alterada após conferência')
                    with Image.open(row[side]) as im:
                        images.append(im.convert('RGB'))
                torch.cuda.synchronize()
                tick = time.monotonic()
                pred = chg_prediction(bundle, images) if a.model == 'chg2cap' else vlm_prediction(bundle, images, c)
                torch.cuda.synchronize()
                if not pred['raw_prediction'].strip():
                    raise ValueError('Legenda vazia')
                result = dict(row, model=a.model, pair_wall_seconds=time.monotonic()-tick, **pred)
                stream.write(json.dumps(result, ensure_ascii=False) + '\n')
                stream.flush()
                done.append(result)
                print(json.dumps({'model': a.model, 'done': len(done), 'total': len(rows)}), flush=True)
    except BaseException as exc:
        error = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        q.write_new(out / 'predictions.json', done)
        q.write_new(out / 'status.json', {'status': 'incomplete' if error else 'completed',
            'completed_pairs': len(done), 'requested_pairs': len(rows), 'error': error,
            'wall_seconds': time.monotonic()-started, 'predictions_sha256': q.digest(out / 'predictions.json'),
            'output_cap_reached': sum(r['output_cap_reached'] for r in done),
            'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated() if gpu_ready else None,
            'peak_gpu_reserved_bytes': torch.cuda.max_memory_reserved() if gpu_ready else None,
            'test_evaluated': False, 'text_metrics_computed': False})


def report(a):
    rows, manifests = case_records(a.dataset)
    root = q.local(a.output)
    target = root / 'comparacao.html'
    refresh = getattr(a, 'refresh_gallery', False)
    backup = root / 'comparacao-anterior-v1.html'
    if refresh:
        if not target.is_file():
            raise ValueError('Galeria existente necessária para atualizar')
        q.new_path(backup)
    else:
        q.new_path(target)
    outputs = {}
    recorded_sources = None
    vlm_configurations = {}
    for model in MODELS:
        folder = root / model
        status, protocol = q.read(folder / 'status.json'), q.read(folder / 'protocol.json')
        if status['status'] != 'completed' or protocol['cases'] != manifests or protocol['model'] != model:
            raise ValueError('Saída incompleta/de outro caso ou modelo: ' + model)
        if model == MODELS[0]:
            recorded_sources = protocol.get('source_sha256')
        elif protocol.get('source_sha256') != recorded_sources:
            raise ValueError('Código mudou entre as execuções; comparar os protocolos antes de consolidar')
        if model != 'chg2cap':
            vlm_configurations[model] = protocol['models'][model]
        if q.digest(folder / 'predictions.json') != status['predictions_sha256']:
            raise ValueError('Predições modificadas')
        predictions = q.read(folder / 'predictions.json')
        if [p['id'] for p in predictions] != [r['id'] for r in rows] or status['completed_pairs'] != len(rows):
            raise ValueError('IDs/ordem incompletos')
        for row, pred in zip(rows, predictions):
            if pred['reference'] is not None or pred['model'] != model or any(
                    pred[side+'_sha256'] != row[side+'_sha256'] for side in ('before','after')):
                raise ValueError('Predição de outro par/modelo')
        outputs[model] = {p['id']: p for p in predictions}
    for field in ('prompt', 'image_size', 'min_pixels', 'max_pixels', 'max_new_tokens',
                  'do_sample', 'num_beams', 'repetition_penalty', 'dtype', 'seed'):
        if vlm_configurations['qwen'].get(field) != vlm_configurations['rsccm'].get(field):
            raise ValueError('Condições VLM diferentes nas saídas: ' + field)
    key = hashlib.sha256(json.dumps(manifests,sort_keys=True).encode()).hexdigest()
    order_map = {}
    pairs = []
    display_metadata = {}
    for dataset in {row['dataset'] for row in rows}:
        display_metadata.update({r['id']: r for r in
            (json.loads(line) for line in (Path(dataset)/'manifest.jsonl').read_text().splitlines() if line.strip())})
    for row in rows:
        # Dates and credits are display metadata only, never generation inputs.
        source = display_metadata[row['id']]
        pair = {'id': row['id'], 'case': Path(row['dataset']).name, 'models': {},
                'credit': source.get('credit', 'Copernicus Sentinel data'), 'dates': {}}
        for side in ('before','after'):
            pair[side] = 'data:image/png;base64,' + base64.b64encode(Path(row[side]).read_bytes()).decode()
            temporal = source.get(side+'_source', {})
            pair['dates'][side] = temporal.get('datetime_tile_utc', temporal.get('datetime', ''))[:10]
        order = list(MODELS)
        random.Random('17:' + row['id']).shuffle(order)
        order_map[row['id']] = order
        pair['order'] = order
        for model in order:
            pred = outputs[model][row['id']]
            name = ('Chg2Cap época ' + str(q.read(root/model/'protocol.json')['models'][model]['epoch'])
                    if model=='chg2cap' else 'RSCCM · pesos dos autores, base 7B'
                    if model=='rsccm' else 'Qwen2.5-VL-3B-Instruct · generalista')
            pair['models'][model] = {'name': name, 'caption': pred['raw_prediction'],
                                     'output_cap_reached': pred['output_cap_reached']}
        pairs.append(pair)
    prediction_hashes = {m: q.digest(root/m/'predictions.json') for m in MODELS}
    comparison_key = hashlib.sha256(json.dumps({'cases': manifests, 'predictions': prediction_hashes},sort_keys=True).encode()).hexdigest()
    payload = {'cases': manifests, 'models': list(MODELS), 'order': order_map, 'pairs': pairs,
               'review_key': 'cases-v2-'+comparison_key,
               'legacy_review_key': 'cases-'+key if refresh else None,
               'predictions_sha256': prediction_hashes}
    page = gallery_html(payload)
    if refresh:
        target.replace(backup)
    target.write_text(page, encoding='utf-8')
    print('Galeria:', target)


def gallery_html(payload):
    """One-pair viewer, based on the preserved Brazilian galleries.

    Only presentation changes: original captions/pixels, deterministic model
    order and the previous flat localStorage review keys are retained.
    """
    template = r'''<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Brasil · comparação dos três modelos</title><style>
:root{color-scheme:light;--ink:#18332f;--muted:#556b66;--line:#cfddd6;--accent:#156d60;--paper:#f3f6f2}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
header{background:#183b34;color:white;padding:24px max(24px,calc((100vw - 1420px)/2))}h1{font-size:28px;margin:4px 0}header p{margin:5px 0;color:#d7e9df}.eyebrow{text-transform:uppercase;letter-spacing:2px;font-size:12px}
.layout{display:grid;grid-template-columns:200px minmax(0,1fr);gap:24px;max-width:1460px;margin:auto;padding:24px}nav{position:sticky;top:20px;align-self:start;max-height:90vh;overflow:auto}button,input,select,textarea{font:inherit}
button{cursor:pointer;border:1px solid var(--line);border-radius:7px;padding:8px 12px;background:white;color:var(--ink)}button:hover{background:#edf5ef;border-color:var(--accent)}button:focus-visible,input:focus-visible,select:focus-visible,textarea:focus-visible,summary:focus-visible{outline:3px solid #cb810b;outline-offset:2px}button:disabled{opacity:.4;cursor:default}
nav button{display:block;width:100%;text-align:left;margin:5px 0;font-size:14px}nav button[aria-current=true]{background:var(--accent);color:white}.navtitle,.hint,.small{font-size:13px;color:var(--muted)}.navtitle{margin:16px 0 6px}
.topline,.toolbar,.export{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.topline{justify-content:space-between;margin-bottom:16px}h2{margin:0;font-size:23px}h3{font-size:18px;margin:0 0 10px}
.card,details{background:white;border:1px solid var(--line);border-radius:12px;padding:20px;margin:0 0 16px}.stage{display:grid;grid-template-columns:minmax(260px,540px) minmax(250px,1fr);gap:24px}
.viewer{position:relative;width:100%;max-width:512px;aspect-ratio:1;touch-action:none;overflow:hidden;border-radius:6px;background:#152822;cursor:ew-resize}.viewer img{position:absolute;inset:0;width:100%;height:100%;image-rendering:pixelated;pointer-events:none;user-select:none}
.divider{position:absolute;top:0;bottom:0;left:50%;width:2px;background:white;pointer-events:none;box-shadow:0 0 3px #000}.handle{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);background:white;border-radius:50%;width:38px;height:38px;display:grid;place-items:center;box-shadow:0 2px 12px #0008}
.datelabel{position:absolute;top:10px;background:#102d29d9;color:white;padding:4px 8px;font-size:12px;pointer-events:none;border-radius:4px}.beforelabel{left:10px}.afterlabel{right:10px}.range{display:block;width:100%;max-width:512px;margin:14px 0;accent-color:var(--accent)}.toolbar{margin:12px 0}.toolbar button{font-size:13px;padding:6px 9px}
.sidepairs{display:flex;gap:12px}.sidepairs[hidden]{display:none}.sidepairs figure{margin:0;flex:1;min-width:0}.sidepairs img{width:100%;image-rendering:pixelated}.sidepairs figcaption{font-size:13px}
.field{display:block;font-size:14px;font-weight:600;margin:12px 0 5px}textarea,input[type=text],select{display:block;width:100%;padding:8px;border:1px solid var(--line);border-radius:6px;background:white;color:var(--ink)}textarea{min-height:75px;resize:vertical}
summary{cursor:pointer;font-weight:600}.captions{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;margin-top:18px}.caption{background:#f2f6f2;border-left:3px solid var(--accent);padding:14px;font-size:15px;line-height:1.65;white-space:pre-wrap;overflow-wrap:anywhere}.captioncard{min-width:0}.modelnote{min-height:90px}.captioncard details{padding:10px;font-size:13px}
.export{margin-top:14px}.saveinfo{font-size:13px;min-height:22px;color:var(--muted)}footer{font-size:13px;color:var(--muted);padding:8px}.notice{background:#fcf8ee;border-left:4px solid #c08825;padding:12px;font-size:14px}a{color:var(--accent)}
@media(max-width:1100px){.stage{grid-template-columns:1fr}.viewer{margin:auto}.range{margin:14px auto}.captions{grid-template-columns:1fr}}
@media(max-width:700px){.layout{display:block;padding:12px}nav{position:static;display:flex;gap:6px;max-height:none;overflow:auto;margin-bottom:14px}nav button{min-width:120px;margin:0}nav .navtitle{display:none}header{padding:18px}h1{font-size:23px}.card,details{padding:14px}}
</style></head><body>
<header><div class="eyebrow">Estudo exploratório · Sentinel-2 RGB</div><h1>Brasil: imagens e legendas de três modelos</h1><p id="overview"></p></header>
<noscript><p>Ative JavaScript para ver os pares e usar o deslizador. As predições originais estão nas subpastas dos modelos.</p></noscript>
<div class="layout"><nav id="nav" aria-label="Escolher recorte"></nav><main>
<div class="topline"><div><h2 id="pairtitle"></h2><span id="progress" class="small"></span></div><div><button id="prev">← Anterior</button> <button id="next">Próximo →</button></div></div>
<div class="card"><div class="stage"><section aria-label="Comparação antes e depois">
<div class="viewer" id="viewer"><img id="before" alt="Antes" draggable="false"><img id="after" alt="Depois" draggable="false"><div class="divider" id="divider"><div class="handle">↔</div></div><span class="datelabel beforelabel" id="beforelabel"></span><span class="datelabel afterlabel" id="afterlabel"></span></div>
<input class="range" id="slider" type="range" min="0" max="100" value="50" aria-label="Antes à esquerda e depois à direita">
<div class="toolbar"><button id="onlybefore">Só antes</button><button id="half">Dividir ao meio</button><button id="onlyafter">Só depois</button><button id="sidebutton" aria-expanded="false">Lado a lado</button><label class="small" for="zoom">Tamanho</label><select id="zoom" style="display:inline;width:auto"><option value="512">512 px</option><option value="256">256 px nativos</option></select></div>
<div class="sidepairs" id="sidepairs" hidden><figure><img id="sidebefore" alt="Antes lado a lado"><figcaption id="sidedatebefore"></figcaption></figure><figure><img id="sideafter" alt="Depois lado a lado"><figcaption id="sidedateafter"></figcaption></figure></div>
<p class="hint">Arraste a linha ou use a barrinha. À esquerda: antes; à direita: depois. A ampliação não acrescenta detalhes aos pixels originais.</p>
</section><section aria-label="Registro das evidências"><h3>1. Observe antes de ler as legendas</h3><p class="small">Anote o que mudou e onde. Descreva o que está visível, sem completar a imagem com a notícia do desastre.</p>
<label class="field" for="reviewer">Seu nome ou código</label><input type="text" id="reviewer" placeholder="Identificação do revisor">
<label class="field" for="change">Mudança aparente</label><select id="change"><option value="">Ainda não avaliado</option><option>Clara</option><option>Sutil/localizada</option><option>Sem mudança aparente relevante</option><option>Ambígua/indeterminável</option></select>
<label class="field" for="evidence">Evidência e região</label><textarea id="evidence" placeholder="O que mudou entre as duas imagens?"></textarea>
<label class="field" for="confidence">Confiança</label><select id="confidence"><option value="">Ainda não avaliada</option><option>Alta</option><option>Média</option><option>Baixa</option></select>
<label class="field" for="limits">Limites da observação</label><textarea id="limits" placeholder="Nuvens, sombras, resolução ou dúvida sobre a mudança."></textarea><div id="saveinfo" class="saveinfo" role="status"></div>
</section></div></div>
<details id="captionsection"><summary>2. Mostrar legendas e avaliar os três modelos</summary>
<p class="small">Textos originais em inglês, sem alteração. As novas legendas ainda não têm tradução de apoio. A ordem A/B/C varia por recorte; não indica classificação. O ocultamento dos nomes não torna estes casos já consultados uma avaliação cega independente.</p>
<div class="toolbar"><label><input type="checkbox" id="names"> Mostrar nomes dos modelos</label></div><div class="captions" id="captions"></div></details>
<details><summary>3. Protocolo e limites desta comparação</summary><p>Chg2Cap EBD+xBD, época 19; Qwen2.5-VL-3B-Instruct generalista; RSCCM com pesos publicados dos autores, base Qwen2.5-VL-7B. Sem treinamento novo nos casos brasileiros.</p>
<p>Qwen e RSCCM receberam as duas imagens e o mesmo prompt fixo, sem tipo de evento ou referência fornecidos. O Chg2Cap recebeu somente as imagens. Recortes RGB nativos de 256 pixels; processamento VLM ampliado não recupera detalhe espacial.</p>
<p class="notice">Sem referências textuais verificadas, não há BLEU/METEOR ou ranking quantitativo nesta galeria. Fichas vazias não são avaliação concluída. Verificar mudança principal, omissões, afirmações sem suporte, inversão temporal e repetição.</p></details>
<div class="card"><h3>Salvar sua revisão</h3><p class="small">As notas ficam neste navegador quando o armazenamento local está disponível. Exporte para guardar ou compartilhar. Nenhuma resposta é enviada à internet.</p><div class="export"><button id="export">Exportar avaliação JSON</button><button id="exportcsv">Exportar avaliação CSV</button></div></div>
<footer id="credit"></footer></main></div>
<script id="payload" type="application/json">__PAYLOAD__</script><script>
'use strict';
const D=JSON.parse(document.getElementById('payload').textContent), $=id=>document.getElementById(id), key=D.review_key;
let saved={}, index=0, storage=true;
try{const current=localStorage.getItem(key),legacy=!current&&D.legacy_review_key?localStorage.getItem(D.legacy_review_key):null;saved=JSON.parse(current||legacy||'{}');if(!saved||typeof saved!=='object'||Array.isArray(saved))saved={};}catch(e){storage=false;}
const fields=['change','evidence','confidence','limits'];
function fieldKey(id,field){return id+':'+field;}
function persist(){try{localStorage.setItem(key,JSON.stringify(saved));storage=true;}catch(e){storage=false;}$('saveinfo').textContent=storage?'Ficha salva neste navegador.':'Armazenamento indisponível: exporte antes de fechar.';updateNav();}
function el(tag,text,cls){const x=document.createElement(tag);if(text!==undefined)x.textContent=text;if(cls)x.className=cls;return x;}
function humanDate(v){return v?v.split('-').reverse().join('/'):'data não informada';}
function slider(v){v=Math.min(100,Math.max(0,Number(v)));$('slider').value=v;$('after').style.clipPath=`inset(0 0 0 ${v}%)`;$('divider').style.left=v+'%';$('beforelabel').hidden=v<5;$('afterlabel').hidden=v>95;}
function updateNav(){const p=D.pairs[index];Array.from($('nav').querySelectorAll('button')).forEach((b,i)=>{b.setAttribute('aria-current',String(i===index));const id=D.pairs[i].id;b.textContent=id.split('-').slice(-1)[0]+(saved[fieldKey(id,'evidence')]?' · anotado':'');});$('progress').textContent=`Par ${index+1} de ${D.pairs.length} · ${p.case} · ${humanDate(p.dates.before)} → ${humanDate(p.dates.after)}`;}
function bind(area,id,field){area.value=saved[fieldKey(id,field)]||'';area.addEventListener('input',()=>{saved[fieldKey(id,field)]=area.value;persist();});}
function captionCards(){const p=D.pairs[index];$('captions').replaceChildren();p.order.forEach((model,j)=>{const box=el('section',undefined,'captioncard'),r=p.models[model],title=$('names').checked?r.name:'Legenda '+String.fromCharCode(65+j);box.append(el('h3',title),el('p',r.caption,'caption'),el('p','Limite de geração atingido: '+(r.output_cap_reached?'sim':'não')+'.','hint'));
 const label=el('label','Fidelidade à mudança principal','field'),sel=el('select');[['','Ainda não avaliada'],['fiel','Fiel ao que é visível'],['parcial','Parcial: acertos e problemas'],['nao_fiel','Não fiel à mudança visível'],['indeterminavel','Indeterminável nesta imagem']].forEach(([v,t])=>{const o=el('option',t);o.value=v;sel.append(o);});sel.value=saved[fieldKey(p.id,model+':assessment')]||'';sel.setAttribute('aria-label','Fidelidade: '+title);sel.onchange=()=>{saved[fieldKey(p.id,model+':assessment')]=sel.value;persist();};label.append(sel);box.append(label);
 const noteLabel=el('label','Omissões, afirmações sem suporte, inversão temporal e repetição','field'),note=el('textarea',undefined,'modelnote');note.dataset.field=model;note.setAttribute('aria-label','Observações: '+title);bind(note,p.id,model);noteLabel.append(note);box.append(noteLabel);const identity=el('details');identity.append(el('summary','Identificar modelo'),el('p',r.name));box.append(identity);$('captions').append(box);});}
function render(){const p=D.pairs[index];$('pairtitle').textContent=p.id;for(const s of ['before','after']){$(s).src=p[s];$('side'+s).src=p[s];const label=(s==='before'?'Antes':'Depois')+' · '+humanDate(p.dates[s]);$(s+'label').textContent=label;$('sidedate'+s).textContent=label;}fields.forEach(f=>{$(f).value=saved[fieldKey(p.id,f)]||'';});$('captionsection').open=false;$('credit').textContent=p.credit+' · Sem referências verificadas · imagens incorporadas nesta página.';slider(50);captionCards();updateNav();$('prev').disabled=index===0;$('next').disabled=index===D.pairs.length-1;$('saveinfo').textContent=storage?'Notas anteriores recuperadas quando disponíveis.':'Armazenamento indisponível: exporte antes de fechar.';}
let lastCase='';D.pairs.forEach((p,i)=>{if(lastCase!==p.case){$('nav').append(el('p',p.case,'navtitle'));lastCase=p.case;}const b=el('button');b.onclick=()=>{index=i;render();};$('nav').append(b);});
$('overview').textContent=`${D.pairs.length} pares · três modelos · antes/depois e ficha de revisão`;
fields.forEach(f=>{$(f).addEventListener(f==='change'||f==='confidence'?'change':'input',()=>{saved[fieldKey(D.pairs[index].id,f)]=$(f).value;persist();});});
$('reviewer').value=saved.__reviewer||'';$('reviewer').oninput=()=>{saved.__reviewer=$('reviewer').value;persist();};
$('prev').onclick=()=>{if(index>0){index--;render();}};$('next').onclick=()=>{if(index<D.pairs.length-1){index++;render();}};
$('slider').oninput=()=>slider($('slider').value);$('onlybefore').onclick=()=>slider(100);$('onlyafter').onclick=()=>slider(0);$('half').onclick=()=>slider(50);
function pointer(e){const r=$('viewer').getBoundingClientRect();slider((e.clientX-r.left)/r.width*100);}
$('viewer').onpointerdown=e=>{$('viewer').setPointerCapture(e.pointerId);pointer(e);};$('viewer').onpointermove=e=>{if($('viewer').hasPointerCapture(e.pointerId))pointer(e);};$('viewer').onpointerup=e=>{if($('viewer').hasPointerCapture(e.pointerId))$('viewer').releasePointerCapture(e.pointerId);};
$('sidebutton').onclick=()=>{$('sidepairs').hidden=!$('sidepairs').hidden;$('sidebutton').setAttribute('aria-expanded',String(!$('sidepairs').hidden));};
$('zoom').onchange=()=>{$('viewer').style.maxWidth=$('zoom').value+'px';$('slider').style.maxWidth=$('zoom').value+'px';};$('names').onchange=captionCards;
function download(text,type,name){const url=URL.createObjectURL(new Blob([text],{type})),a=el('a');a.href=url;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);}
$('export').onclick=()=>{const {pairs,review_key,...provenance}=D;download(JSON.stringify({schema:'cases-review-v2',provenance,reviewer:$('reviewer').value,date:new Date().toISOString(),reviews:saved},null,2),'application/json','revisao-brasil.json');};
function csvCell(v){const text=String(v??'');return '"'+(/^[=+@\-\t\r\n]/.test(text)?"'":'')+text.replaceAll('"','""')+'"';}
$('exportcsv').onclick=()=>{const rows=[['id','caso','modelo','revisor','mudanca','evidencia','confianca','limites','fidelidade','observacoes']];D.pairs.forEach(p=>p.order.forEach(m=>rows.push([p.id,p.case,m,$('reviewer').value,...fields.map(f=>saved[fieldKey(p.id,f)]||''),saved[fieldKey(p.id,m+':assessment')]||'',saved[fieldKey(p.id,m)]||''])));download('\ufeff'+rows.map(r=>r.map(csvCell).join(',')).join('\r\n'),'text/csv;charset=utf-8','revisao-brasil.csv');};
render();
</script></body></html>'''
    serialized = json.dumps(payload, ensure_ascii=False).replace('<', '\\u003c')
    return template.replace('__PAYLOAD__', serialized)


def main(argv=None):
    a = parser().parse_args(argv)
    if a.refresh_gallery and not a.report_only:
        raise ValueError('--refresh-gallery exige --report-only; não executa modelos')
    if not 60 <= a.seconds <= 7200:
        raise ValueError('Orçamento por modelo deve estar entre 60 e 7200 segundos')
    if a.report_only:
        report(a)
        return
    if a.worker:
        if not a.execute or a.model == 'all':
            raise ValueError('Worker exige um modelo e --execute')
        os.environ.update(q.offline_env())
        worker(a)
        return
    rows, plan = preflight(a)
    root = q.local(a.output)
    if a.model == 'all':
        q.new_path(root)
    else:
        q.new_path(root / a.model)
    commands = []
    for model in (MODELS if a.model == 'all' else (a.model,)):
        python = q.local('venv_rocm/bin/python') if model == 'chg2cap' else q.local(plan['models'][model]['environment']) / 'bin/python'
        command = [str(python), '-B', '-u', '-m', 'captioning.cases', '--worker', '--execute',
            '--model', model, '--dataset', *[str(q.local(d)) for d in a.dataset],
            '--output', str(root), '--seconds', str(a.seconds), '--chg-run', str(q.local(a.chg_run)),
            '--prepared', str(q.local(a.prepared)), '--qwen-config', str(q.local(a.qwen_config)),
            '--rsccm-config', str(q.local(a.rsccm_config))]
        commands.append((model, command))
    print(json.dumps({'status':'inputs_checked_no_inference','pairs':len(rows),'models':list(plan['models']),
        'seconds_per_model':a.seconds,'maximum_total_seconds':a.seconds*len(commands),
        'commands':[shlex.join(cmd) for _,cmd in commands]},ensure_ascii=False,indent=2),flush=True)
    if not a.execute:
        return
    for model, command in commands:
        try:
            q.bounded(command, a.seconds)
        except BaseException as exc:
            directory = root / model
            directory.mkdir(parents=True,exist_ok=True)
            if not (directory/'status.json').exists():
                q.write_new(directory/'status.json',{'status':'incomplete','reason':type(exc).__name__,
                    'partial_predictions':'predictions.jsonl','test_evaluated':False})
            raise
    if a.model == 'all':
        report(a)


if __name__ == '__main__':
    main()
