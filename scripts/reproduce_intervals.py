"""Post-hoc CPU analysis of frozen outputs; never loads model weights.

Run with a restored epoch-19 manifest and the archived predictions and scores.
Output creation refuses replacement. Inputs are hash checked again at the end.
"""
import argparse
import collections
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from captioning.qwen import basic_metrics, verified_scores
from data.RSCC.rscc import tokenize
from eval_func.bleu.bleu_scorer import BleuScorer, cook_refs, cook_test

RESULTS = Path('results/official_test')
METRICS = ['BLEU_4', 'ROUGE_L', 'METEOR_NLTK', 'ST5_SCS', 'BERTScore_F1', 'repeated_trigrams']
RUNS = {
    'Chg2Cap época 19': (RESULTS/'chg2cap/predictions.json', RESULTS/'chg2cap/scores', 'best'),
    'RSCCM': (RESULTS/'rsccm/predictions.json', RESULTS/'rsccm/scores', 'rsccm'),
    'Qwen 3B': (RESULTS/'qwen/predictions.json', RESULTS/'qwen/scores', 'qwen'),
}
INPUTS = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    path = ROOT / path
    INPUTS[str(path.relative_to(ROOT))] = sha(path)
    return json.loads(path.read_text())


def bleu4(sums):
    """Exact corpus formula of the preserved scorer, including its smoothing.

    Columns: test length, reference length, guesses[4], matches[4].
    Recompute corpus BLEU on each bootstrap sample, not mean sentence BLEU.
    """
    v = np.asarray(sums, dtype=np.float64)
    product = np.prod((v[..., 6:10] + 1e-15) / (v[..., 2:6] + 1e-9), axis=-1)
    ratio = (v[..., 0] + 1e-15) / (v[..., 1] + 1e-9)
    return product ** 0.25 * np.exp(np.minimum(0, 1 - 1 / ratio))


def interval(values):
    return [float(x) for x in np.quantile(values, [.025, .975], method='linear')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    target = args.output
    if target.exists():
        raise FileExistsError(target)
    manifest_path = args.manifest.resolve()
    manifest_hash = sha(manifest_path)
    expected = read('checkpoints/artifacts.json')['ep19']['manifest_sha256']
    if manifest_hash != expected:
        raise ValueError('The manifest SHA-256 differs from the official experiment')
    manifest = [json.loads(x) for x in manifest_path.read_text().splitlines()]
    official = {r['id']: r for r in manifest if r.get('official_test')}
    assert len(official) == 988 and all(r['split'] == 'test' for r in official.values())
    ids = sorted(official)
    scene_map = collections.defaultdict(list)
    for i, key in enumerate(ids):
        scene_map[official[key]['scene_id']].append(i)
    scenes = sorted(scene_map)
    assert len(scenes) == 247 and {len(x) for x in scene_map.values()} == {4}
    event_scenes = collections.defaultdict(list)
    for i, scene in enumerate(scenes):
        events = {official[ids[j]]['event'] for j in scene_map[scene]}
        assert len(events) == 1
        event_scenes[next(iter(events))].append(i)
    assert len(event_scenes) == 19 and {len(x) for x in event_scenes.values()} == {13}
    # Paired draws: all models share the exact same multiplicity for each scene.
    # Event stratification preserves the benchmark's observed event composition.
    rng = np.random.default_rng(17)
    B = 5000
    counts = np.zeros((B, len(scenes)), dtype=np.int64)
    for event in sorted(event_scenes):
        group = event_scenes[event]
        counts[:, group] = rng.multinomial(len(group), np.full(len(group), 1 / len(group)), size=B)
    assert np.all(counts.sum(axis=1) == 247)
    original = read(RESULTS / 'metrics.json')
    values, boot, models = {}, {}, {}
    for model, (prediction_path, score_dir, label) in RUNS.items():
        rows = read(prediction_path)
        row_map = {r['id']: r for r in rows}
        assert len(rows) == len(row_map) == 988 and set(row_map) == set(ids)
        for r in rows:
            item = official[r['id']]
            assert r['reference'] == item['caption'] and r['before'] == item['before'] and r['after'] == item['after']
            assert r['split'] == 'test'
        reports = verified_scores(ROOT / score_dir, rows, sha(ROOT / prediction_path), label=label)
        for suffix in ('meteor', 'st5-scs', 'bertscore'):
            read(f'{score_dir}/{label}-{suffix}.json')
        _, pair_basic = basic_metrics(rows)
        maps = {key: {r['id']: r for r in report['per_pair']} for key, report in reports.items()}
        rb = {r['id']: r for r in pair_basic}
        ordered = [row_map[key] for key in ids]
        stats, per_pair = [], []
        for r in ordered:
            ref = ' '.join(tokenize(r['reference'])[1:-1])
            cooked = cook_test(r['prediction'], cook_refs([ref]))
            stats.append([cooked['testlen'], cooked['reflen'][0], *cooked['guess'], *cooked['correct']])
            key = r['id']
            per_pair.append([rb[key]['ROUGE_L'], maps['meteor'][key]['meteor'],
                             maps['st5-scs'][key]['st5_scs'], maps['bertscore'][key]['f1'],
                             r['repetition']['repeated_trigram_fraction']])
        stats, per_pair = np.array(stats, dtype=float), np.array(per_pair, dtype=float)
        assert np.isfinite(stats).all() and np.isfinite(per_pair).all()
        # Verify vectorized corpus formula against the original scorer on the full
        # corpus AND repeated-item/single-item/empty-caption resamples.
        checks = [list(range(988)), [0, 0, 1, 50, 987], [0]]
        empties = [i for i, row in enumerate(ordered) if not row['prediction'].strip()]
        if empties:
            checks += [empties, [0, *empties, 0]]
        for ix in checks:
            scorer = BleuScorer(n=4)
            for i in ix:
                scorer += (ordered[i]['prediction'], [' '.join(tokenize(ordered[i]['reference'])[1:-1])])
            expected = scorer.compute_score(option='closest')[0][3]
            assert np.isclose(bleu4(stats[ix].sum(axis=0)), expected, atol=1e-12, rtol=1e-12)
        scene_stats = np.stack([stats[scene_map[s]].sum(axis=0) for s in scenes])
        scene_means_sum = np.stack([per_pair[scene_map[s]].sum(axis=0) for s in scenes])
        point = np.r_[bleu4(stats.sum(axis=0)), per_pair.mean(axis=0)]
        bootstrap = np.column_stack([bleu4(counts @ scene_stats), counts @ scene_means_sum / 988])
        assert np.isfinite(bootstrap).all()
        for j, metric in enumerate(METRICS):
            assert np.isclose(point[j], original['models'][model]['overall'][metric], atol=1e-12, rtol=0), (model, metric)
        values[model], boot[model] = point, bootstrap
        models[model] = {metric: {'estimate': float(point[j]), 'ci95': interval(bootstrap[:, j])} for j, metric in enumerate(METRICS)}
        models[model]['empty_captions'] = len(empties)
        print(model, 'validated; bootstrap completed', flush=True)
    differences = []
    for a, b in itertools.combinations(RUNS, 2):
        diff = boot[a] - boot[b]
        differences.append({'a': a, 'b': b, 'direction': 'A minus B; positive favors A except repetition',
                            'metrics': {m: {'estimate': float(values[a][j] - values[b][j]), 'ci95': interval(diff[:, j])}
                                        for j, m in enumerate(METRICS)}})
    for path, expected in INPUTS.items():
        assert sha(ROOT / path) == expected, f'Input changed during analysis: {path}'
    assert sha(manifest_path) == manifest_hash, 'Manifest changed during analysis'
    result = {
        'status': 'completed', 'date': '2026-10-16', 'analysis': 'post-hoc exploratory; no tuning or new inference',
        'pairs': 988, 'scenes': 247, 'events': 19, 'replicates': B, 'seed': 17,
        'method': 'Paired percentile cluster bootstrap, stratified by event. Resample 13 scenes with replacement within each of 19 fixed events; retain all 4 crops of each scene. Same draws for all models.',
        'aggregation': 'Corpus BLEU-4 recomputed from n-gram sufficient statistics; ROUGE-L, METEOR, ST5, BERTScore F1 and repetition use pair means.',
        'confidence': .95, 'quantile_method': 'linear', 'numpy_version': np.__version__,
        'draw_counts_sha256': hashlib.sha256(counts.astype('<i8').tobytes()).hexdigest(),
        'scene_order': scenes, 'event_scene_counts': {e: len(v) for e, v in sorted(event_scenes.items())},
        'models': models, 'differences': differences,
        'limits': [
            'Conditional on these 19 observed events, checkpoints, references, and generation settings; not an estimate for unseen disasters.',
            'Scenes are the resampling unit; unknown spatial dependence between scenes can still make intervals overconfident.',
            'Does not include training-seed uncertainty, annotation errors, model pretraining exposure or geographic shift.',
            '18 pointwise intervals, without simultaneous multiple-comparison control; no formal p-values or visual-accuracy claims.',
            'RSCCM empty captions remain in all denominators; zero semantic-credit failure policy retained, not new scoring.',
            'This analysis was chosen after examining test results; report transparently as supplementary, not preregistered.',
        ],
        'validation': {'original_overall_metrics_match': True, 'bleu_resample_fixture_match': True, 'all_ids_and_references_match_manifest': True, 'inputs_unchanged': True},
        'sources_sha256': {**INPUTS, 'prepared/manifest.jsonl': manifest_hash}, 'script_sha256': sha(__file__),
        'method_reference': 'https://aclanthology.org/W04-3250/ (paired bootstrap for text evaluation; scene clustering/event stratification are local adaptations)',
    }
    with target.open('x') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(target)


if __name__ == '__main__':
    main()
