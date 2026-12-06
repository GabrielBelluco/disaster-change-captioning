# Reproducing the research

## Set up the environment

The research ran on Linux, AMD Radeon RX 6800, Python 3.12, PyTorch 2.4.0 with ROCm 6.1, and torchvision 0.19.0. The original main training record reports about 5.35 GiB of peak PyTorch GPU allocation. VLM generation and semantic scoring have separate footprints; RSCCM used CPU offload with budgets recorded in its config. NVIDIA CUDA support has not been tested here. The one-pair CPU smoke test used the installed ROCm build in CPU mode with four threads and reached approximately 3.61 GiB peak process RSS. This is an observation for that pair, not a platform-wide minimum. The CPU wheel instructions in the README use the matching PyTorch versions.

```bash
python3.12 -m venv venv_rocm
venv_rocm/bin/python -m pip install torch==2.4.0 torchvision==0.19.0 \
  --index-url https://download.pytorch.org/whl/rocm6.1
venv_rocm/bin/python -m pip install -c configs/rocm_constraints.txt -r configs/training_requirements.txt
venv_rocm/bin/python -m pip check
venv_rocm/bin/python -c 'import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available())'
```

For training and the historical GPU evaluator, prefetch the exact backbone to the Torch cache.

```bash
venv_rocm/bin/python -c 'from torchvision.models import ResNet101_Weights; ResNet101_Weights.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True)'
```

### Why there are several requirement files

Each stage ran in its own Python environment because their pinned libraries conflict. Keep them separate.

| File | Environment | Used for |
| --- | --- | --- |
| `requirements.txt` | inference | `predict.py` on CPU or GPU |
| `configs/training_requirements.txt` + `configs/rocm_constraints.txt` | `venv_rocm` | Chg2Cap training and evaluation |
| `configs/qwen_requirements.txt` + `configs/qwen_constraints.txt` | VLM | RSCCM and Qwen generation |
| `configs/semantic_requirements.txt` | semantic metrics | ST5-SCS and BERTScore |
| `configs/meteor_requirements.txt` | METEOR | NLTK METEOR |

## Prepare inputs

Follow the [data guide](../data/README.md) to obtain the image sources, restore both exact manifests and configure paths. The training config is `configs/captioning_rscc_full.json`. The recorded run configurations are under [configs/recorded](../configs/recorded), with workspace paths replaced by relative equivalents. The [checkpoint catalog](../checkpoints/artifacts.json) binds each checkpoint to its matching manifest and vocabulary.

## Start a new training run

The commands below start a separate experiment, with new directories for training, validation and test. They never update the preserved results. First use a validation-only preflight and inspect its plan.

```bash
venv_rocm/bin/python -m captioning chg2cap --config configs/captioning_rscc_full.json \
  train --output output/new-training --hours 8 --check-only
venv_rocm/bin/python -m captioning chg2cap --config configs/captioning_rscc_full.json \
  train --output output/new-training --hours 8
venv_rocm/bin/python -m captioning chg2cap --config configs/captioning_rscc_full.json \
  validation --run output/new-training --output output/new-validation --hours 6 --basic-only
```

Training selects the checkpoint by validation loss. Resume into a fresh output directory with `--resume output/new-training/last.pth`. The main training set used newly initialized attentive and decoder layers. The preliminary EBD experiment continued from its own initial EBD checkpoint. The exact preliminary training source is in tag `ebd-epoch14-source`, with its parameters in `configs/recorded/ep14-training.json` and `scripts/train_rscc.py --help` at that tag. If the tag is absent from a clone, fetch it explicitly with `git fetch origin tag ebd-epoch14-source`.

To score a new run on the official reserve, freeze generation after validation:

```bash
venv_rocm/bin/python -m captioning freeze --run output/new-training \
  --prepared data/RSCC/prepared/rscc-full-v1 --validation output/new-validation \
  --output output/new-frozen-protocol.json --generation-limit 551 --test-set official
venv_rocm/bin/python -m captioning chg2cap --config configs/captioning_rscc_full.json \
  test --run output/new-training --output output/new-official-test --hours 6 \
  --protocol output/new-frozen-protocol.json --allow-test --basic-only
```

## Replay the historical Chg2Cap generation

The frozen Chg2Cap protocol verifies source bytes, including the original accelerator allocations. Use the tag `official-test-source` for a historical replay, and `main` for convenient two-image inference and new runs. Put the original `best.pth`, `history.json` and `result.json` together in a run directory. Supply the matching restored ep19 data and the original compatible image file bytes. The bundled Chg2Cap frozen protocol is unchanged.

```bash
git worktree add --detach ../chg2cap-official official-test-source
cd ../chg2cap-official
/path/to/venv_rocm/bin/python -B -m captioning.evaluate \
  --best /path/to/ep19-run --prepared /path/to/rscc-full-v1 --image-root /path/to/image-roots.json \
  --output output/historical-replay --scope all --split test --test-set official \
  --models best --allow-test --protocol /path/to/chg2cap-frozen-protocol.json \
  --generation-limit 551 --max-eval-seconds 21600 --check-only
```

The final flag validates inputs without generation. Remove it only for a deliberate replay with sufficient time and storage. For historical resume history beyond epoch 19, retain the original training logs and code from the private archive.

## Replay or rescore the comparators

The research used the pretrained revisions in `configs/qwen_official.json` and `configs/rsccm_official.json`. Acquire those weights under their own terms. Inspect `python -m captioning qwen --config configs/qwen_official.json setup --dry-run`, then use `setup --execute` and `download --execute` when ready. The same steps with the RSCCM config require sufficient CPU and GPU memory for offload. `smoke` provides the operational check for the fixed pretrained policy. Use a new `freeze --mode published_fixed --validation <smoke-directory> --output <new-protocol> --policy-note '<record fixed model and no test-driven tuning>'` before a new `test --allow-test`. The original comparison source is tagged `official-vlm-source`. The public VLM protocol records preserve settings and historical digests with path values adapted; the private archive retains the original signed inputs and restart logs. The two RSCCM empty outputs in the recorded run were preserved.

## Reuse saved predictions and scores

The [results index](../results/README.md) links the exact prediction JSONs and the corresponding score exports. Each semantic score file identifies its input SHA-256 and contains one record per pair. The full analysis requires neither images nor model weights once the saved scores are available:

```bash
mkdir -p output
python scripts/reproduce_intervals.py \
  --manifest data/RSCC/prepared/rscc-full-v1/manifest.jsonl \
  --output output/recomputed-intervals.json
```

For text metric recalculation, use Python 3.12 and separate environments:

```bash
python3.12 -m venv .venv/rscc-metrics
.venv/rscc-metrics/bin/python -m pip install -r configs/meteor_requirements.txt
.venv/rscc-metrics/bin/python -m nltk.downloader -d .venv/rscc-metrics/nltk_data wordnet punkt_tab omw-1.4
mkdir -p output
.venv/rscc-metrics/bin/python -m captioning.meteor \
  --predictions results/official_test/chg2cap/predictions.json \
  --resources .venv/rscc-metrics/nltk_data --split test --allow-test --output output/chg2cap-meteor.json

python3.12 -m venv .venv/rscc-semantic-gpu
.venv/rscc-semantic-gpu/bin/python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/rocm6.1
.venv/rscc-semantic-gpu/bin/python -m pip install -c configs/rocm_constraints.txt -r configs/semantic_requirements.txt
.venv/rscc-semantic-gpu/bin/python -m captioning download-metrics --model st5 --execute
.venv/rscc-semantic-gpu/bin/python -m captioning download-metrics --model bert --execute
.venv/rscc-semantic-gpu/bin/python -m captioning.semantic \
  --predictions results/official_test/chg2cap/predictions.json \
  --model-path .venv/rscc-semantic/models/sentence-t5-xxl --metric st5-scs \
  --dtype float16 --device cuda --batch-size 1 --split test --allow-test --output output/chg2cap-st5.json
.venv/rscc-semantic-gpu/bin/python -m captioning.semantic \
  --predictions results/official_test/chg2cap/predictions.json \
  --model-path .venv/rscc-semantic/models/roberta-large --metric bertscore --bert-layers 17 \
  --dtype float32 --device cuda --batch-size 4 --split test --allow-test --output output/chg2cap-bert.json
```

For the original per-model resource, batch and revision settings, use the parameter metadata beside each score export. The EBD test and the official test are separate and use different denominators. Metadata and the archive verification can be checked without model execution. The test suite can be run with `python -B -m unittest discover -s tests` in an environment with the training dependencies.

## Python inference

```python
from predict import predict

caption = predict(
    "examples/brazilian_cases/pairs/rs2024-r2c3-before.png",
    "examples/brazilian_cases/pairs/rs2024-r2c3-after.png",
    "checkpoints/ep19/best.pth",
    device="cpu",
)
print(caption)
```
