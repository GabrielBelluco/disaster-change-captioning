# disaster-change-captioning

[Versão em português](README.md)

An adaptation of Chang and Ghamisi's [Chg2Cap](https://github.com/ShizhenChang/Chg2Cap) for English change captioning from before-and-after satellite imagery of natural disasters. The study asks how a trained change captioner and two pretrained vision-language models describe the same disaster scenes, and where the resulting text exceeds what the imagery can support.

The original architecture uses a shared ResNet-101 to encode the two images, attention to combine their features, and a Transformer decoder to generate the caption. This work adds manifest-based data preparation, grouped train/validation/test splits, disaster-domain training with a frozen image backbone, an evaluation against RSCCM and Qwen, and a qualitative review of Brazilian Sentinel-2 cases.

| Before | After |
| --- | --- |
| ![Before, Eldorado](examples/brazilian_cases/pairs/rs2024-r2c3-before.png) | ![After, Eldorado](examples/brazilian_cases/pairs/rs2024-r2c3-after.png) |

*Eldorado, Brazil, pair `rs2024-r2c3`. Contains modified Copernicus Sentinel data 2024.*

**Chg2Cap output, epoch 19:** “Earthquake-induced ground fissures evident , with dense tree cover reduced to sparse remnants , residential structures show partial collapses and wall fractures , while surrounding vegetation shows widespread soil displacement , and altered terrain contours”

This flood case illustrates a failure mode. The model attributes the scene to an earthquake and asserts structural damage that cannot be verified at this resolution. See the [complete Brazilian gallery](examples/brazilian_cases/index.html) and [model card](docs/model_card.md).

## Run a caption

Use Linux and Python 3.12. For CPU inference:

```bash
python3.12 -m venv .venv/inference
source .venv/inference/bin/activate
python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python predict.py \
  --before examples/brazilian_cases/pairs/rs2024-r2c3-before.png \
  --after examples/brazilian_cases/pairs/rs2024-r2c3-after.png \
  --checkpoint checkpoints/ep19/best.pth \
  --device cpu
```

The checkpoint release requires clearance. [Model files and SHA-256 checksums](checkpoints/README.md) describe the original files to place locally once available. The default variant is epoch 19, trained on EBD+xBD. Use `--variant ep14` with the preliminary EBD checkpoint. Inputs must be co-registered RGB images of the same area in time order. Inference loads all network weights from the checkpoint and runs offline.

## Research results

The official RSCC test contains 988 pairs from 247 scenes and 19 events. Scores below are on a 0–1 scale, except repeated trigrams.

| Model | BLEU-4 | ROUGE-L | METEOR | ST5-SCS | BERTScore F1 | Repeated trigrams |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chg2Cap, epoch 19 | 0.065072 | 0.219211 | 0.253726 | 0.678558 | 0.869444 | 1.1098% |
| RSCCM | 0.016546 | 0.151255 | 0.143044 | 0.557064 | 0.856337 | 0.0653% |
| Qwen2.5-VL-3B-Instruct | 0.005473 | 0.138828 | 0.134298 | 0.462069 | 0.843676 | 0.7643% |

The Brazilian study assessed 147 outputs from 49 external pairs without reference captions. The official benchmark uses automatically generated references. Text similarity and exploratory visual assessments have different scopes. Interpret results in light of model pretraining, geographic overlap, image resolution, co-registration, and the seven selected Brazilian case studies.

- [Results and supplementary material](results/README.md) links the original output strings, category metrics, intervals, and final Brazilian assessments.
- [Data acquisition and preparation](data/README.md) covers EBD, xBD, RSCC, and Sentinel-2 crop provenance.
- [Reproduction guide](docs/reproduction.md) covers installation, checkpoint selection, training, and evaluation using the saved outputs.
- [Methodology](docs/methodology.md) documents the split policy, baselines, metrics, and limitations.

## Citation and rights

Cite the undergraduate thesis using [CITATION.cff](CITATION.cff). Cite Shizhen Chang and Pedram Ghamisi for the architecture, *Changes to Captions: An Attentive Network for Remote Sensing Change Captioning*, DOI [10.1109/TIP.2023.3328224](https://doi.org/10.1109/TIP.2023.3328224), and Chen et al. for the [RSCC dataset and benchmark](https://arxiv.org/abs/2509.01907). See [Licenses and credits](docs/licenses.md) for component-specific terms and attribution.
