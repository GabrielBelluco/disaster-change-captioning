# Research data and split reconstruction

This repository carries the experiment's split identifiers, scene/group assignments, image checksums, evaluated text and attributed Sentinel-2 examples. Obtain the source datasets from their publishers.

| Source | Obtain | Use in this research |
| --- | --- | --- |
| RSCC | [Dataset card](https://huggingface.co/datasets/BiliSakura/RSCC), [authors' code](https://github.com/Bili-Sakura/RSCC), revision `791a00849c3e684f54df38291cf35a7d828d7004` | `RSCC_qvq.jsonl` provides the English references. The paper and card describe CC BY 4.0. Follow the card's separate terms for the xBD subset. |
| EBD | [EBD v2, Zeyu Wang, Feng Zhang and Chuyi Wu](https://doi.org/10.6084/m9.figshare.25285009.v2) and the RSCC EBD parts | Disaster image pairs in the preliminary and main runs. Figshare's item is CC BY 4.0 and identifies Maxar as the raw imagery provider. Review image-level terms before any reuse or redistribution. |
| xBD | [xView2 dataset](https://xview2.org/dataset), [CMU/SEI project](https://www.sei.cmu.edu/projects/xview-2-challenge/), and the RSCC authors' published test subset linked from their dataset card | Main-run image pairs and the 988 official test pairs. Download the official imagery through the provider. Preserve its license and any acquisition terms. |
| Sentinel-2 | [Copernicus Data Space](https://dataspace.copernicus.eu/) and [Element 84 Earth Search](https://github.com/Element84/earth-search/blob/main/docs/collections/sentinel-2-l2a.md) | Seven Brazilian case studies. The example crops are attributed modified Sentinel data. |

## Acquisition and preparation

1. Retrieve the pinned `RSCC_qvq.jsonl` into `data/RSCC/raw/`. Its SHA-256 is `96be5cd62f51910caabee011e00ce973fd817dbd256adb338cca154a7924421e`. The release uses the observed 62,351 pair IDs in those annotations, including 18,215 EBD pairs.
2. Obtain the published EBD gzip parts and the xView2 GeoTIFF archive and RSCC `xbd_subset.tgz`. Allow tens of GiB for downloads, EBD extraction and converted xBD. The xBD converter accepts an ordered set of archive parts and can stream them; avoid joining a second full copy. Inspect `python -m captioning extract --help` before running.

```bash
python -m captioning extract --source EBD \
  --parts-dir /path/to/authorized-ebd-parts --annotations data/RSCC/raw/RSCC_qvq.jsonl \
  --output data/RSCC/full/ebd-images

python -m captioning extract --source xbd \
  --parts-dir /path/to/authorized-xbd-parts --subset-archive /path/to/xbd_subset.tgz \
  --annotations data/RSCC/raw/RSCC_qvq.jsonl --output data/RSCC/full/xbd-images --max-seconds 21600
```

Point the local image-root JSON to the directories containing `EBD/` and `xbd/` respectively. Relative values in this map are interpreted from the map's own directory. `configs/rscc_image_roots.json` starts with a shared default root; copy it to a local config and adjust it if the images live on separate filesystems. Check dataset inputs against the originals. Re-encoding the same RGB pixels can change PNG byte hashes; the frozen evaluation checks the original file hashes.

## Restore exact historical text and splits

```bash
python scripts/restore_prepared.py --variant ep19 \
  --annotations data/RSCC/raw/RSCC_qvq.jsonl --output data/RSCC/prepared/rscc-full-v1
python scripts/restore_prepared.py --variant ep14 \
  --annotations data/RSCC/raw/RSCC_qvq.jsonl --output data/RSCC/prepared/ebd-full-v1
```

The metadata lines in `splits/ep*.jsonl` carry, in order, ID, before-file SHA-256, before-pixel SHA-256, after-file SHA-256, after-pixel SHA-256, connected-group ID, split and official-test flag. The script joins these records with the publisher's pinned annotations, preserves order and validates the resulting manifest and vocabulary byte for byte. It also restores the original audit. Image extraction is independent. `official-test-ids.txt` and its provenance file identify the subset and expected decoded pixels.

| Experiment | Train | Validation | Local test reserve | Official test within reserve |
| --- | ---: | ---: | ---: | ---: |
| EBD, ep14 | 14,528 | 1,824 | 1,863 | 0 |
| EBD+xBD, ep19 | 52,276 | 5,956 | 4,119 | 988 |

The main run preserved EBD assignments and grouped xBD scene and identical-image links. The official test draws 52 pairs per event, four crops per scene and 13 scenes in each of 19 events. An additional 1,268 pairs connected to official groups remained in the test reserve outside the scored 988. The [evaluation guide](../docs/reproduction.md) explains which archived code matches the frozen protocol.

## Brazilian crop provenance

[Acquisitions](../examples/brazilian_cases/acquisitions.json) maps each published crop to its two Sentinel product IDs, UTC acquisition dates, band assets, coordinate reference system, projected bounds and source windows where recorded. Use those exact items through Earth Search or Copernicus. For each phase, read the recorded 10 m B04, B03 and B02 windows on the source raster grid. Apply the pair's recorded reflectance scaling, nodata handling and common linear range, including the appropriate Collection 1 offset or the recorded harmonized convention. Avoid independent per-date contrast stretching. `registration` records local alignment checks and any warp status. Compare reconstructed output with the included PNG hashes and preserve the product IDs if encoders produce different file bytes.

The 98 PNGs and final author assessments are available in the [gallery](../examples/brazilian_cases/index.html). They contain modified Copernicus Sentinel data 2019, 2023, 2024 and 2025. [Copernicus Sentinel legal notice](https://ewds.climate.copernicus.eu/licences/ec-sentinel).
