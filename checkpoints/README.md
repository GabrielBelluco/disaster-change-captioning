# Trained Chg2Cap checkpoints

The principal model is **ep19 (EBD+xBD)**. The selected **ep14 (EBD)** weights document the preliminary experiment and take a different vocabulary.

| Variant | File | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| ep19 | `ep19/best.pth` | 3,609,899,084 | `fd4b8e10c5c9f3a5ae81ed6490452cda309a8fb5e584e29a8a03acd971e1292a` |
| ep14 | `ep14/best.pth` | 3,398,522,950 | `5982e946ef942a76b683f6f03df37a9d4b3f4628a62b4c6ef26a110eb8da849c` |

The intended distribution is a model repository at Hugging Face Hub, subject to rights clearance and author approval. The release link and model ID will be added when authorized. Until then, use the original files from the author. The [model card](../docs/model_card.md) supplies the architecture and preprocessing; [artifacts.json](artifacts.json) gives machine-readable hashes, vocabulary sizes and the selection parameters.

After clearance, install the Hugging Face CLI with `python -m pip install huggingface_hub` and retrieve the selected files:

```bash
# Set MODEL_REPO to the published Hugging Face model ID once announced.
hf download "$MODEL_REPO" ep19/best.pth ep19/vocab.json ep19/SHA256SUMS --local-dir checkpoints
(cd checkpoints/ep19 && sha256sum -c SHA256SUMS)
```

The original checkpoint contains the three module state dictionaries, the complete token-to-ID vocabulary and recorded training metadata. The standalone `vocab.json` is useful for inspection and verification. Pass it with `--vocab checkpoints/ep19/vocab.json` when desired. The public inference command validates the checkpoint's size and digest before loading its tensors with PyTorch's restricted weights loader. The saved states include the ResNet-101 backbone, so single-pair inference needs neither a download nor the training dataset.

For full reproduction, also obtain the corresponding prepared manifest and run artifacts or reconstruct them using the [data guide](../data/README.md). The Git repository tracks the hash specifications and code.
