# Experimental evidence and supplementary material

## Official RSCC test

[Metrics](official_test/metrics.json) preserves the complete aggregate, including the six disaster categories, per-event results and mean repetition. [Intervals](official_test/intervals.json) contains exploratory paired, scene-cluster bootstrap results. There are 988 unique pairs, 247 scenes and 19 events. See the [methodology](../docs/methodology.md) for scope and limitations.

| System | Original prediction export | Saved per-pair metrics |
| --- | --- | --- |
| Chg2Cap epoch 19 | [JSON](official_test/chg2cap/predictions.json) | [Scores](official_test/chg2cap/scores) |
| RSCCM | [JSON](official_test/rsccm/predictions.json) | [Scores](official_test/rsccm/scores) |
| Qwen2.5-VL-3B-Instruct | [JSON](official_test/qwen/predictions.json) | [Scores](official_test/qwen/scores) |

The prediction files preserve the original English text, identifiers and token records byte for byte. In VLM files, `raw_prediction` is the verbatim generation and `prediction` is the version used by the scoring pipeline. The Chg2Cap export uses `prediction` for both. `reference` contains the English RSCC annotation and is attributed to the RSCC authors under CC BY 4.0. The [four example captions](../examples/official_test/index.html) use the same retained texts. The xBD imagery associated with these IDs is obtained from the external source. The original JSONL source identifiers and SHA-256 digests are recorded in [source-hashes.json](source-hashes.json).

## Preliminary EBD experiment

[1,863 reserved-test predictions](preliminary_ebd/predictions.json), [metric summary](preliminary_ebd/README.md), [recorded evaluation scores](preliminary_ebd/scores) and the selected checkpoint's [training result](preliminary_ebd/result.json) remain available. The EBD test supports the epoch-14 experiment. The official comparison above uses a different dataset and epoch.

## Brazilian cases

[Gallery](../examples/brazilian_cases/index.html) · [147 final judgments and raw captions](brazilian_cases/assessment.json) · [acquisition and crop metadata](../examples/brazilian_cases/acquisitions.json) · [controls](brazilian_cases/controles.md).

| Model | Faithful | Partial | Unfaithful | Indeterminate |
| --- | ---: | ---: | ---: | ---: |
| Chg2Cap epoch 19 | 11 | 18 | 18 | 2 |
| RSCCM | 18 | 8 | 21 | 2 |
| Qwen3B | 1 | 8 | 39 | 1 |

The captions in `texto` are original English model outputs. The `observacao`, `comentario` and `classe` fields are the author's consolidated assessment in Portuguese. The gallery uses these same 147 captions and classes. [Expression analysis](brazilian_cases/expressions.csv) and [summary](brazilian_cases/resultados.txt) document occurrences of damage levels, numerical claims and categorical assurances. The word counts and comparison without Rio Bonito are descriptive. None is a substitute for the author-assigned fidelity classes.
