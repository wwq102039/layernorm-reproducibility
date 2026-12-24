# Two GPU replays of fixed LayerNorm inputs

Run `python cross_gpu/verify.py` from the repository root with Python 3.10 or newer. The script needs only the standard library. It reads the compressed CSVs in place and prints the counts for Table 10, the image-level tests, and the comparison with the original B panel.

## Table 10

Each device has the following results. Both devices used the same inputs, so count the panel once.

| Model | Precision | Cases | Single misses | Triggers | Adaptive misses |
| --- | --- | ---: | ---: | ---: | ---: |
| ViT-B/16 | FP16 | 4,000 | 41 | 105 | 16 |
| ViT-B/16 | BF16 | 4,000 | 20 | 55 | 5 |
| ConvNeXt-Tiny | FP16 | 3,680 | 25 | 43 | 11 |
| ConvNeXt-Tiny | BF16 | 3,680 | 2 | 9 | 0 |
| Total | Both | 15,360 | 88 | 212 | 32 |

A miss includes an abstention. The adaptive rule recovered 59 misses and lost 3 correct decisions, for 56 extra hits. Of the 32 remaining misses, 28 were wrong labels and 4 were abstentions.

## What the files contain

- `rtx4050.csv.gz` and `rtx5060.csv.gz` hold the full 45-column case tables from the two runs. We compressed each table separately. The decompressed CSV byte streams are identical. Both have SHA-256 `4a5db4782cc0d2005b05e2b8eafa84db5d5fff916f5a6f52bd7146636ca65ea8`. Git may therefore store these as a single shared object.
- `runs.json` retains selected self-reported software versions, GPU models, configuration, summary counts and CSV digests from the original run records. The smoke-test digest is checked against the CSV header and the 384 rows for image zero in each model combined. Those rows contribute once to the totals.
- `earlier_b.csv.gz` contains the keys, fingerprints, true states and initial and adaptive decisions from the earlier B panel, joined by model and ID. This file supports a separate acquisition check. The fixed panel differs from the earlier panel on 112 input rows, all from ViT image 9, covering 28 layer/precision combinations. First-pass gradient fingerprints changed on 108 rows. Decisions remained unchanged.

Use `(model, id)` as the key. The field `batch` indexes one image within a model from 0 to 39. Each ViT image contributes 25 layers and each ConvNeXt image contributes 23. Every layer uses both precision formats and all four values of `truth`. The saved mean and inverse standard deviation retain FP32 in `wide`. Rounding to the input format affects just the mean in `R`, just the inverse standard deviation in `M`, and both in `low`.

The fields `inputs`, `forward`, `state`, `observed`, and `dx_fp`, `dg_fp`, `db_fp` are SHA-256 fingerprints of the local inputs, forward output, saved statistics, gradient triplet, and individual gradients. The runner included tensor dtype, shape and contiguous bytes in the hashes. The files contain no raw tensors. The columns `repeat` and `auto` record checks against a repeated backward call and, for the wide state only, automatic differentiation. Each device reports 30,720 repeat checks and 7,680 autograd checks without failures.

## Recomputing the decisions

The first backward pass used the upstream gradient from the model. Columns beginning with `p_` describe a second pass with alternating signs across rows and columns. The `score_dx_*` columns compare input gradients. The `score_joint_*` columns also include scale gradients. Bias residuals are diagnostic. Each score family selects a unique minimum or abstains on a tie.

The adaptive rule triggers when the first joint decision abstains or differs from the input-only decision. It then uses the second joint decision. The hardware replay evaluated both upstream gradients for all cases. The 212 triggers describe how often an on-demand implementation would request the second pass.

The post hoc two-sided exact sign tests compare methods by image. ViT had 16 improvements, 1 decline and 23 ties. ConvNeXt had 13 improvements, 1 decline and 26 ties. Removing ties and correcting for two models gives Bonferroni-adjusted p-values of 0.00055 and 0.00366. The test addresses the direction of changes in accuracy. It cannot establish hardware equivalence.

The script checks recorded outputs and reconstructs decisions offline. The available evidence covers one laptop GPU per architecture, different drivers and Python versions, and a fixed panel using the native LayerNorm backward operator. Replaying the networks, public patch, or timing experiments requires additional inputs and software. Matching files cannot authenticate the reported devices.
