# LayerNorm patch, rollback and cost checks

Run `python -B patch/verify.py` from the repository root with Python 3.10+ and NumPy installed. The script reads files relative to its own directory, writes nothing and requires no GPU or network. It prints Tables 6–9 and the three series of Figure 3, then exits with a nonzero status if a check fails.

These checks start from measured scores, output fingerprints, flags and timings. They verify the reported decisions and aggregations. A fresh forward or backward pass would also require the original inputs, model weights and runtime. This release excludes image files, input tensors, weights, upstream source code and machine identifiers.

## Which implementation changed?

[Liger-Kernel PR 1498](https://github.com/linkedin/Liger-Kernel/pull/1498) changes the precision used to retain the mean and reciprocal standard deviation for backward. The experiment directly called the Triton functions in these two versions of `src/liger_kernel/ops/layer_norm.py`.

| Revision | Commit | Statistics |
|---|---|---|
| Parent | [e064108](https://github.com/linkedin/Liger-Kernel/blob/e064108ef633550bdd76e67dbc6f9db043b9255c/src/liger_kernel/ops/layer_norm.py#L77-L79) | Both rounded to input precision (`low`) |
| Merged fix | [0c9e8ad](https://github.com/linkedin/Liger-Kernel/blob/0c9e8ad05627b9edb2d4d221c0d5c9387f7ea684/src/liger_kernel/ops/layer_norm.py#L77-L79) | Both kept at FP32 (`wide`) |

The original measurements used an RTX 4050 Laptop GPU, PyTorch 2.9.1+cu128, torchvision 0.24.1+cu128, CUDA 12.8 and Triton 3.5.1. TF32 was disabled. LayerNorm used epsilon 1e-6. The experiment covered the Triton path only. The GPU timing study used local native PyTorch operations.

## Tables 6 and 7 — held-out group C

Each model has 20 images. Each image contributes 25 sites for ViT-B/16 or 23 for ConvNeXt-Tiny, each in FP16 and BF16. The 1,920 site/precision combinations each have six observations. Two use the Liger revisions and four use controlled PyTorch states. `R` retains only the reciprocal standard deviation at FP32. `M` retains only the mean at FP32. Restricting the classifier to `wide` and `low` on the mixed controls forces a wrong state, including 1,919 of 1,920 `R` cases labeled `wide`.

| Input under `data/` | Unit | Fields used for reproduction |
|---|---|---|
| `sites.csv.gz` | 1,920 combinations | `site` joins the scores. `image` is a study index, `batch` is its within-model index. Rows include layer, format, shape, squared FP64 reference norms and output digests. |
| `cases.csv.gz` | 11,520 measurements | `id` joins the labels. `d_*` are input-gradient scores, `s_*` joint scores and `p_*` optional joint probe scores. Stored decisions are consistency checks. |
| `labels.csv` | 11,520 assignments | The backend and ground-truth state are revealed for evaluation. A seeded shuffle checks the order within each site. |

Each rule minimizes its scores and abstains on an exact tie. The adaptive rule probes when the input-only and joint rules disagree or lack a shared unique winner. The extended rule (`conflict`) also probes if the gain-only score, computed as the stored joint minus input score, has a different unique winner. Both use the probe winner when triggered. The uniform probe alternates +1 and −1 across rows and columns. The script verifies image-level paired percentile intervals with 10,000 bootstrap draws and seed 122220. An image contributes all of its rows to a draw.

The digest comparisons check that forward outputs match, that casting the fixed statistics to input precision reproduces the old saved values and that passing those old values to the fixed backward recovers the old result. The equality flags for bias gradients, automatic differentiation and repeated calls are recorded observations. They cannot be independently derived from joint digests. The pooled relative error for each gradient is 100 times the square root of the ratio of summed `se_*` to summed `norm_*`. The `tolerance` field records the largest absolute error divided by `1e-5 + rtol * abs(reference)` across gradient components. Values above one trigger alarms. The relative tolerances are 0.001 for FP16 and 0.016 for BF16.

Table 7 assembles local predictions into synthetic panels. For each image and precision, the clean panel uses all fixed sites. A rollback panel replaces one site with its parent-version observation. Localization requires the target to be the only alarm and all other sites to return `wide`. Any abstention fails the panel. The same records contribute to multiple panels, so the 1,920 rollbacks are dependent. Dual-format localization requires the same image and target to pass in both formats.

## Table 8 — whole-network checks

`net.csv` holds 16 runs on two images, one for each model. A blank target means all layers were fixed. Each precision also has three actual single-layer rollbacks at the first, middle and final locations. Logit and input-gradient digests and losses are compared with the matching clean run. `scores.csv` contains two evaluations of each of the 384 local records. The script checks that the two- and four-candidate classifiers use identical score vectors and localize all 12 rollbacks. Two images demonstrate end-to-end operation and give no estimate of deployment recall.

## Table 9 and Figure 3 — local measurements on group B

`timing_cases.csv` identifies eight fixed first/last-layer cases and two deliberately selected trigger cases (4 and 9). `times.csv` contains 1,920 synchronized nanosecond samples. Each block uses all four methods. The run included eight warm-up rounds, followed by separate memory and latency measurements. Each timing cycle covers all 24 method orders once. The script takes the median of 48 samples per case and method, followed by the median across the cases in each subset. Figure 3 shows the individual medians in milliseconds for native, adaptive and always-two-call paths. The latter adds the two joint score vectors. `memory.csv` contains three active-allocation measurements per case and method. The table reports the largest peak increment across the eight endpoint cases, in MiB.

These are warm local timings including forward, backward, requested diagnosis and synchronization. Cold starts, file I/O, network capture and model loading are outside the measured region. The two trigger cases do not estimate the workload frequency of a second call.
