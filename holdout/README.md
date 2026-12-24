# Development and confirmation panels

Run `python -B holdout/verify.py` from the repository root with Python 3.10+ and NumPy. The command reads two gzip-compressed CSV files, checks their SHA-256 digests and writes results to standard output. It requires no accelerator, network connection or model weights. Any mismatch raises an exception.

## What the numbers describe

The two panels use separate images. Panel A informed the choice of the rule. Panel B evaluates that rule against a single joint decision. Within each panel the two models use distinct images. Each model has 40 images, four per class, with all sites and both formats tested under each of four controlled policies. The policy frequencies are experimental choices. The observations are dependent within an image.

| Model | Sites | Records per panel | Panel B single hits | Panel B gated hits | Extra calls | Gated errors | Gated abstentions |
|---|---:|---:|---:|---:|---:|---:|---:|
| ViT-B/16 | 25 | 8,000 | 7,939 | 7,979 | 160 | 21 | 0 |
| ConvNeXt-Tiny | 23 | 7,360 | 7,333 | 7,349 | 52 | 7 | 4 |

The confirmation panel gains 59 hits and loses 3, a net gain of 56. Wrong answers and abstentions both count as misses. The program recomputes the following results from the recorded scores.

- Section 7.1 and Table 5. The program verifies the answers and errors under the strict endpoint rule on A and prints all seven comparisons for B. The single-probe baseline uses the alternating upstream gradient for its only call. This baseline requires zero **additional** calls.
- Section 7.2 and Figure 2. The output gives the bar heights for integer changes from −2 to +7 hits per image. The paired bootstrap draws 40 images with replacement 10,000 times separately per model. The stratified variant draws four images per class. Both reset NumPy's default generator to seed 122218 and report the 2.5th and 97.5th percentiles of the gain in percentage points. All records from a sampled image stay together.
- Sections 7.2–7.4. Of 14 pairs with matching first observations, 13 separate on the second observation. The remaining pair has local image index 33, final ConvNeXt site, FP16, policies M and low. Equal-budget comparisons use exact expectations for uniform sampling and ties at the selection boundary. The budget and scale-conflict analyses are retrospective. The 46 proposed extra probes include all 23 agreement errors on B. Panel C evaluates this added rule separately.
- Section 9.3. The separate conditional replay gives the same decisions and call counts. For ViT image 9, 112 input records and 108 first outputs have different fingerprints on recapture. Excluding that image leaves 39 additional hits in 7,800 records. Cross-device experiments use a separately frozen input panel, so this file should not be treated as a new independent cross-device trial.

## Decision rules

For each candidate, the first score is the normalized squared error of the input gradient. The joint score adds the analogous error of the scale gradient. The probe score uses the joint formula under a checkerboard of alternating positive and negative ones. A unique minimum wins. Exact ties abstain.

The gate keeps a first answer only when the input and joint decisions both give the same unique policy. Otherwise it takes the probe decision. The gated sum uses the same trigger but adds joint and probe scores on triggered rows. The ties-only comparator probes only after a joint tie. The strict endpoint rule requires every rival score to exceed twice the original winning score at both scale weights 0.25 and 4. The scale-only term used in retrospective comparisons is the difference of two stored floating-point scores. Close ties can be sensitive to rounding.

## Released fields

`a.csv.gz` and `b.csv.gz` each contain 15,360 rows. The data come from the development and confirmation archives, checked against the later budget-analysis copy. The export aligned per-model IDs with labels, saved decisions and, for B, the separate conditional replay. It checked the local grouping order and replaced matching observation fingerprints with equality labels. All 12 score columns retain the original decimal strings.

| Field | Interpretation |
|---|---|
| `model`, `id` | Model name and zero-based record index within the model and panel. |
| `image`, `site`, `dtype` | Zero-based model-local image and layer indices, then float16 or bfloat16. The class stratum is image index modulo 10. |
| `truth` | Controlled policy. Wide retains both statistics in FP32, R rounds only the mean, M rounds only the reciprocal standard deviation, and low rounds both to the input format. The file spells the first policy `wide`. |
| `obs_group`, `probe_group` | Equal integers mean identical three-gradient fingerprints within the same model, image, site, dtype and observation. Numbers reset for every quartet and separately for each observation. |
| `dx_*`, `joint_*`, `probe_*` | Input, joint and second joint scores for each policy. Only scores enter predictions. |
| `saved_*` | Archived predictions for cross-checking. The field `saved_gate` appears only on B. |
| `live_decision`, `live_calls` | Decision and observed number of reverse calls during conditional replay of B. |
| `input_changed`, `output_changed` | Binary comparisons of the input and first-output fingerprints at recapture on B. |

This is a score-level audit. It cannot reconstruct hidden tensors, independently verify the recorded fingerprint comparisons, or re-run the original network. No raw images, model parameters, source filenames, or device identifiers are included.
