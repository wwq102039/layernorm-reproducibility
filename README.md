# LayerNorm backward diagnostics

[中文说明](README.zh-CN.md) · [Source checks and version links](SOURCES.zh-CN.md) · [Local PyTorch diagnostic](guard/README.md) · [Cite this version](CITATION.cff)

Can the gradients of a low-precision LayerNorm reveal whether its mean or reciprocal standard deviation was rounded before backward? A three-element example shows how four different saved states can yield **the same nine FP16 gradient words**. Changing one component of the upstream gradient separates all four input gradients.

This repository contains the exact example, a diagnostic tool and a CPU verifier for the study's released measurements. On the 15,360 controlled cases in confirmation panel B, a second call on 212 selected cases reduced misses from 88 to 32. These include 28 wrong decisions and four abstentions. The gain of 56 correct decisions is specific to the panel and its equal weighting of the four policies.

## Verify the results

Use Python 3.10+ with NumPy. From the root of an extracted [v1.0.0 archive](https://github.com/wwq102039/layernorm-reproducibility/archive/refs/tags/v1.0.0.zip) or checkout, run

```sh
python -m pip install -r requirements.txt
python -B verify.py
```

With NumPy installed the verifier runs offline. It checks the files against [SHA256SUMS.txt](SHA256SUMS.txt), runs seven numerical tests and recomputes the reported decisions, counts, intervals and plotted values. Success ends with `PASS: all requested checks completed.` A failed check exits with a nonzero status. The manifest is for byte integrity and excludes itself. For example, changing line endings in a tracked file changes its digest.

### Optional experiments

With [PyTorch](https://pytorch.org/get-started/locally/) installed, run `python -B verify.py --guard` to include the diagnostic's CPU installation check and 15 tests. Use `python -B early/replay_cuda.py` on CUDA to run the three-element experiment from scratch. The script needs no dataset or model. The [image manifest guide](early/README.md) also explains how to match all 200 images to a locally held Imagenette archive.

## Evidence map

The numbering follows the Chinese manuscript, revision 23. Each linked directory describes the data fields and the quantities its verifier reconstructs. The scripts print the numerical series for the figures.

| Manuscript | Evidence | What to inspect |
| --- | --- | --- |
| Table 1 | Policy definitions below, [implementation](guard/ln_guard.py) | Candidate statistics and comparison rule |
| Tables 2–4, Figure 1 | [Numerical checks](early/README.md) | Exact rounding cells, sample counts, CPU row order, stability and two software stacks on the same GPU |
| Table 5, Figure 2 | [Development A and confirmation B](holdout/README.md) | Competing policies, call budgets, hit changes by image and paired bootstrap intervals |
| Tables 6–9, Figure 3 | [Patch and rollback experiments](patch/README.md) | Liger-Kernel #1498, controls on panel C, localization, network checks, timings and peak allocations |
| Table 10 | [Fixed inputs on two GPUs](cross_gpu/README.md) | Paired RTX 4050 and RTX 5060 Laptop results and post hoc sign tests |
| References 1–18 | [Source notes in Chinese](SOURCES.zh-CN.md) | Versioned links, exact sections and commits, selected file digests |

## How a decision is made

The input format is FP16 or BF16. A rounded value can subsequently be promoted back to FP32.

| Policy | Saved mean | Saved reciprocal standard deviation |
| --- | --- | --- |
| `wide` | FP32 | FP32 |
| `R` | Rounded to input format | FP32 |
| `M` | FP32 | Rounded to input format |
| `low` | Rounded to input format | Rounded to input format |

For each candidate the input score is the squared error of its predicted input gradient divided by the squared norm of the observed input gradient. The joint score adds the corresponding scale-gradient term. Each denominator has a floor of 1e−30. The smallest score wins and exact ties abstain. The bias gradient is checked separately.

The adaptive rule accepts a shared unique input and joint winner. Otherwise it repeats the local backward pass with alternating signs across rows and columns, keeping the saved state fixed. Only the new joint decision counts on these cases. The directed example above and this general probe use different upstream gradients.

## How far the results extend

- Predictions describe a match among specified candidates. Even a stable decision can be wrong. Restricting the candidates to two states is justified only when the two mixed states can be excluded independently.
- The archived GPU tables agree byte for byte for the same fixed inputs. Count these 15,360 cases once. The earlier acquisition of B differs on 112 input records. The two runs do not establish general hardware equivalence.
- The 1,920 synthetic rollbacks reuse observations. The 12 actual network rollbacks cover two images. These checks do not estimate deployment recall or effects on training.
- The numerical example is self-contained. Other verifiers start from archived scores, coefficients, digests, flags and timing samples. The original acquisition, raw tensors, photographs, weights, third-party implementations, manuscript and third-party papers are outside this release. Digests check consistency and cannot independently authenticate hardware or measured values.

## License and citation

Original code and tests are under the [MIT License](LICENSE). Original data and documentation are under [CC BY 4.0](LICENSES/CC-BY-4.0.txt). Credit **wwq102039**, link to [this version](https://github.com/wwq102039/layernorm-reproducibility/releases/tag/v1.0.0) and the [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/), and describe changes when reusing data or documentation. External works remain subject to their own terms. See [CITATION.cff](CITATION.cff) for citation metadata.
