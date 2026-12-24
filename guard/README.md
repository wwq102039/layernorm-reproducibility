# Local LayerNorm diagnostic

This optional PyTorch tool compares observed gradients with predictions for four saved-statistic policies. A match describes the closest candidate. It cannot establish a kernel's internal storage type, numerical correctness or training impact. Exact ties return `abstain`.

## Try it on CPU

Run these commands from the repository root with Python 3.10+, NumPy and a [PyTorch build](https://pytorch.org/get-started/locally/) supporting FP16, BF16 and FP64 on CPU. The examples need no GPU, network connection, images or pretrained weights.

```sh
python -B guard/ln_guard_cli.py --demo low --dtype fp16 --mode adaptive --expect low
python -B guard/ln_guard_check.py
python -B -m unittest discover -s guard/tests -q
```

The first command should return `low` after one call. The installation check includes intentional mismatches, ties, a missing manifest and a temporary real CPU trace. Real CPU decisions can vary with the PyTorch build. Look for `"installation": "ok"` in the report.

## Replay a local backward operation

Use the following example from inside the `guard` directory. Replace the synthetic callback with a local backward function that returns `(dx, dgamma, dbeta)` for the requested upstream gradient. Keep the same inputs, parameters and saved statistics across calls. Do not accumulate probe gradients into a training update.

```python
from ln_guard import diagnose
from ln_guard_cli import demo

x, v, gamma, eps, query = demo("fp16", "low")
report = diagnose(x, v, gamma, eps, query, mode="adaptive")
print(report["decision"], report["calls"])
```

The normalized axis must be last. Use finite dense matrices of shape `[rows, width]` for x, v and dx, and vectors of length width for the scale and its two affine gradients. All tensors must share a device and dtype. Use the original positive epsilon.

| Mode | Behavior |
| --- | --- |
| `single` | Minimize the sum of normalized squared errors for dx and dgamma. Bias is checked separately. |
| `adaptive` | If the input-only and joint winners disagree or tie, use the joint winner of a second call with alternating signs. |
| `conflict` | Also probe when a unique scale-only winner conflicts with the joint decision. |
| `always` | Sum the joint scores from both calls. |
| `pair` | Compare only wide and low. Use this only when independent evidence excludes both mixed states. |

## Inspect captured traces

Use `inspect_gradients(x, v, gamma, eps, (dx, dgamma, dbeta))` for one observation without a callback. The CLI expects exactly six NPZ arrays named `x`, `v`, `gamma`, `dx`, `dgamma` and `dbeta`. Each must contain 1–4,194,304 elements. Store FP16 as little-endian float16 and BF16 as its raw little-endian uint16 words. Captured records cannot support additional probes.

From the repository root, generate example traces in a **new, private directory outside the checkout** and inspect them locally.

```sh
python guard/ln_guard_export.py ../private-ln-example
python guard/ln_guard_cli.py --input ../private-ln-example/fp16/block.norm.npz --dtype fp16 --eps 1e-5
python guard/ln_guard_batch.py --manifest ../private-ln-example/cases.json
```

Batch mode expects `wide` at every declared layer and precision. Exit codes are 0 for success, 1 for a mismatch, 2 for invalid input and 3 for an unresolved tie. You can test intentional failures with `python guard/ln_guard_batch.py --demo rollback` or `--demo tie`.

Real trace exports contain activations, parameters and gradients that may reveal sensitive inputs or model details. Keep these files local. Check reports for layer names and file paths before sharing.
