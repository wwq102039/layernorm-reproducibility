"""Write local LayerNorm traces from a backward callback. No implicit tensor casts."""
import json
from pathlib import Path
import numpy as np
import torch

from ln_guard_batch import _check_plan
from ln_guard_cli import TYPES, FIELDS, MAX_ELEMENTS


class TraceWriter:
    """One fresh run. A manifest is published only after all planned traces arrive."""

    def __init__(self, directory, layers, dtypes, eps):
        self.plan = dict(layers=list(layers), dtypes=list(dtypes), eps=eps)
        names, formats, _ = _check_plan(self.plan)
        self.pending = {(name, dt) for name in names for dt in formats}
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        for dt in formats:
            (self.directory / dt).mkdir()

    def add(self, layer, x, v, gamma, dx, dgamma, dbeta):
        """x/v/dx must be last-axis normalized. Other dimensions are folded into rows."""
        dt = next((k for k, value in TYPES.items() if x.dtype == value), None)
        if (layer, dt) not in self.pending:
            raise ValueError("Unexpected or duplicate layer/dtype")
        if x.ndim < 2 or not 0 < x.numel() <= MAX_ELEMENTS:
            raise ValueError("Invalid shape or trace exceeds CLI limit")
        payload = {}
        for name, tensor in zip(FIELDS, (x, v, gamma, dx, dgamma, dbeta)):
            matrix = name in ("x", "v", "dx")
            shape = x.shape if matrix else (x.shape[-1],)
            if (tensor.shape != shape or tensor.dtype != x.dtype or
                    tensor.device != x.device or tensor.layout != torch.strided):
                raise ValueError("Unexpected layout, shape, device or precision for " + name)
            t = tensor.detach().contiguous().cpu()
            if not torch.isfinite(t).all().item():
                raise ValueError("Non-finite " + name)
            if matrix:
                t = t.reshape(-1, x.shape[-1])
            payload[name] = (t.view(torch.int16).numpy().view(np.uint16).astype("<u2", copy=False)
                             if dt == "bf16" else t.numpy().astype("<f2", copy=False))
        dest = self.directory / dt / (layer + ".npz")
        with dest.open("xb") as stream:
            np.savez(stream, **payload)
        self.pending.remove((layer, dt))
        return dest

    def finish(self):
        if self.pending:
            raise ValueError(f"{len(self.pending)} planned traces are missing")
        path = self.directory / "cases.json"
        with path.open("x", encoding="utf-8") as file:
            json.dump(self.plan, file, indent=2, allow_nan=False)
        return path


def example(directory):
    """An actual PyTorch CPU backward. Its saved-statistics behavior depends on the build."""
    writer = TraceWriter(directory, ["block.norm"], list(TYPES), 1e-5)
    rng = torch.Generator().manual_seed(122220)
    for dtype in TYPES.values():
        x = torch.randn((2, 5, 32), generator=rng).to(dtype).requires_grad_()
        g = torch.ones(32, dtype=dtype, requires_grad=True)
        b = torch.zeros_like(g, requires_grad=True)
        y = torch.nn.functional.layer_norm(x, (32,), g, b, 1e-5)
        v = torch.randn(y.shape, generator=rng).to(dtype)
        writer.add("block.norm", x, v, g, *torch.autograd.grad(y, (x, g, b), v))
    return writer.finish()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new output directory for a CPU example")
    args = parser.parse_args()
    print(example(args.directory))
