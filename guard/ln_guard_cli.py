"""Run LayerNorm attribution from a local NPZ or a small, deterministic CPU demo."""
import argparse
import io
import json
import sys
import zipfile

import numpy as np
import torch

from ln_guard import POLICIES, TIE, diagnose, inspect_gradients

FIELDS = ("x", "v", "gamma", "dx", "dgamma", "dbeta")
MODES = ("single", "adaptive", "always", "conflict", "pair")
TYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
MAX_ELEMENTS = 4 * 1024 * 1024  # per matrix, not bytes


def read_tensor(archive, name, dtype):
    """Bound each member before allocation. Reject objects, nonnumeric headers and casts."""
    member = archive.getinfo(name + ".npy")
    if member.file_size > 2 * MAX_ELEMENTS + 16384:
        raise ValueError(name + " exceeds the local CLI size limit")
    with io.BytesIO(archive.read(member)) as stream:
        version = np.lib.format.read_magic(stream)
        header = {(1, 0): np.lib.format.read_array_header_1_0,
                  (2, 0): np.lib.format.read_array_header_2_0}.get(version)
        if header is None:
            raise ValueError(name + " must be an NPY v1 or v2 numeric array")
        shape, _, storage = header(stream)
        rank = 2 if name in ("x", "v", "dx") else 1
        if len(shape) != rank or not all(0 < n <= MAX_ELEMENTS for n in shape):
            raise ValueError(name + " has invalid rank or dimensions")
        count = shape[0] * shape[-1] if rank == 2 else shape[0]
        if count > MAX_ELEMENTS or member.file_size != stream.tell() + count * 2:
            raise ValueError(name + " has invalid size or more than 4194304 elements")
        kind = np.dtype("<f2" if dtype == "fp16" else "<u2")
        if storage != kind:
            raise ValueError(f"{name} must be {kind} for {dtype}")
        stream.seek(0)
        a = np.load(stream, allow_pickle=False)
        if dtype == "bf16":
            return torch.from_numpy(a.view("<i2")).view(torch.bfloat16)
        return torch.from_numpy(a)


def load_trace(path, dtype):
    if dtype not in TYPES:
        raise ValueError("specify fp16 or bf16 explicitly")
    with zipfile.ZipFile(path) as z:
        if sorted(z.namelist()) != sorted(k + ".npy" for k in FIELDS):
            raise ValueError("expected exactly these arrays: " + ", ".join(FIELDS))
        return tuple(read_tensor(z, key, dtype) for key in FIELDS)


def demo(dtype, state):
    """A fixed FP32 calculation with explicit statistic round trips. No real kernel labels."""
    dt = TYPES[dtype]
    x = torch.tensor([[0, .125, 2, -1, 5, 1, .625], [-8, 0, 0, 1, .875, 3, 2],
                      [.125, .25, .375, .5, .625, .75, .875]], dtype=dt)
    v = torch.tensor([[1, -2, 1, 0, 3, 1, -1], [0, 1, 1, 1, 1, 1, 4],
                      [.125, 1, .25, -.5, -.25, 1.5, 1]], dtype=dt)
    g = torch.ones(x.size(1), dtype=dt)
    eps = 1e-5
    mu = x.float().mean(-1, keepdim=True)
    r = ((x.float() - mu).square().mean(-1, keepdim=True) + eps).rsqrt()
    if state in ("R", "low"):
        mu = mu.to(dt).float()
    if state in ("M", "low"):
        r = r.to(dt).float()
    h = (x.float() - mu) * r

    def query(w):
        u = w.float() * g.float()
        dx = r * (u - u.mean(-1, keepdim=True) - h * (h * u).mean(-1, keepdim=True))
        return tuple(t.to(dt) for t in (dx, (h * w.float()).sum(0), w.float().sum(0)))

    return x, v, g, eps, query


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", choices=POLICIES, help="synthetic example with known state")
    source.add_argument("--input", help="local NPZ containing " + ", ".join(FIELDS))
    parser.add_argument("--dtype", choices=tuple(TYPES), help="fp16 or bf16 (required for NPZ)")
    parser.add_argument("--eps", type=float, help="actual positive LayerNorm epsilon (NPZ only)")
    parser.add_argument("--mode", choices=MODES, help="demo only, defaults to adaptive")
    parser.add_argument("--expect", choices=POLICIES, help="exit 1 on a different label")
    args = parser.parse_args(argv)
    try:
        if args.demo:
            if args.eps is not None:
                raise ValueError("--demo has fixed epsilon")
            if args.mode == "pair" and (args.demo in ("R", "M") or args.expect in ("R", "M")):
                raise ValueError("pair only compares wide and low")
            dtype = args.dtype or "fp16"
            x, v, g, eps, query = demo(dtype, args.demo)
            result = diagnose(x, v, g, eps, query, mode=args.mode or "adaptive")
        else:
            if args.mode or not args.dtype or args.eps is None:
                raise ValueError("--input requires --dtype and --eps and only permits passive diagnosis")
            dtype, eps = args.dtype, args.eps
            x, v, g, *obs = load_trace(args.input, dtype)
            result = inspect_gradients(x, v, g, eps, obs)
        label = result["decision"]
        code = 3 if label == TIE else int(args.expect is not None and label != args.expect)
        result.update(source="demo" if args.demo else "npz", demo_state=args.demo, dtype=dtype,
                      shape=list(x.shape), eps=eps, expected=args.expect, exit_code=code,
                      status={0: "ok", 1: "mismatch", 3: "unresolved"}[code],
                      scope="Closed-set behavior match. It cannot certify a kernel's storage type or correctness.")
        print(json.dumps(result, allow_nan=False, indent=2))
        return code
    except (ValueError, TypeError, OverflowError, OSError, EOFError, RuntimeError,
            zipfile.BadZipFile, NotImplementedError) as exc:
        print(json.dumps(dict(status="invalid", exit_code=2, error=str(exc))), file=sys.stderr)
        return 2


if __name__ == "__main__":
    torch.set_num_threads(1)
    sys.exit(main())
