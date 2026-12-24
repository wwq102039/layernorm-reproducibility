"""Offline CI for fixed LayerNorm traces. Never replays or modifies a model."""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import torch

from ln_guard import TIE, inspect_gradients
from ln_guard_cli import TYPES, demo, load_trace


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON key " + key)
        obj[key] = value
    return obj


def _check_plan(plan):
    if not isinstance(plan, dict) or set(plan) != {"layers", "dtypes", "eps"}:
        raise ValueError("manifest must specify exactly layers, dtypes and eps")
    layers, dtypes, eps = (plan[k] for k in ("layers", "dtypes", "eps"))
    for group in (layers, dtypes):
        if (not isinstance(group, list) or not group or not all(isinstance(s, str) for s in group)
                or len(set(s.casefold() for s in group)) != len(group)):
            raise ValueError("layers and dtypes must be nonempty lists of distinct names")
    if any(dt not in TYPES for dt in dtypes):
        raise ValueError("unsupported dtype")
    for name in layers:
        if (not re.fullmatch(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*", name)
                or re.match(r"^(con|prn|aux|nul|com[0-9]|lpt[0-9])(\.|$)", name, re.I)):
            raise ValueError("unsafe or unsupported layer name " + name)
    if not isinstance(eps, dict):
        eps = dict.fromkeys(layers, eps)
    if set(eps) != set(layers) or any(
            type(e) not in (int, float) or not math.isfinite(e) or e <= 0 for e in eps.values()):
        raise ValueError("eps must be positive and finite for every layer")
    return layers, dtypes, eps


def _demo_trace(kind, name, dtype):
    target = name == "block.1.norm"
    state = "low" if target and kind == "rollback" else "wide"
    x, v, g, _, query = demo(dtype, state)
    if target and kind == "tie":
        v = torch.zeros_like(v)
    return x, v, g, *query(v)


def _diagnose(trace, eps, mode):
    x, v, g, *obs = trace
    result = inspect_gradients(x, v, g, eps, obs)
    label = result["decision"]
    scores = result["first"]["joint_scores"]
    if mode == "pair":
        # Preserve exact ties when restricting the same scores to two templates.
        w, low = scores["wide"], scores["low"]
        label = TIE if w == low else ("wide" if w < low else "low")
    return dict(decision=label, shape=list(x.shape), joint_scores=scores,
                status="unresolved" if label == TIE else ("ok" if label == "wide" else "mismatch"))


def run(plan, loader, mode="single"):
    """Evaluate every declared (layer, dtype) even after a malformed trace."""
    if mode not in ("single", "pair"):
        raise ValueError("unsupported mode")
    layers, dtypes, eps = _check_plan(plan)
    records = []
    counts = dict(ok=0, mismatch=0, unresolved=0, invalid=0)
    for name in layers:
        for dt in dtypes:
            row = dict(layer=name, dtype=dt, eps=eps[name])
            try:
                row.update(_diagnose(loader(name, dt), eps[name], mode))
            except Exception as exc:
                # A corrupt record must block CI without hiding other layer failures.
                row.update(status="invalid", error=f"{type(exc).__name__}: {exc}")
            counts[row["status"]] += 1
            records.append(row)
    status, code = next((s, n) for s, n in (
        ("invalid", 2), ("mismatch", 1), ("unresolved", 3), ("ok", 0)) if counts[s])
    return dict(status=status, exit_code=code, mode=mode, expected="wide", counts=counts,
                records=records, scope="Closed-set match of declared local traces only. No model replay.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path, help="UTF-8 JSON beside dtype directories")
    source.add_argument("--demo", choices=("clean", "rollback", "tie"))
    parser.add_argument("--mode", choices=("single", "pair"), default="single",
                        help="pair requires a justified wide/low-only prior")
    args = parser.parse_args(argv)
    try:
        if args.demo:
            plan = dict(layers=["block.0.norm", "block.1.norm"], dtypes=list(TYPES), eps=1e-5)
            def loader(name, dt):
                return _demo_trace(args.demo, name, dt)
        else:
            manifest = args.manifest.resolve(strict=True)
            plan = json.loads(manifest.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
            def loader(name, dt):
                path = manifest.parent / dt / (name + ".npz")
                if path.resolve(strict=True) != path or not path.is_file():
                    raise ValueError("expected a local regular NPZ without redirection")
                return load_trace(path, dt)
        report = run(plan, loader, args.mode)
        report["source"] = "demo-" + args.demo if args.demo else "manifest"
    except Exception as exc:
        report = dict(status="invalid", exit_code=2, error=f"{type(exc).__name__}: {exc}")
    print(json.dumps(report, allow_nan=False, indent=2))
    return report["exit_code"]


if __name__ == "__main__":
    torch.set_num_threads(1)
    sys.exit(main())
