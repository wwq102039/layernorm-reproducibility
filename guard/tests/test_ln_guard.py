"""Offline CPU regression tests for LayerNorm attribution and replay."""
import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ln_guard import POLICIES, TIE, diagnose, inspect_gradients
from ln_guard_cli import FIELDS, demo, load_trace, main


def as_archive(items):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **items)
    buffer.seek(0)
    return buffer


def arrays(dtype="fp16", zero=False):
    x, v, g, _, query = demo(dtype, "low")
    if zero:
        v = torch.zeros_like(v)
    data = (x, v, g, *query(v))
    return {k: t.numpy() if dtype == "fp16" else t.view(torch.int16).numpy().view("<u2")
            for k, t in zip(FIELDS, data)}


def cli(*argv, data=None):
    out, err = io.StringIO(), io.StringIO()

    def mock_read(path, dtype):
        return load_trace(as_archive(data), dtype)

    with redirect_stdout(out), redirect_stderr(err), patch("ln_guard_cli.load_trace", mock_read):
        code = main(list(argv))
    result = json.loads(err.getvalue() if code == 2 else out.getvalue())
    assert result["exit_code"] == code
    return code, result


class TestLocalGuard(unittest.TestCase):
    def test_four_states_and_calls(self):
        for dtype in ("fp16", "bf16"):
            for state in POLICIES:
                x, v, g, eps, q = demo(dtype, state)
                result = inspect_gradients(x, v, g, eps, q(v))
                self.assertEqual((result["decision"], result["calls"]), (state, 0))
                for mode in ("single", "adaptive", "conflict", "always", "pair"):
                    if mode == "pair" and state in ("R", "M"):
                        continue
                    with self.subTest(dtype=dtype, state=state, mode=mode):
                        calls = []
                        def query(w):
                            calls.append(w)
                            return q(w)
                        r = diagnose(x, v, g, eps, query, mode)
                        self.assertEqual(r["decision"], state)
                        self.assertEqual(r["calls"], len(calls))
                        self.assertEqual(len(calls), 2 if mode == "always" else 1)
                        if mode == "pair":
                            self.assertEqual(r["checked_candidates"], ["wide", "low"])

    def test_tie_and_probe_signs(self):
        x, v, g, eps, q = demo("fp16", "wide")
        v.zero_()
        self.assertEqual(inspect_gradients(x, v, g, eps, q(v))["decision"], TIE)
        calls = []
        def query(w):
            calls.append(w)
            return q(w)
        r = diagnose(x, v, g, eps, query)
        self.assertEqual((r["first"]["joint"], r["decision"], len(calls)), (TIE, "wide", 2))
        self.assertIs(calls[0], v)
        expected = [[(-1)**(i+j) for j in range(x.size(1))] for i in range(x.size(0))]
        self.assertEqual(calls[1].tolist(), expected)

    def test_extra_gain_conflict(self):
        x, v, g, eps, q = demo("bf16", "wide")
        low = demo("bf16", "low")[-1]
        # Deliberately inconsistent channels test routing, not calibration.
        def hybrid(w):
            return q(w)[0], *low(w)[1:]
        a = diagnose(x, v, g, eps, hybrid, "adaptive")
        b = diagnose(x, v, g, eps, hybrid, "conflict")
        self.assertEqual([a["first"][k] for k in ("dx", "joint", "gain")], ["wide", "wide", "low"])
        self.assertEqual((a["calls"], b["calls"], b["decision"]), (1, 2, b["probe"]["joint"]))

    def test_dx_disagreement(self):
        x, v, g, eps, q = demo("fp16", "wide")
        rounded = demo("fp16", "R")[-1]
        def hybrid(w):
            return q(w)[0], *rounded(w)[1:]
        r = diagnose(x, v, g, eps, hybrid)
        self.assertNotEqual(r["first"]["dx"], r["first"]["joint"])
        self.assertEqual(r["calls"], 2)

    def test_bad_input(self):
        x, v, g, eps, q = demo("fp16", "low")
        for args in [(x, v[:1], g, eps), (x, v, g[:-1], eps), (x, v, g.float(), eps),
                     (x, v, g, float("nan")), (x, v, g, 0), (x, v * float("inf"), g, eps)]:
            with self.assertRaises(ValueError):
                diagnose(*args, q)
        dx, dg, db = q(v)
        for obs in [(dx, dg), (dx.float(), dg, db), (dx[:1], dg, db),
                    (dx, dg * float("nan"), db), (dx, dg, db + float("inf"))]:
            with self.assertRaises(ValueError):
                inspect_gradients(x, v, g, eps, obs)

    def test_cli_demo_and_mismatch(self):
        self.assertEqual(cli("--demo", "R", "--expect", "R")[0], 0)
        self.assertEqual(cli("--demo", "R", "--expect", "wide")[0], 1)
        self.assertEqual(cli("--demo", "R", "--mode", "pair")[0], 2)
        self.assertEqual(cli("--input", "unused.npz")[0], 2)

    def test_archive_and_abstention(self):
        for dtype in ("fp16", "bf16"):
            opts = ("--input", "unused.npz", "--dtype", dtype, "--eps", "1e-5", "--expect", "low")
            code, r = cli(*opts, data=arrays(dtype))
            self.assertEqual((code, r["calls"], r["mode"]), (0, 0, "passive"))
            self.assertEqual(cli(*opts, data=arrays(dtype, True))[0], 3)
            self.assertEqual(cli(*opts, "--mode", "adaptive", data=arrays(dtype))[0], 2)

    def test_bad_archive(self):
        data = arrays()
        opts = ("--input", "unused.npz", "--dtype", "fp16", "--eps", "1e-5")
        for bad in [dict(data, extra=data["x"]), {"x": data["x"]}, arrays("bf16"),
                    dict(data, x=np.array([[object()]], dtype=object)),
                    dict(data, v=data["v"][0]), dict(data, dx=data["dx"][:1]),
                    dict(data, gamma=data["gamma"].astype("float32"))]:
            self.assertEqual(cli(*opts, data=bad)[0], 2)


if __name__ == "__main__":
    unittest.main()
