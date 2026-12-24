"""Small CPU tests covering both precision paths and blocked CI outcomes."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ln_guard_batch import main
from ln_guard_cli import FIELDS, demo


def cli(*args):
    out = io.StringIO()
    with redirect_stdout(out):
        code = main(list(args))
    result = json.loads(out.getvalue())
    assert code == result["exit_code"]
    return result


class BatchTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.plan = dict(layers=["a", "b"], dtypes=["fp16", "bf16"], eps={"a": 1e-5, "b": 1e-5})
        self.manifest = Path(directory.name) / "cases.json"
        self.manifest.write_text(json.dumps(self.plan), encoding="utf-8")
        self.args = ["--manifest", str(self.manifest)]

    def save(self, layer, dt, label="wide", tie=False):
        x, v, g, _, query = demo(dt, label)
        if tie:
            v = torch.zeros_like(v)
        tensors = (x, v, g, *query(v))
        target = self.manifest.parent / dt / (layer + ".npz")
        target.parent.mkdir(exist_ok=True)
        np.savez_compressed(target, **{
            k: t.numpy() if dt == "fp16" else t.view(torch.int16).numpy().view("<u2")
            for k, t in zip(FIELDS, tensors)})
        return target

    def test_demo_codes(self):
        for mode in ("single", "pair"):
            for kind, code in (("clean", 0), ("rollback", 1), ("tie", 3)):
                r = cli("--demo", kind, "--mode", mode)
                self.assertEqual(r["exit_code"], code)
                self.assertEqual(len(r["records"]), 4)

    def test_trace_file_and_mode(self):
        for dt in self.plan["dtypes"]:
            for layer in self.plan["layers"]:
                self.save(layer, dt)
        self.assertEqual(cli(*self.args)["counts"]["ok"], 4)
        self.save("a", "bf16", "R")
        self.assertEqual(cli(*self.args)["records"][1]["decision"], "R")
        item = self.save("a", "bf16", "low")
        before = item.read_bytes()
        changed = cli(*self.args, "--mode", "pair")
        self.assertEqual((changed["exit_code"], changed["counts"]["mismatch"]), (1, 1))
        self.assertEqual(item.read_bytes(), before)

    def test_error_priority_and_missing_data(self):
        self.save("a", "fp16", tie=True)
        self.save("b", "fp16", label="low")
        self.save("b", "bf16")
        r = cli(*self.args)
        self.assertEqual(r["exit_code"], 2)
        self.assertEqual(r["counts"], dict(ok=1, mismatch=1, invalid=1, unresolved=1))
        archive = self.save("a", "bf16")
        self.assertEqual(cli(*self.args)["exit_code"], 1)
        self.save("b", "fp16")
        self.assertEqual(cli(*self.args)["exit_code"], 3)
        archive.write_bytes(b"not a trace")
        self.assertEqual(cli(*self.args)["exit_code"], 2)

    def test_invalid_plan(self):
        for changes in (dict(layers=[]), dict(dtypes=[]), dict(layers=["../b"]),
                        dict(layers=["a", "A"]), dict(eps=0), dict(eps={"a": 1e-5}),
                        dict(eps=float("nan")), dict(extra=True), dict(dtypes=["fp16", "fp16"])):
            self.manifest.write_text(json.dumps(dict(self.plan, **changes)), encoding="utf-8")
            self.assertEqual(cli(*self.args)["exit_code"], 2)
        self.manifest.write_text('{"eps":1, "eps":2, "dtypes":["fp16"], "layers":["a"]}')
        self.assertIn("duplicate", cli(*self.args)["error"])


if __name__ == "__main__":
    unittest.main()
