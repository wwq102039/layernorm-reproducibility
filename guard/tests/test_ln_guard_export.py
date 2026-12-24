import json
from pathlib import Path
import sys
import tempfile
import unittest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ln_guard_export import TraceWriter, example
from ln_guard_cli import demo, load_trace, TYPES


class TraceTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name) / "traces"

    def test_round_trip(self):
        wr = TraceWriter(self.path, ["n.1"], list(TYPES), 1e-5)
        for dt in TYPES:
            x,v,g,_,q = demo(dt, "low")
            dx,dg,db = q(v)
            dest = wr.add("n.1", x[None], v[None], g, dx[None], dg, db)
            for observed, expected in zip(load_trace(dest, dt), (x, v, g, dx, dg, db)):
                self.assertTrue(torch.equal(observed.view(torch.int16), expected.view(torch.int16)))
            with self.assertRaises(ValueError):
                wr.add("n.1", x,v,g,dx,dg,db)
        self.assertEqual(json.loads(wr.finish().read_text())["layers"], ["n.1"])
        with self.assertRaises(FileExistsError):
            wr.finish()
        with self.assertRaises(FileExistsError):
            TraceWriter(self.path, ["n.1"], list(TYPES), 1e-5)

    def test_reject_incomplete_and_invalid(self):
        wr = TraceWriter(self.path, ["ln"], ["bf16"], 1e-5)
        x,v,g,_,q = demo("bf16","wide")
        dx,dg,db = q(v)
        for xx,gg in [(x.float(),g), (x,g[:-1]), (x*float("nan"),g), (x.flatten(),g)]:
            with self.assertRaises(ValueError):
                wr.add("ln", xx,v,gg,dx,dg,db)
        with self.assertRaises(ValueError):
            wr.finish()
        self.assertFalse(list(self.path.rglob("*.npz")))
        self.assertFalse((self.path / "cases.json").exists())

    def test_real_backward(self):
        plan = json.loads(example(self.path).read_text())
        for dt in plan["dtypes"]:
            trace = load_trace(self.path / dt / "block.norm.npz", dt)
            self.assertEqual(trace[0].shape, (10,32))
            self.assertEqual(trace[3].dtype, TYPES[dt])
            self.assertTrue(all(torch.isfinite(t).all().item() for t in trace))


if __name__ == "__main__":
    unittest.main()
