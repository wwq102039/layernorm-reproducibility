"""Quick CPU installation check. Run in the extracted folder with Python + PyTorch + NumPy."""
import io
import json
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import torch
import numpy as np
import ln_guard_batch as batch
from ln_guard_export import example


def main():
    torch.set_num_threads(1)
    reports = {}

    def check(key, args, expected):
        out = io.StringIO()
        with redirect_stdout(out):
            code = batch.main(args)
        report = json.loads(out.getvalue())
        if code != report["exit_code"] or code not in expected:
            raise RuntimeError(f"Unexpected {key} result {report}")
        reports[key] = dict(status=report["status"], code=code,
                            layers=[(x["layer"],x["dtype"],x["decision"]) for x in report.get("records",[])
                                    if x["status"] not in ("invalid", "ok")])

    for kind, code in (("clean",0),("rollback",1),("tie",3)):
        check(kind, ["--demo",kind], {code})
    with tempfile.TemporaryDirectory(prefix="ln_guard_") as d:
        check("missing", ["--manifest",str(Path(d)/"absent.json")], {2})
        plan = example(Path(d) / "torch")
        check("cpu_trace", ["--manifest",str(plan)], {0,1,3})
    print(json.dumps(dict(installation="ok",torch=str(torch.__version__),numpy=np.__version__,
                     checks=reports, note="Real CPU decisions depend on the build. Synthetic failure codes are expected."),
                     ensure_ascii=False, indent=2))

if __name__=="__main__":
    main()
