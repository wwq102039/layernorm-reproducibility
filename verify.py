"""Verify the release contents and replay the archived LayerNorm decisions offline."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MODULES = ("early", "holdout", "patch", "cross_gpu", "graphdata", "network", "case", "training")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_manifest():
    listed = set()
    for entry in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf8").splitlines():
        digest, name = entry.split("  ", 1)
        path = ROOT / name
        require(re.fullmatch(r"[0-9a-f]{64}", digest) and name not in listed
                and path.resolve().is_relative_to(ROOT) and path.is_file(), f"invalid entry {name}")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"SHA-256 mismatch: {name}")
        listed.add(name)
    require({"verify.py", "early/test_geometry.py", "guard/ln_guard.py",
             *(s + "/verify.py" for s in MODULES)} <= listed, "incomplete verification manifest")
    print(f"SHA-256 OK for {len(listed)} files.", flush=True)


def rows(name):
    path = ROOT / name
    opener = gzip.open if name.endswith(".gz") else open
    with opener(path, "rt", encoding="ascii", newline="") as stream:
        yield from csv.DictReader(stream)


def cross_check():
    # Connect the image manifest to the reported sample sizes and the two views of B.
    coverage = Counter()
    for r in rows("early/panels.csv"):
        coverage[r["panel"], r["model"], r["image"]] = (25 if r["model"] == "ViT" else 23) * 2
    actual = Counter()
    for panel in ("A", "B"):
        for r in rows("holdout/" + panel.lower() + ".csv.gz"):
            if not int(r["id"]) % 4:
                actual[panel, r["model"], r["image"]] += 1
    for r in rows("patch/data/sites.csv.gz"):
        actual["C", r["model"], r["batch"]] += 1
    require(actual == coverage, "panel coverage across modules")
    comparisons = (("model", "model"), ("image", "batch"), ("id", "id"), ("dtype", "dtype"),
                   ("truth", "truth"), ("saved_dx", "dx"), ("saved_joint", "joint"),
                   ("saved_gate", "adaptive"))
    for r, old, fixed in zip(rows("holdout/b.csv.gz"), rows("cross_gpu/earlier_b.csv.gz"),
                             rows("cross_gpu/rtx4050.csv.gz"), strict=True):
        require(all(r[k] == old[v] for k, v in comparisons), "B decision mismatch")
        require(int(r["input_changed"]) == (old["inputs"] != fixed["inputs"]) and
                int(r["output_changed"]) == (old["observed"] != fixed["observed"]),
                "B recapture flags")
    print("PASS: panel sizes and B decisions agree across modules.", flush=True)


def run(*args):
    subprocess.run([sys.executable, "-B", "-X", "utf8", *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guard", action="store_true", help="Also run CPU diagnostics (requires PyTorch)")
    args = parser.parse_args()
    check_manifest()
    run("early/test_geometry.py", "-q")
    for name in MODULES:
        print(f"\n--- {name} ---", flush=True)
        run(f"{name}/verify.py")
    cross_check()
    if args.guard:
        run("guard/ln_guard_check.py")
        run("-m", "unittest", "discover", "-s", "guard/tests", "-p", "test*.py", "-q")
    print("PASS: all requested checks completed.")


if __name__ == "__main__":
    main()
