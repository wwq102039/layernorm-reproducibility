"""Read-only v27 cross-check.  Python 3.10+, NumPy, no torch or project imports.

python v27_independent.py ../实验/v27_DeiT收敛_01 [--partial]
Optional: --archive public_data/cifar-10-binary.tar.gz re-derives every split.
"""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import tarfile

import numpy as np

SEEDS = list(range(2701, 2709))
SIZES = dict(train=1280, val=640, test=10000)
# t(.975, 7). Formal inference is restricted to the full eight seeds.
T7 = 2.3646242515927844


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_digests(path):
    sums = path / "SHA256SUMS.txt"
    if not sums.exists():
        return "absent"
    seen = set()
    for line in sums.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        check(name == Path(name).name and name not in seen, "bad digest name")
        check(hashlib.sha256((path / name).read_bytes()).hexdigest() == expected, name)
        seen.add(name)
    check({"split.npz", "manifest.json", "complete.json"} |
          {f"{i}.{ext}" for i in SEEDS for ext in ("npz", "json")} <= seen, "missing digest")
    return f"verified {len(seen)} files"


def verify_archive(archive, split):
    check(hashlib.sha256(archive.read_bytes()).hexdigest() ==
          "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd", "archive")
    with tarfile.open(archive, "r:gz") as src:
        def read(name):
            raw = src.extractfile(f"cifar-10-batches-bin/{name}.bin").read()
            rows = np.frombuffer(raw, np.uint8).reshape(10000, 3073)
            return rows[:, 0], np.array([hashlib.sha256(x).hexdigest() for x in rows[:, 1:]])

        def stratified(y, h, count, excluded):
            # Independent implementation: select per class then restore file order.
            accepted = []
            for k in range(10):
                take = 0
                for i in np.flatnonzero(y == k):
                    if h[i] not in excluded:
                        accepted.append(i)
                        excluded.add(h[i])
                        take += 1
                        if take == count:
                            break
                check(take == count, "quota")
            return sorted(accepted)

        yte, hte = read("test_batch")
        ytr, htr = read("data_batch_1")
        yva, hva = read("data_batch_5")
        tr = stratified(ytr, htr, 128, set(hte[:128]))
        va = stratified(yva, hva, 64, set(hte) | set(htr[tr]))
        check(np.array_equal(split["head_id"], stratified(ytr, htr, 32, set())), "head split")
        for label, ids, y, h in (("train", tr, ytr, htr), ("val", va, yva, hva),
                                 ("test", np.arange(10000), yte, hte)):
            check(np.array_equal(split[label + "_id"], ids) and
                  np.array_equal(split[label + "_y"], y[ids]) and
                  np.array_equal(split[label + "_hash"].astype(str), h[ids]), label + " archive")


def get_labels(path, archive):
    labels, used = {}, set()
    with np.load(path / "split.npz", allow_pickle=False) as split:
        for label, n in SIZES.items():
            y = labels[label] = split[label + "_y"]
            h = split[label + "_hash"].astype(str)
            check(y.shape == h.shape == (n,) and y.dtype == np.int64, label + " dimensions")
            check(np.array_equal(np.unique(y), np.arange(10)) and
                  np.all(np.bincount(y) == n // 10), label + " balance")
            check(all(re.fullmatch("[0-9a-f]{64}", x) for x in h), label + " SHA-256")
            check(len(set(h)) == n and used.isdisjoint(h), label + " pixel duplication")
            used.update(h)
        if "head_id" in split:
            indices = np.flatnonzero(np.isin(split["train_id"], split["head_id"]))
            check(len(indices) == len(split["head_id"]) == 320 and
                  np.all(np.bincount(labels["train"][indices], minlength=10) == 32), "head")
        if archive:
            verify_archive(archive, split)
    return labels


def prediction(z, y):
    u = z.astype(np.float64)
    u -= u.max(axis=-1, keepdims=True)
    ce = (np.log(np.exp(u).sum(axis=-1)) - u[..., np.arange(len(y)), y]).mean(axis=-1)
    p = z.argmax(axis=-1)
    return p, (p == y).sum(axis=-1), ce


def identical(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def verify_record(r, arms, arrays, data, init):
    check(r["arms"] == arms and (init is None or r["init"] == init), "record/init")
    check(len(r["epochs"]) == 10 and len({r["first"][a]["logits"] for a in arms}) == 1,
          "record/first")
    if "R" in arms:
        check(r["first"]["R"] == r["first"]["F"] and
              all(d["R"] == d["F"] for d in r["epochs"]), "R control record")

    def metric(raw, correct, ce):
        check(correct == raw["correct"] and abs(ce - raw["ce"]) < 1e-10, "CE/accuracy")

    for a in arms:
        d = data[a]
        g = r["first"][a]
        check(g["loss"] == arrays[a + "_loss"][0, 0] and math.isfinite(g["grad_rel"]),
              "first loss/gradient")
        check((g["grad"] == r["first"]["F"]["grad"]) == (g["grad_rel"] == 0), "gradient hash")
        metric(r["initial_val"], d["vc"][0], d["vce"][0])
        metric(r["test"][a], d["correct"], d["ce"])
        for i, row in enumerate(r["epochs"]):
            q = row[a]
            check(row["epoch"] == i + 1 and
                  abs(row["lr"] - (2e-6 + 9e-6 * (1 + math.cos(math.pi * i / 9)))) < 1e-15,
                  "epoch/lr")
            check(abs(q["train_ce"] - d["tr"][i]) < 1e-10 and
                  q["train_correct"] == int(arrays[a + "_correct"][i].sum()), "train summary")
            check(math.isfinite(q["weight_rel"]) and
                  (q["weights"] == row["F"]["weights"]) == (q["weight_rel"] == 0), "weights")
            metric(q["val"], d["vc"][i + 1], d["vce"][i + 1])


def audit_seed(path, seed, labels, previous, init):
    arms = "FMOR" if seed == SEEDS[0] else "FMO"
    with np.load(path / f"{seed}.npz", allow_pickle=False) as pack:
        arrays = {name: pack[name] for name in pack.files}
    order = arrays["order"]
    check(order.shape == (10, 1280) and order.dtype.kind in "iu" and
          np.all(np.sort(order, axis=1) == np.arange(1280)), "batch order")
    for row in order:
        check(row.tobytes() not in previous["orders"], "repeated permutation")
        previous["orders"].add(row.tobytes())
    data = {}
    for a in arms:
        loss, val, test = (arrays[a + "_" + key] for key in ("loss", "val", "test"))
        check(loss.shape == (10, 40) and val.shape == (11, 640, 10) and test.shape == (10000, 10)
              and all(np.isfinite(t).all() for t in (loss, val, test)) and (loss >= 0).all(),
              f"shape/nonfinite {seed}/{a}")
        if a + "_correct" in arrays:
            counts = arrays[a + "_correct"]
            check(counts.shape == loss.shape and counts.dtype.kind in "iu" and
                  np.all((counts >= 0) & (counts <= 32)) and
                  counts[0, 0] == arrays["F_correct"][0, 0], "train correct")
        check(identical(previous.setdefault("val0", val[0]), val[0]) and
              identical(loss[:1, :1], arrays["F_loss"][:1, :1]), f"baseline {seed}/{a}")
        if a == "R":
            for key in ("loss", "val", "test", "correct"):
                if key != "correct" or "R_correct" in arrays:
                    check(identical(arrays["R_" + key], arrays["F_" + key]), "F/R " + key)
        p, c, ce = prediction(test, labels["test"])
        _, vc, vce = prediction(val, labels["val"])
        hit = np.flatnonzero(vc * 100 >= 85 * len(labels["val"]))
        data[a] = dict(pred=p, correct=int(c), ce=ce, vc=vc, vce=vce,
                       tr=loss.mean(axis=1, dtype=np.float64),
                       auc=(vce[:-1] + vce[1:]).mean() / 2,
                       first85=int(hit[0]) if len(hit) else None)
    record = path / f"{seed}.json"
    if record.exists():
        r = json.loads(record.read_text(encoding="utf-8"))
        check(r["seed"] == seed, "wrong seed")
        verify_record(r, arms, arrays, data, init)
    return data


def report(runs, y):
    print("Arms: test top-1 (%), test CE, validation CE area/10, train & val CE change 10-8, first val >=85%")
    for a in "FMO":
        rows = [d[a] for d in runs.values()]
        values = np.mean([[r["correct"] / 100, r["ce"], r["auc"], r["tr"][9] - r["tr"][7],
                           r["vce"][10] - r["vce"][8]] for r in rows], axis=0)
        print(a, *[f"{x:.9f}" for x in values], [r["first85"] for r in rows])
    print("seed  contrast  delta_pp  delta_val_CE_area/10  flips  gained  lost  both_wrong_changed")
    for a in "MO":
        diff, effects = [], []
        for seed, data in runs.items():
            f, b = data["F"], data[a]
            cf, cb = f["pred"] == y, b["pred"] == y
            gain, loss = int((cf & ~cb).sum()), int((cb & ~cf).sum())
            flips = int((f["pred"] != b["pred"]).sum())
            check(gain - loss == f["correct"] - b["correct"], "discordance")
            diff.append(gain - loss)
            effects.append([f["auc"] - b["auc"], flips, gain, loss, flips - gain - loss])
            print(seed, "F-" + a, f"{diff[-1]/100:+.2f}", f"{effects[-1][0]:+.10f}", *effects[-1][1:])
        print("means", "F-" + a, f"{np.mean(diff)/100:+.8f}",
              *(f"{x:.10f}" for x in np.mean(effects, axis=0)))
        if len(diff) == 8:
            d = np.asarray(diff, dtype=np.int64)
            margin = T7 * d.std(ddof=1) / math.sqrt(8) / 100
            mu = d.mean() / 100
            hits = sum(1 for signs in itertools.product((-1, 1), repeat=8)
                       if abs(d @ signs) >= abs(d.sum()))
            print(f"F-{a} 95% t CI (pp) [{mu-margin:+.9f}, {mu+margin:+.9f}]"
                  f"  two-sided sign-flip p={hits}/256={hits/256:.9f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    path = args.run_dir
    print("SHA256SUMS:", verify_digests(path))
    labels = get_labels(path, args.archive)
    print("Split counts, class balance and pixel hashes OK; archive re-derived:", bool(args.archive))
    manifest = path / "manifest.json"
    init = None
    if manifest.exists():
        m = json.loads(manifest.read_text(encoding="utf-8"))
        check(m["seeds"] == SEEDS and m["batch"] == 32 and m["epochs"] == 10 and
              all(m[k] == v for k, v in SIZES.items()) and m["head"] == 320 and
              len(m["layers"]) == 25 and m["layers"][12] == "blocks.6.norm1", "protocol")
        init = m["init"]
    previous, runs = {"orders": set()}, {}
    for seed in SEEDS:
        if args.partial and not (path / f"{seed}.npz").is_file():
            continue
        runs[seed] = audit_seed(path, seed, labels, previous, init)
    print(f"Validated {len(runs)}/8 seeds; F/R checked: {SEEDS[0] in runs}")
    print("JSON records checked:", [s for s in runs if (path / f"{s}.json").is_file()])
    if runs:
        report(runs, labels["test"])


if __name__ == "__main__":
    main()
