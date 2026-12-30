"""Extract audit-ready figure series from the LayerNorm v1.0.0 public release."""
import argparse
from collections import Counter
import csv
import gzip
import importlib.util
from pathlib import Path
import statistics
import sys

import numpy as np

HOME = Path(__file__).resolve().parent
DTYPES = ("float16", "bfloat16")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def module(repo, name):
    spec = importlib.util.spec_from_file_location(name, repo / name / "verify.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write(name, columns, rows):
    with (HOME / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(columns.split())
        w.writerows(rows)


def panel_b(repo):
    b = module(repo, "holdout")
    precision, images, ci, methods = [], [], [], []
    for model, rows in b.load("b").items():
        b.replay(rows, "b")
        for dt in DTYPES:
            group = [r for r in rows if r["dtype"] == dt]
            changes = Counter(map(b.gain, group))
            n = len(group)
            precision.append([model, dt, n, n-b.count(group, "joint"), n-b.count(group, "gate"),
                              sum(r["ask"] for r in group), changes[1], changes[-1]])
        for i in range(40):
            group = [r for r in rows if int(r["image"]) == i]
            n = len(group)
            images.append([model, i, n, n-b.count(group, "joint"), n-b.count(group, "gate"),
                           sum(map(b.gain, group))])
        delta = np.array([row[-1] for row in images if row[0] == model])
        draw = np.random.default_rng(122218).integers(0, 40, size=(10000, 40))
        lo, hi = np.percentile(delta[draw].sum(axis=1)*100/len(rows), [2.5, 97.5])
        ci.append([model, delta.sum()*100/len(rows), lo, hi])
        extras = sum(r["ask"] for r in rows)
        for k in b.METHODS:
            n_extra = dict(two=len(rows), tie_probe=sum(r["joint"] == b.NA for r in rows),
                           gated_sum=extras, gate=extras).get(k, 0)
            methods.append([model, k, len(rows), n_extra, len(rows)-b.count(rows, k)])
    check([sum(r[i] for r in precision) for i in range(2, 8)] == [15360, 88, 32, 212, 59, 3], "B totals")
    write("b_precision", "model dtype n single_miss adaptive_miss trigger recovered lost", precision)
    write("b_images", "model image n single_miss adaptive_miss gain", images)
    write("b_ci", "model gain_pp lo hi", ci)
    write("b_methods", "model method n extra miss", methods)
    triggers = []
    for panel in ("a", "b"):
        groups = b.load(panel)
        for rows in groups.values():
            b.replay(rows, panel)
        for model in ("all", *groups):
            counts = {k: Counter() for k in ("joint_tie", "dx_tie_only", "disagree", "agree")}
            for m, records in groups.items():
                if model not in ("all", m):
                    continue
                for r in records:
                    key = ("joint_tie" if r["joint"] == b.NA else "dx_tie_only" if r["dx"] == b.NA
                           else "disagree" if r["dx"] != r["joint"] else "agree")
                    check(r["ask"] == (key != "agree"), "trigger logic")
                    counts[key][r["joint"] == r["truth"], r["probe"] == r["truth"]] += 1
            for group, freq in counts.items():
                triggers.append([panel.upper(), model, group, int(group != "agree"), freq.total(),
                                 freq[True, True], freq[False, True], freq[True, False], freq[False, False]])
    write("ab_trigger", "panel model group triggered n both_hit recovered lost both_miss", triggers)


def panel_c(repo):
    c = module(repo, "patch")
    rows, layers = c.local_records()
    codes = c.STATES + (c.TIE,)
    confusion = []
    for backend in ("liger", "torch"):
        for dt in DTYPES + ("all",):
            for method in ("dx", "joint", "adaptive", "conflict", "pair"):
                for truth in (c.VERSIONS if backend == "liger" else c.STATES):
                    freq = Counter(r[method] for r in rows if r["backend"] == backend and r["truth"] == truth
                                   and dt in ("all", r["dtype"]))
                    n = freq.total()
                    check(n == 960 * (1 + (dt == "all")), "confusion matrix")
                    confusion.append([backend, dt, method, truth, *(freq[k] for k in codes), n])
    write("c_confusion", "backend dtype method truth wide R M low abstain n", confusion)
    ratios, quantiles = [], []
    measure = c.read("cases.csv.gz", len(rows))
    for r in rows:
        if r["backend"] == "liger":
            value = float(measure[int(r["id"])]["tolerance"])
            check((value > 1) == (r["tolerance"] == "alarm"), "threshold")
            ratios.append([r["model"], r["batch"], r["site"], r["dtype"], r["truth"], value])
    for dt in DTYPES:
        for truth in c.VERSIONS:
            values = np.array([r[-1] for r in ratios if r[3:5] == [dt, truth]])
            check(len(values) == 960, "tolerance coverage")
            quantiles.append([dt, truth, len(values), np.sum(values > 1),
                              *np.percentile(values, [0, 5, 25, 50, 75, 95, 100])])
    write("c_tolerance", "model image site dtype truth ratio", ratios)
    write("c_quantiles", "dtype truth n alarms min q05 q25 q50 q75 q95 max", quantiles)
    rollback(c, rows, layers)
    times = c.read("times.csv", 1920)
    jobs = c.read("timing_cases.csv", 10)
    medians = []
    for job in jobs:
        groups = [[int(r["ns"]) for r in times if r["case"] == job["case"] and r["arm"] == arm] for arm in c.ARMS]
        check(all(len(v) == 48 for v in groups), "time samples")
        medians.append([job["case"], job["subset"], *(statistics.median(v)/1e6 for v in groups)])
    write("times", "case subset native single adaptive always", medians)


def rollback(c, rows, layers):
    recs = {(r["model"], int(r["batch"]), r["layer"], r["dtype"], r["truth"]): r
            for r in rows if r["backend"] == "liger"}
    counts, per_image = [], []
    for method in ("tolerance", "dx", "joint", "adaptive", "conflict", "pair"):
        clean = single = dual = 0
        for model, names in layers.items():
            for img in range(20):
                located = [set(), set()]
                bothclean = 0
                for i, dt in enumerate(DTYPES):
                    failures = {layer for layer in names if recs[model, img, layer, dt, "wide"][method] != "wide"}
                    bothclean += not failures
                    for target in names:
                        if not (failures - {target}) and recs[model, img, target, dt, "low"][method] not in ("wide", c.TIE):
                            located[i].add(target)
                s = sum(map(len, located))
                d = len(located[0] & located[1])
                per_image.append([method, model, img, len(names), bothclean, s, d])
                clean += bothclean
                single += s
                dual += d
        counts.append([method, clean, single, dual])
    write("c_rollback", "method clean single dual", counts)
    write("c_rollback_images", "method model image sites clean single dual", per_image)
    check(counts[3][1:] == [77, 1851, 891], "adaptive localization")
    # Post hoc. Resample whole images independently within each model, preserving all layer,
    # dtype and method dependencies. Pooled counts use the original model weights.
    rng = np.random.default_rng(122220)
    draws = {model: rng.integers(0, 20, size=(10000, 20)) for model in layers}
    changes = []
    for new, old in (("adaptive", "joint"), ("conflict", "adaptive"), ("adaptive", "tolerance")):
        for metric, index in (("single", 5), ("dual", 6)):
            pooled = np.zeros(10000, dtype=np.int64)
            values = []
            denom = 0
            for model, names in layers.items():
                def hits(method):
                    return np.array([r[index] for r in per_image if r[:2] == [method, model]])
                delta = hits(new) - hits(old)
                sample = delta[draws[model]].sum(axis=1)
                n = 20*len(names)*(1 + (metric == "single"))
                pooled += sample
                denom += n
                values.extend(delta.tolist())
                lo, hi = np.percentile(sample*100/n, [2.5, 97.5])
                changes.append([model, new, old, metric, n, int(delta.sum()), delta.sum()*100/n, lo, hi,
                                (delta > 0).sum(), (delta == 0).sum(), (delta < 0).sum()])
            lo, hi = np.percentile(pooled*100/denom, [2.5, 97.5])
            values = np.asarray(values)
            changes.append(["all", new, old, metric, denom, int(values.sum()), values.sum()*100/denom, lo, hi,
                            (values > 0).sum(), (values == 0).sum(), (values < 0).sum()])
    write("c_rollback_ci", "model new old metric n delta delta_pp lo hi plus tie minus", changes)


def orders(repo):
    totals = []
    with gzip.open(repo / "early/orders.csv.gz", "rt", encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    for k in range(1, 16):
        groups = [[r for r in rows if r["batch"] == str(k) and r["arm"] == arm] for arm in ("native", "fp32")]
        check(all(len(g) == 90 for g in groups), "order pairs")
        totals.append([k, 90, *(sum(r["first"] != r["last"] for r in g) for g in groups)])
    check([sum(r[i] for r in totals) for i in (2, 3)] == [732, 1], "order counts")
    write("orders", "batch n native fp32", totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HOME.parent, help="Root of the public v1.0.0 repository")
    repo = parser.parse_args().repo.resolve()
    sys.dont_write_bytecode = True
    panel_b(repo)
    panel_c(repo)
    orders(repo)
    print("PASS: generated figure inputs.")
