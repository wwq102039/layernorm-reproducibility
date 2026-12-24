"""Recompute Tables 6-9 and Figure 3 from local scores and timed runs."""

import csv
import gzip
import math
import random
import re
from collections import Counter, defaultdict
from itertools import permutations, product
from pathlib import Path
from statistics import median

import numpy as np


DATA = Path(__file__).resolve().parent / "data"
STATES = ("wide", "R", "M", "low")
VERSIONS = ("wide", "low")
TIE = "abstain"
N = {"ViT": 25, "ConvNeXt": 23}
SEED = 122220
ARMS = ("native", "single", "adaptive", "always")


def check(condition, context):
    if not condition:
        raise ValueError(f"Mismatch in {context}")


def read(name, size):
    opener = gzip.open if name.endswith(".gz") else open
    with opener(DATA / name, "rt", encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == size, name)
    return rows


def fingerprint(v):
    return re.fullmatch("[0-9a-f]{64}", v) is not None


def winner(scores):
    check(all(0 <= x < math.inf for x in scores.values()), "nonnegative finite scores")
    best = min(scores.values())
    labels = [k for k, x in scores.items() if x == best]
    return labels[0] if len(labels) == 1 else TIE


def decode(row):
    """The optional probe replaces the first joint score on triggered cases."""
    d = {k: float(row["d_" + k]) for k in STATES}
    s = {k: float(row["s_" + k]) for k in STATES}
    dx, joint = winner(d), winner(s)
    gain = winner({k: s[k] - d[k] for k in STATES})
    adaptive = dx != joint or joint == TIE
    extended = adaptive or gain not in (TIE, joint)
    check(row["calls"] == str(1 + extended), "backward calls")
    if extended:
        check(fingerprint(row["probe_hash"]), "probe digest")
        probe = winner({k: float(row["p_" + k]) for k in STATES})
    else:
        check(not row["probe_hash"] and not any(row["p_" + k] for k in STATES),
              "unused probe")
        probe = None
    pred = dict(dx=dx, joint=joint, gain=gain, adaptive=probe if adaptive else joint,
                conflict=probe if extended else joint)
    check(all(row[k] == v for k, v in pred.items()), f"decision at id {row['id']}")
    check(row["repeated"] == "1" and fingerprint(row["observed"]), "repeat flag and digest")
    check(all(0 <= float(row[k]) < math.inf for k in ("tolerance", "se_dx", "se_dg", "se_db")),
          "error statistics")
    pred.update(pair=winner({k: s[k] for k in VERSIONS}),
                tolerance="alarm" if float(row["tolerance"]) > 1 else "wide",
                q_adaptive=adaptive, q_conflict=extended)
    return pred


def local_records():
    sites = read("sites.csv.gz", 1920)
    cases = read("cases.csv.gz", 11520)
    labels = read("labels.csv", len(cases))
    layers = {m: list(dict.fromkeys(s["layer"] for s in sites if s["model"] == m)) for m in N}
    rng = random.Random(SEED)
    layout = []
    for m, n in N.items():
        check(len(layers[m]) == n, m)
        # Global image indices interleave models in groups of ten.
        for b, layer, dtype in product(range(20), layers[m], ("bfloat16", "float16")):
            image = b + (10 if b >= 10 else 0) + (10 if m == "ConvNeXt" else 0)
            layout.append((m, str(b), str(image), layer, dtype))

    rows = []
    for i, (site, expected) in enumerate(zip(sites, layout, strict=True)):
        key = tuple(site[k] for k in ("model", "batch", "image", "layer", "dtype"))
        check(site["site"] == str(i) and key == expected, f"site {i}")
        check(all(0 < float(site["norm_" + x]) < math.inf for x in ("dx", "dg", "db")),
              f"reference energy at site {i}")
        check(site["same_db"] == site["autograd"] == "1", "bias and autograd flags")
        order = [("liger", "low"), ("liger", "wide")] + [("torch", k) for k in STATES]
        rng.shuffle(order)
        observed = {}
        for j, state in enumerate(order, start=6*i):
            row, label = cases[j], labels[j]
            check(row["id"] == label["id"] == str(j) and row["site"] == str(i), "alignment")
            check((label["backend"], label["truth"]) == state, "randomized label order")
            observed[state] = row["observed"]
            rows.append({**site, **row, **label, **decode(row)})
        old, fixed = (observed["liger", k] for k in ("low", "wide"))
        check(fingerprint(site["parent_forward"]) and site["parent_forward"] == site["fix_forward"],
              "forward agreement")
        check(fingerprint(site["saved_old"]) and site["saved_old"] == site["cast_new"],
              "rounded statistics")
        check(old != fixed and old == site["restored_old"], "old statistics in fixed backward")
    return rows, layers


def table6(rows):
    expected = {
        "liger": {"joint": (3831, 7, 2, 0), "adaptive": (3833, 5, 2, 54),
                  "conflict": (3837, 1, 2, 61), "pair": (3840, 0, 0, 0)},
        "torch": {"joint": (7652, 24, 4, 0), "adaptive": (7669, 7, 4, 135),
                  "conflict": (7673, 3, 4, 151)},
    }
    print("Table 6: backend, rule, hits, wrong, abstentions, extra calls")
    for backend, methods in expected.items():
        group = [r for r in rows if r["backend"] == backend]
        for method, target in methods.items():
            hit = sum(r[method] == r["truth"] for r in group)
            ties = sum(r[method] == TIE for r in group)
            calls = sum(r.get("q_" + method, 0) for r in group)
            counts = (hit, len(group) - hit - ties, ties, calls)
            print(backend, method, *counts)
            check(counts == target, (backend, method))

    controls = [r for r in rows if r["backend"] == "torch"]
    means = [r for r in controls if r["truth"] == "R"]
    invs = [r for r in controls if r["truth"] == "M"]
    misuses = (sum(r["pair"] == "wide" for r in means), sum(r["pair"] == "low" for r in invs))
    check(misuses == (1919, 1919), "two-state misuse")
    check(Counter(r["joint"] for r in means) == {"wide": 8, TIE: 2, "R": 1910}, "R decision")
    print("Two-state misuse: R -> wide and M -> low, each out of 1920:", *misuses)

    # Reuse each bootstrap draw across all rules for the same 20 images.
    draws = np.random.default_rng(SEED).integers(0, 20, (10000, 20))
    print("Paired changes: percentage points and 95% image bootstrap interval")
    for backend, model, new, old, target in [
        ("liger", "ViT", "adaptive", "joint", (0.1, 0, 0.3)),
        ("liger", "ConvNeXt", "adaptive", "joint", (0, -0.326, 0.272)),
        ("liger", "ViT", "conflict", "adaptive", (0.2, 0, 0.45)),
        ("liger", "ConvNeXt", "conflict", "adaptive", (0, 0, 0)),
        ("torch", "ViT", "conflict", "adaptive", (0.1, 0.025, 0.2)),
        ("torch", "ConvNeXt", "conflict", "adaptive", (0, -0.082, 0.082)),
    ]:
        group = [r for r in rows if r["backend"] == backend and r["model"] == model]
        delta = np.zeros(20, dtype=np.int64)
        for r in group:
            delta[int(r["batch"])] += int(r[new] == r["truth"]) - int(r[old] == r["truth"])
        unit = 100 / len(group)
        interval = np.percentile(delta[draws].sum(axis=1) * unit, [2.5, 97.5])
        values = tuple(round(float(v), 3) for v in (delta.sum() * unit, *interval))
        print(backend, model, new, "-", old, *values)
        check(values == target, "paired changes")


def table7(rows):
    versions = [r for r in rows if r["backend"] == "liger"]
    for truth, expected in [("low", (0.1685, 0.1690, 0.1177)), ("wide", (0.1179, 0.1218, 0.1177))]:
        part = [r for r in versions if r["truth"] == truth]
        alarms = Counter(r["dtype"] for r in part if r["tolerance"] == "alarm")
        check(alarms == ({"float16": 197, "bfloat16": 577} if truth == "low" else {}),
              "tolerance alarms")
        errors = []
        for k in ("dx", "dg", "db"):
            num = math.fsum(float(r["se_" + k]) for r in part)
            den = math.fsum(float(r["norm_" + k]) for r in part)
            errors.append(round(100 * math.sqrt(num / den), 4))
        check(tuple(errors) == expected, "pooled relative errors")
        print(truth, "alarms", dict(alarms), "relative errors (%)", *errors)

    groups = defaultdict(dict)
    for r in versions:
        groups[r["image"], r["dtype"]][r["layer"], r["truth"]] = r
    check(len(groups) == 80, "local panels")
    print("Table 7: clean passed /80, located /1920, located in both /960")
    for method, target in {
        "tolerance": (80, 774, 193), "dx": (56, 1346, 484), "joint": (74, 1782, 845),
        "adaptive": (77, 1851, 891), "conflict": (78, 1875, 915), "pair": (80, 1920, 960),
    }.items():
        clean, located = 0, Counter()
        for (image, dtype), group in groups.items():
            names = [name for name, truth in group if truth == "wide"]
            bad = {name for name in names if group[name, "wide"][method] != "wide"}
            clean += not bad
            for name in names:
                # Replacing a single site must leave every other site clean.
                if not (bad - {name}) and group[name, "low"][method] not in ("wide", TIE):
                    located[image, name] += 1
        counts = (clean, sum(located.values()), sum(n == 2 for n in located.values()))
        print(method, *counts)
        check(counts == target, method)


def table8(layers):
    runs = read("net.csv", 16)
    records = read("scores.csv", 768)
    runmap = {(r["model"], r["target"], r["dtype"]): r for r in runs}
    scores = {(r["model"], r["target"], r["dtype"], r["layer"], r["mode"]): r for r in records}
    print("Table 8: model, clean, located, score rows before classifier duplication")
    for model, n in N.items():
        names = layers[model]
        clean = located = count = 0
        for target, dtype in product(("", names[0], names[n//2], names[-1]), ("fp16", "bf16")):
            key = (model, target, dtype)
            net = runmap[key]
            baseline = runmap[model, "", dtype]
            check(net["image"] == ("0" if model == "ViT" else "10"), "integration image")
            check(fingerprint(net["logits"]) and net["logits"] == baseline["logits"], "logits")
            check(math.isfinite(float(net["loss"])) and net["loss"] == baseline["loss"], "loss")
            check(fingerprint(net["image_grad"]) and
                  (net["image_grad"] != baseline["image_grad"]) == bool(target), "gradient")
            for name in names:
                count += 1
                pair, single = (scores[key + (name, mode)] for mode in ("pair", "single"))
                check(all(pair[k] == single[k] for k in STATES), "same score vector")
                for row, labels in ((pair, VERSIONS), (single, STATES)):
                    label = winner({k: float(row[k]) for k in labels})
                    status = "ok" if label == "wide" else "unresolved" if label == TIE else "mismatch"
                    check(row["decision"] == label and row["status"] == status, "integration rule")
                    check(status == ("mismatch" if name == target else "ok"), "unique localization")
                    check(row["image"] == net["image"] and int(row["exit_code"]) == int(bool(target)),
                          "batch result")
            clean += not target
            located += bool(target)
        print(model, clean, located, count)
        check((clean, located, count) == (2, 6, n * 8), "network runs")


def table9():
    jobs = read("timing_cases.csv", 10)
    times = read("times.csv", 1920)
    memory = read("memory.csv", 120)
    latency = defaultdict(list)
    peak = defaultdict(list)
    for case, job in enumerate(jobs):
        trigger = case in (4, 9)
        check(int(job["case"]) == case and job["subset"] == ("trigger" if trigger else "endpoints"),
              "timing subset")
        check(int(job["expected_calls"]) == 1 + trigger, "adaptive call count")
        records = [r for r in times if int(r["case"]) == case]
        check([(int(r["block"]), int(r["position"])) for r in records] ==
              list(product(range(48), range(4))), "timing blocks")
        for cycle in (0, 24):
            orders = [tuple(r["arm"] for r in records[b*4:b*4+4]) for b in range(cycle, cycle+24)]
            check(set(orders) == set(permutations(ARMS)), "balanced timing orders")
        for arm in ARMS:
            part = [r for r in records if r["arm"] == arm]
            calls = 2 if arm == "always" or (arm == "adaptive" and trigger) else 1
            check(all(int(r["calls"]) == calls and r["decision"] == job.get("expected_" + arm, "")
                      and int(r["ns"]) > 0 for r in part), "timing route")
            latency[arm].append(median(int(r["ns"]) for r in part) / 1e6)
            mem = [r for r in memory if int(r["case"]) == case and r["arm"] == arm]
            check([int(r["rep"]) for r in mem] == [0, 1, 2], "memory coverage")
            check(all(int(r["baseline_bytes"]) > 0 and
                      0 <= int(r["return_delta_bytes"]) <= int(r["peak_delta_bytes"]) for r in mem),
                  "memory deltas")
            peak[arm].append(max(int(r["peak_delta_bytes"]) for r in mem) / 2**20)

    print("Table 9: endpoint ms, triggered ms, max endpoint peak MiB")
    endpoints = [i for i in range(10) if i not in (4, 9)]
    for arm, target in {
        "native": (0.226, 0.280, 1.174), "single": (7.118, 4.961, 22.586),
        "adaptive": (7.138, 9.463, 22.586), "always": (13.317, 9.351, 23.160),
    }.items():
        ms = latency[arm]
        vals = (median(ms[i] for i in endpoints), median(ms[i] for i in (4, 9)),
                max(peak[arm][i] for i in endpoints))
        print(arm, *(f"{v:.3f}" for v in vals))
        check(tuple(round(v, 3) for v in vals) == target, arm)
    print("Figure 3: per-case medians (ms), cases 0 through 9")
    for arm, target in {
        "native": [0.17685, 0.25235, 0.2506, 0.1484, 0.17615, 0.1838, 0.257, 0.23125, 0.22095, 0.38475],
        "adaptive": [3.436, 7.30455, 6.97165, 3.02225, 5.9374, 4.9838, 9.21505, 9.27695, 7.3552, 12.989],
        "always": [6.9636, 13.58505, 13.2915, 6.37155, 5.87755, 9.42805, 17.87395, 18.87515, 13.3425, 12.82445],
    }.items():
        check(latency[arm] == target, "Figure 3")
        print(arm, *latency[arm])


def main():
    rows, layers = local_records()
    table6(rows)
    table7(rows)
    table8(layers)
    table9()
    print("PASS: patch, rollback and cost evidence")


if __name__ == "__main__":
    main()
