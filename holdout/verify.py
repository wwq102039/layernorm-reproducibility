"""Replay the development and confirmation panels from candidate scores."""
import csv
import gzip
import hashlib
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
POLICIES = ("wide", "R", "M", "low")
NA = "abstain"
SITES = {"ViT": 25, "ConvNeXt": 23}
SHA256 = {
    "a": "f150b8d2b90a8e23850fafc2389192d63ad59038247086ae6723dc5ad46470f3",
    "b": "5b2a570ffb8071ff10862a67de1cb2d7587739586224c5bd1e63f8289965dec3",
}
METHODS = ("dx", "joint", "probe", "two", "tie_probe", "gated_sum", "gate")
TABLE5 = {
    "ViT": ((7844, 0), (7939, 0), (7970, 0), (7980, 8000),
            (7964, 25), (7974, 160), (7979, 160)),
    "ConvNeXt": ((7317, 0), (7333, 0), (7318, 0), (7335, 7360),
                 (7335, 4), (7346, 52), (7349, 52)),
}
FIGURE2 = {"ViT": (0, 1, 23, 9, 2, 0, 1, 1, 2, 1),
           "ConvNeXt": (1, 0, 26, 10, 1, 2, 0, 0, 0, 0)}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load(panel):
    path = HERE / f"{panel}.csv.gz"
    check(hashlib.sha256(path.read_bytes()).hexdigest() == SHA256[panel], path.name)
    blocks = {name: [] for name in SITES}
    with gzip.open(path, "rt", encoding="ascii", newline="") as f:
        for row in csv.DictReader(f):
            model = row["model"]
            records = blocks[model]
            i, n = len(records), SITES[model]
            check((int(row["id"]), int(row["image"]), int(row["site"]), row["dtype"]) ==
                  (i, i // (8*n), i // 8 % n, ("bfloat16", "float16")[i // 4 % 2]),
                  f"misaligned record {panel}/{model}/{i}")
            records.append(row)
    for model, records in blocks.items():
        check(len(records) == 40 * 8 * SITES[model], "panel length")
        for i in range(0, len(records), 4):
            check({x["truth"] for x in records[i:i+4]} == set(POLICIES), "quartet")
    return blocks


def winner(v):
    m = min(v)
    return POLICIES[v.index(m)] if v.count(m) == 1 else NA


def decisions(dx, joint, probe):
    """Only the two sets of candidate scores enter decisions. Lower is better."""
    x, j, p = winner(dx), winner(joint), winner(probe)
    total = winner([s + t for s, t in zip(joint, probe)])
    ask = j == NA or x != j
    gain = [s - d for d, s in zip(dx, joint)]
    scaled = [[d + w * g for d, g in zip(dx, gain)] for w in (0.25, 4.0)]
    robust = NA
    unit_gap = end_gap = 0.0
    if j != NA:
        k = POLICIES.index(j)
        rivals = [i for i in range(4) if i != k]
        if all(v[i] > 2*v[k] for v in scaled for i in rivals):
            robust = j

        def margin(vectors):
            return min((v[i]-v[k])/(v[i]+v[k]) if v[i]+v[k] else 0.0
                       for i in rivals for v in vectors)

        unit_gap, end_gap = margin([joint]), margin(scaled)
    return dict(dx=x, joint=j, probe=p, two=total, robust=robust,
                tie_probe=p if j == NA else j, gated_sum=total if ask else j,
                gate=p if ask else j, ask=ask, unit_gap=unit_gap, end_gap=end_gap,
                conflict=not ask and winner(gain) not in (NA, j))


def replay(records, panel):
    for row in records:
        dx, joint, probe = [[float(row[f"{key}_{k}"]) for k in POLICIES]
                            for key in ("dx", "joint", "probe")]
        check(all(math.isfinite(t) and t >= 0 for t in dx + joint + probe)
              and all(s >= d for d, s in zip(dx, joint)), "invalid scores")
        outputs = decisions(dx, joint, probe)
        for k in ("dx", "joint", "probe", "two", "robust"):
            check(outputs[k] == row["saved_"+k], f"decision mismatch {row['id']} {k}")
        if panel == "b":
            check(outputs["gate"] == row["saved_gate"] == row["live_decision"]
                  and int(row["live_calls"]) == 1 + outputs["ask"], "replay mismatch")
        row.update(outputs)


def count(records, key):
    return sum(r[key] == r["truth"] for r in records)


def development(model, rows):
    def errors_answers(key):
        answers = sum(r[key] != NA for r in rows)
        return answers - count(rows, key), answers
    values = (errors_answers("joint"), errors_answers("robust"),
              count(rows, "joint") - count(rows, "robust"),
              count(rows, "two") - count(rows, "joint"))
    check(values == {"ViT": ((30, 7990), (13, 7875), 98, 23),
                     "ConvNeXt": ((29, 7354), (6, 7181), 150, 9)}[model], "panel A")
    print("A", model, "joint and strict (errors, answers), lost hits, two-call gain:", values)


def gain(r, method="gate"):
    return int(r[method] == r["truth"]) - int(r["joint"] == r["truth"])


def budget(model, rows, b):
    """Post hoc equal-budget comparisons, averaging over a tied cutoff."""
    n = len(rows)
    deltas = [gain(r, "probe") for r in rows]

    def expected(field):
        weights = [int(r["joint"] != NA) if field == "tie" else r[field] for r in rows]
        threshold = sorted(weights)[b-1]
        share = Fraction(b - sum(x < threshold for x in weights), weights.count(threshold))
        return sum(d * (share if x == threshold else int(x < threshold))
                   for x, d in zip(weights, deltas))

    actual = (Fraction(b*sum(deltas), n), expected("tie"), expected("unit_gap"),
              expected("end_gap"), sum(map(gain, rows)))
    check(actual == {"ViT": (Fraction(31, 50), Fraction(40037, 1595), 40, 42, 40),
                     "ConvNeXt": (Fraction(-39, 368), Fraction(1158, 613), 4, 9, 16)}[model],
          "budget comparison")
    print("B", model, "equal-budget net hits (uniform, ties first, unit, ends, gate):",
          " ".join(f"{float(x):.6f}" for x in actual))


def image_effects(model, rows):
    delta = np.zeros(40, dtype=np.int64)
    for r in rows:
        delta[int(r["image"])] += gain(r)
    hist = Counter(delta.tolist())
    check(tuple(hist[k] for k in range(-2, 8)) == FIGURE2[model], "Figure 2")
    print("Figure 2", model, "image counts at net gains -2..7:", [hist[i] for i in range(-2, 8)])
    cis = []
    for stratified in (False, True):
        rng = np.random.default_rng(122218)
        indices = (rng.integers(0, 4, (10000, 40))*10 + np.arange(40) % 10 if stratified
                   else rng.integers(0, 40, (10000, 40)))
        samples = delta[indices].sum(axis=1) * (100.0/len(rows))
        cis.extend(np.quantile(samples, [0.025, 0.975]))
    target = {"ViT": [19, 65, 20, 63], "ConvNeXt": [6, 27, 7, 26]}[model]
    check(np.allclose(cis, np.array(target)*100/len(rows), atol=1e-10, rtol=0), "bootstrap")
    print("B", model, f"paired gain {100*delta.sum()/len(rows):.4f} pp,",
          "95% intervals (image, stratified):", " ".join(f"{v:.4f}" for v in cis))
    changed = [r for r in rows if int(r["input_changed"])]
    check(all(r["image"] == "9" for r in changed)
          and all(int(r["output_changed"]) <= int(r["input_changed"]) for r in rows),
          "unexpected recapture difference")
    drift = len(changed), sum(int(r["output_changed"]) for r in changed)
    check(drift == ((112, 108) if model == "ViT" else (0, 0)), "recapture")
    if model == "ViT":
        check(delta.sum() - delta[9] == 39, "image 9 exclusion")
    print("B", model, "live calls:", sum(int(r["live_calls"]) for r in rows),
          "recapture differences (inputs, outputs):", drift)


def pairs_and_errors(model, rows):
    split = persistent = paired_gain = 0
    for i in range(0, len(rows), 4):
        group = rows[i:i+4]
        for key, size in Counter(r["obs_group"] for r in group).items():
            if size == 1:
                continue
            pair = [r for r in group if r["obs_group"] == key]
            check(size == 2 and all(r["joint"] == NA and r["ask"] for r in pair), "tie")
            if pair[0]["probe_group"] != pair[1]["probe_group"]:
                split += 1
                paired_gain += count(pair, "gate")
            else:
                persistent += 1
                check(model == "ConvNeXt" and i == 6252 and
                      {r["truth"] for r in pair} == {"M", "low"}
                      and all(r["gate"] == NA for r in pair), "persistent pair")
    check((split, persistent, paired_gain) == ((12, 0, 24) if model == "ViT" else (1, 1, 2)),
          "equivalence classes")
    extra = [r for r in rows if r["conflict"]]
    missed = [r for r in rows if not r["ask"] and r["gate"] != r["truth"]]
    flip = {"wide": "R", "R": "wide", "M": "low", "low": "M"}
    check((len(extra), len(missed)) == ((22, 16) if model == "ViT" else (24, 7))
          and count(extra, "probe") == len(extra)
          and all(r["conflict"] and r["truth"] == flip[r["gate"]] for r in missed),
          "post hoc conflicts")
    print("B", model, "split pairs, persistent pairs, paired gain, other gain:",
          split, persistent, paired_gain, sum(map(gain, rows))-paired_gain)
    print("B", model, "post hoc extra probes and agreement errors:", len(extra), len(missed))


def confirmation(model, rows):
    b = sum(r["ask"] for r in rows)
    extras = (0, 0, 0, len(rows), sum(r["joint"] == NA for r in rows), b, b)
    actual = tuple((count(rows, k), q) for k, q in zip(METHODS, extras))
    check(actual == TABLE5[model], "Table 5")
    print("Table 5", model, "hits/extra calls:", " ".join(
        f"{k}={h}/{q}" for k, (h, q) in zip(METHODS, actual)))
    changes = (sum(gain(r) > 0 for r in rows), sum(gain(r) < 0 for r in rows),
               sum(r["gate"] not in (NA, r["truth"]) for r in rows),
               sum(r["gate"] == NA for r in rows))
    check(changes == ((41, 1, 21, 0) if model == "ViT" else (18, 2, 7, 4)), "transitions")
    print("B", model, "gained, lost, wrong, abstained:", *changes)
    image_effects(model, rows)
    pairs_and_errors(model, rows)
    budget(model, rows, b)


def main():
    for panel in ("a", "b"):
        for model, rows in load(panel).items():
            replay(rows, panel)
            if panel == "a":
                development(model, rows)
            else:
                confirmation(model, rows)
    print("PASS: panels A and B, Table 5 and Figure 2")


if __name__ == "__main__":
    main()
