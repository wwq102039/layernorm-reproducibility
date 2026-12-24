"""Recompute the witness, image counts, paired row-order study and software comparison."""
from collections import Counter, defaultdict
import csv
from fractions import Fraction as F
import gzip
from itertools import product
import math
from pathlib import Path
import re

import numpy as np

from geometry import Edge, bits, require
from witness import CAND, witness

HERE = Path(__file__).resolve().parent
STACKS = ("cu118", "cu128")


def records(name, expected):
    opener = gzip.open if name.endswith(".gz") else open
    with opener(HERE / name, "rt", encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == expected, name)
    return rows


def predict(row, name):
    costs = [float(row[name + "_" + k]) for k in CAND]
    require(all(0 <= v < math.inf for v in costs), "invalid score")
    m = min(costs)
    label = CAND[costs.index(m)] if costs.count(m) == 1 else "abstain"
    require(label == row[name], f"inconsistent recorded decision for {name}")
    return label


def check_witness():
    ref = {(str(r["probe"]), r["state"]): r for r in witness()}
    require(len(ref) == 8, "witness coverage")
    for probe, n in (("0", 1), ("1", 4)):
        rows = [ref[probe, k] for k in CAND]
        require(len({r["dx"] for r in rows}) == n, "input-gradient equivalence")
        if probe == "0":
            require(len({(r["dg"], r["db"]) for r in rows}) == 1, "affine gradients")
        gap = min(F(r["margin"]) for r in rows)
        require(gap > (F(15, 10**6) if probe == "0" else F(46, 10**7)), "cell boundary")
        print(f"Table 2, probe {probe}, dX in {CAND} order:", [r["dx"] for r in rows],
              f"minimum margin {float(gap):.9g}")
    expected = set(product(STACKS, ("supplied", "native"), ("0", "1"), CAND))
    count = 0
    for r in records("witness_cuda.csv", 32):
        key = tuple(r[k] for k in ("stack", "source", "probe", "state"))
        require(key in expected, "duplicate or unplanned witness")
        expected.remove(key)
        w = ref[r["probe"], r["state"]]
        require(all(r[k] == w[k] for k in ("dx", "dg", "db")), "device gradient words")
        if r["source"] == "supplied":
            require(all(F(float(r[k])) == F(w[k]) for k in ("mean", "rstd")), "supplied state")
        require((r["matches"], r["repeats"]) == ("1", "25"), "repeat metadata")
        count += int(r["repeats"])
    require(not expected and count == 800, "witness repeat coverage")
    print("CUDA summaries matched all 32 combinations, representing 800 recorded calls.")


def check_images():
    images = records("panels.csv", 200)
    for col in ("member_digest", "file_digest", "rgb_digest", "transform_digest"):
        hashes = {r[col] for r in images}
        require(len(hashes) == 200 and all(re.fullmatch("[0-9a-f]{64}", x) for x in hashes), col)
    classes = (0, 217, 482, 491, 497, 566, 569, 571, 574, 701)
    for panel, size in (("A", 40), ("B", 40), ("C", 20)):
        rows = [r for r in images if r["panel"] == panel]
        require(sorted(int(r["panel_id"]) for r in rows) == list(range(size * 2)), "panel IDs")
        sites = 0
        for model, layers in (("ViT", 25), ("ConvNeXt", 23)):
            subset = [r for r in rows if r["model"] == model]
            require(sorted(int(r["image"]) for r in subset) == list(range(size)), "image IDs")
            require(all(classes[int(r["image"]) % 10] == int(r["target"]) for r in subset), "class")
            sites += len(subset) * layers * 2
        print(f"Table 3, {panel}: {len(rows)} images, {sites*4} controlled cases, "
              f"{sites*2 if panel == 'C' else 0} patch cases")


def check_orders():
    arms = ("native", "fp32")
    counts = np.zeros((2, 15), dtype=np.int64)
    pairs = {arm: {} for arm in arms}
    for r in records("orders.csv.gz", 2700):
        arm, i, batch = r["arm"], int(r["pair"]), int(r["batch"])
        require(0 <= i < 1350 and i not in pairs[arm] and batch == 1+i//90, "pair key")
        pairs[arm][i] = r
        if predict(r, "first") != predict(r, "last"):
            counts[arms.index(arm), batch-1] += 1
            if arm == "fp32":
                require(tuple(r[k] for k in ("batch", "rows", "width", "dtype", "first",
                                            "last", "changed_words")) ==
                        ("2", "3136", "128", "float16", "low", "M", "2"), "residual change")
    native, fp32 = (pairs[k] for k in arms)
    for i in range(1350):
        require(all(native[i][k] == fp32[i][k] for k in ("batch", "dtype", "rows", "width")), "pair")
    require(counts.sum(axis=1).tolist() == [732, 1], "row order changes")
    draws = np.random.default_rng(122211).integers(0, 15, size=(10000, 15))
    delta = counts[0] - counts[1]
    interval = np.percentile(delta[draws].sum(axis=1)*100/1350, [2.5, 97.5])
    require(tuple(np.round(interval, 2)) == (50.30, 57.93), "batch bootstrap")
    for arm, changes in zip(arms, counts):
        print("Figure 1,", arm, "changes per 90 cases:", changes.tolist())
    print(f"Paired difference {delta.sum()*100/1350:.2f} pp, 95% CI [{interval[0]:.2f}, {interval[1]:.2f}]")

    edges = defaultdict(dict)
    norms = {}
    for r in records("bounds.csv.gz", 4050):
        i, rival, n = int(r["pair"]), r["rival"], int(r["norm2"])
        require(n > 0 and norms.setdefault(i, n) == n, "inconsistent squared norm")
        require(r["winner"] == native[i]["first"] and rival not in edges[i], "edge")
        e = Edge(*(int(r[k]) for k in ("h", "c", "t")))
        require(e.c > 0 and e.t >= 0, "invalid edge coefficients")
        m, _, scale = bits(native[i]["dtype"])
        require(n * 10**30 >= 4 * (1 << (2 * scale)), "denominator floor")
        edges[i][rival] = e.strict(n, 1 << (2 * (m + 1)))
    stable = Counter()
    for i, r in native.items():
        require(set(edges[i]) == set(CAND) - {r["first"]}, "missing rival")
        if all(edges[i].values()):
            stable[r["first"]] += 1
    require((stable.total(), stable.total() - stable["low"]) == (191, 104), "stability counts")
    print("Stable native decisions at one unit roundoff:", dict(stable), "of which 104 are wrong.")


def check_weights(rows):
    lower, upper = F(0), None
    for r in rows:
        for j in CAND:
            if j == r["truth"]:
                continue

            def gap(name):
                return F(float(r[name + "_" + j])) - F(float(r[name + "_" + r["truth"]]))

            x = gap("dx")
            slope = gap("joint") - x
            if slope > 0:
                lower = max(lower, -x / slope)
            elif slope < 0 and (upper is None or -x / slope < upper):
                upper = -x / slope
    require(upper is not None and lower > upper and round(float(lower), 6) == 0.193598
            and round(float(upper), 6) == 0.176117, "Swin constraint intersection")
    print(f"SwinV2 would require weight > {float(lower):.9f} and < {float(upper):.9f}.")


def check_stacks():
    groups = defaultdict(dict)
    for r in records("software.csv.gz", 28544):
        key = (r["input_id"], r["truth"])
        group = groups[r["stack"], r["model"]]
        require(key not in group and key[1] in CAND, "software case ID")
        for k in ("dx", "joint", "rev_joint"):
            predict(r, k)
        group[key] = r

    totals = {"MaxViT": (5760, 5753, 5750, 5750), "SwinV2": (512, 511, 510, 510),
              "ViT": (8000, 7889, 7948, 7951)}
    print("Table 4: model, n, input-only hits, joint hits (cu118, cu128)")
    for model, target in totals.items():
        a, b = (groups[t, model] for t in STACKS)
        require(a.keys() == b.keys() and set(Counter(k[0] for k in a).values()) == {4}, "matched inputs")
        require(all(all(a[k][f] == b[k][f] for f in ("batch", "dtype", "rows", "dx")) for k in a),
                "matched metadata and input-only decisions")
        hits = (len(a), sum(r["dx"] == r["truth"] for r in a.values()),
                *(sum(r["joint"] == r["truth"] for r in g.values()) for g in (a, b)))
        require(hits == target, f"{model} counts")
        print(model, *hits)
        diff = [k for k in a if a[k]["joint"] != b[k]["joint"]]
        if model != "ViT":
            require(not diff and all(a[k]["rev_joint"] == b[k]["rev_joint"] for k in a), "stack mismatch")
            flips = sum(r["joint"] != r["rev_joint"] for r in a.values())
            require(flips == (4 if model == "MaxViT" else 1), "reversal")
            if model == "SwinV2":
                for g in (a, b):
                    check_weights(g.values())
            continue
        require(len(diff) == 5 and all(a[k]["rows"] == "197" for k in diff), "ViT changes")
        for g in (a, b):
            for f, n in (("dx_fp", 28), ("observed", 8)):
                freq = Counter((r["input_id"], r[f]) for r in g.values())
                require(max(freq.values()) == 2 and len(freq) == 8000-n, f"ViT collisions {f}")
        print("ViT: 5 cross-stack changes. Indistinguishable pairs: 28 (dX), 8 (triplet). Ceiling 7992/8000.")


if __name__ == "__main__":
    check_witness()
    check_images()
    check_orders()
    check_stacks()
    print("PASS: witness, panels, order sensitivity, stability and software comparisons.")
