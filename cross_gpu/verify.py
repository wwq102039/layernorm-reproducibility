"""Recompute Table 10 and the paired image sign tests with Python 3.10+."""

import csv
import gzip
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
POLICIES = ("wide", "R", "M", "low")
EXPECTED_ROWS = {
    # number of cases, single misses, triggers, adaptive misses
    ("ViT", "float16"): (4000, 41, 105, 16),
    ("ViT", "bfloat16"): (4000, 20, 55, 5),
    ("ConvNeXt", "float16"): (3680, 25, 43, 11),
    ("ConvNeXt", "bfloat16"): (3680, 2, 9, 0),
}
EXPECTED_SIGNS = {"ViT": (16, 1, 23), "ConvNeXt": (13, 1, 26)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_pairs():
    """Keep the two sources separate until checking exact equality."""
    runs = json.loads((HERE / "runs.json").read_text(encoding="utf-8"))
    require(set(runs) == {"4050", "5060"}, "Expected both device records")
    payloads = []
    for device, run in runs.items():
        with gzip.open(HERE / f"rtx{device}.csv.gz", "rb") as stream:
            data = stream.read()
        require(hashlib.sha256(data).hexdigest() == run["cases_sha256"],
                f"Case CSV changed for RTX {device}")
        lines = data.splitlines(keepends=True)
        require(len(lines) == 15361, f"Wrong CSV length for RTX {device}")
        # Each record occupies a single line. The smoke run used image 0 of each model.
        quick = [line for line in lines[1:] if line.split(b",", 3)[2] == b"0"]
        require(len(quick) == run["quick_rows"] == 384, "Smoke subset size")
        digest = hashlib.sha256(lines[0] + b"".join(quick)).hexdigest()
        require(digest == run["quick_csv_sha256"], "Smoke subset differs")
        payloads.append(data)
    require(payloads[0] == payloads[1], "Device result CSVs differ")
    return runs, payloads[0]


def winner(row, prefix):
    scores = {key: float(row[prefix + key]) for key in POLICIES}
    require(all(0 <= s < math.inf for s in scores.values()), "Invalid score")
    first, second, *_ = sorted(scores, key=scores.get)
    return first if scores[first] < scores[second] else "abstain"


def decide(row):
    """Return the initial decision, trigger and final decision without using truth."""
    for prefix in ("", "p_"):
        for method in ("dx", "joint"):
            expected = winner(row, prefix + "score_" + method + "_")
            require(expected == row[prefix + method], f"Wrong {prefix}{method} label")
        require(0 <= float(row[prefix + "score_bias_residual"]) < math.inf,
                "Invalid bias residual")
    initial = row["joint"]
    trigger = initial == "abstain" or initial != row["dx"]
    final = row["p_joint"] if trigger else initial
    require(row["trigger"] == str(int(trigger)) and row["adaptive"] == final,
            "Adaptive decision differs")
    return initial, trigger, final


def sign_test(gains):
    """Drop ties before the exact two-sided binomial test with p=1/2."""
    plus = sum(x > 0 for x in gains)
    minus = sum(x < 0 for x in gains)
    n = plus + minus
    tail = sum(math.comb(n, k) for k in range(min(plus, minus) + 1))
    return (plus, minus, len(gains) - n), min(1.0, 2 * tail / (2 ** n))


def check_acquisition(raw):
    """Compare the original panel with the fixed panel used by both GPUs."""
    changed = 0
    observations = 0
    locations = set()
    fixed_fields = ("model", "id", "batch", "layer", "dtype", "truth", "dx", "joint", "adaptive")
    replay = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
    with gzip.open(HERE / "earlier_b.csv.gz", "rt", encoding="utf-8", newline="") as f:
        for old, new in zip(csv.DictReader(f), replay, strict=True):
            require(all(old[k] == new[k] for k in fixed_fields), "Earlier case or decision changed")
            diff = old["inputs"] != new["inputs"]
            grad = old["observed"] != new["observed"]
            require(diff or not grad, "Observation changed for identical inputs")
            if diff:
                require((old["model"], old["batch"]) == ("ViT", "9"), "Unexpected image")
                locations.add((old["layer"], old["dtype"]))
            changed += int(diff)
            observations += int(grad)
    require((changed, observations, len(locations)) == (112, 108, 28), "Acquisition counts")
    print(f"Earlier B vs fixed B: {changed} changed inputs, {observations} changed observations")


def main():
    runs, raw = load_pairs()
    check_acquisition(raw)
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
    require(len(set(reader.fieldnames)) == 45, "Wrong schema")
    by_group = defaultdict(Counter)
    gains = defaultdict(Counter)
    sites = defaultdict(set)
    site_inputs = {}
    totals = Counter()
    for row in reader:
        model, batch, dtype = row["model"], int(row["batch"]), row["dtype"]
        key = (model, dtype)
        require(key in EXPECTED_ROWS and 0 <= batch < 40, "Unexpected stratum")
        require(int(row["id"]) == totals[model], "Missing or reordered case")
        totals[model] += 1
        site = (model, batch, row["layer"], dtype)
        fp = (row["inputs"], row["forward"])
        require(site_inputs.setdefault(site, fp) == fp, "Site input or forward output changed")
        truth = row["truth"]
        require(truth in POLICIES and truth not in sites[site], "Invalid or duplicate state")
        sites[site].add(truth)
        for prefix in ("", "p_"):
            require(row[prefix + "repeat"] == "1", "Repeat check failed")
            require(row[prefix + "auto"] == ("1" if truth == "wide" else ""),
                    "Autograd check failed or unexpected")
            totals["repeat"] += 1
            totals["auto"] += int(truth == "wide")
        initial, trigger, final = decide(row)
        before = int(initial != truth)
        after = int(final != truth)
        delta = before - after
        gains[model][batch] += delta
        by_group[key].update(n=1, single_miss=before, extra=int(trigger), adaptive_miss=after,
                             abstain=int(final == "abstain"), gain=int(delta > 0),
                             loss=int(delta < 0))

    require(len(sites) == 3840 and all(len(states) == 4 for states in sites.values()),
            "Incomplete four-state comparisons")
    require((totals["repeat"], totals["auto"]) == (30720, 7680), "QC coverage")
    print("Table 10 per GPU: model dtype n single_miss triggered adaptive_miss")
    result = Counter()
    for key, expected in EXPECTED_ROWS.items():
        group = by_group[key]
        values = tuple(group[k] for k in ("n", "single_miss", "extra", "adaptive_miss"))
        require(values == expected, f"Wrong counts for {key}: {values}")
        result.update(group)
        print(*key, *values)
    print("Total", result["n"], result["single_miss"], result["extra"], result["adaptive_miss"])
    for run in runs.values():
        summary = {k: result[k] for k in ("n", "single_miss", "extra", "adaptive_miss", "abstain")}
        require(dict(summary, repeat_fail=0, auto_fail=0) == run["summary"], "Run summary")
    wrong = result["adaptive_miss"] - result["abstain"]
    require((result["gain"], result["loss"], wrong, result["abstain"]) == (59, 3, 28, 4),
            "Mismatch in paired counts")
    print(f"Gain {result['gain']}, loss {result['loss']}, wrong {wrong}, abstain {result['abstain']}")
    for model, expected in EXPECTED_SIGNS.items():
        signs, p = sign_test(gains[model].values())
        require(signs == expected, f"Wrong image counts for {model}")
        adjusted = min(1.0, 2 * p)
        print(f"{model}: gain/loss/tie {signs}, p={p:.9g}, Bonferroni={adjusted:.9g}")
    print("PASS: 15,360 paired rows, 45 fields. The 384 smoke cases are a subset.")


if __name__ == "__main__":
    main()
