"""Independent standard-library replay of the D panel from archived scores.

Run python -B v25_verify.py --data DIRECTORY containing net.csv and layers.csv.
This does not load Torch, models or images. A successful check establishes
consistency of the records and their aggregation, not hardware provenance.
"""
import argparse
import csv
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re


def convnext_layers():
    names = ["features.0.1"]
    for stage, count in enumerate((3, 3, 9, 3)):
        if stage:
            names.append(f"features.{2 * stage}.0")
        names.extend(f"features.{2 * stage + 1}.{j}.block.2" for j in range(count))
    return names + ["classifier.0"]


LAYERS = {
    "ViT": [f"encoder.layers.encoder_layer_{i}.ln_{j}"
            for i in range(12) for j in (1, 2)] + ["encoder.ln"],
    "ConvNeXt": convnext_layers(),
}
SHAPES = {
    "ViT": [(197, 768)] * 25,
    "ConvNeXt": ([(3136, 96)] * 5 + [(784, 192)] * 4 + [(196, 384)] * 10 +
                 [(49, 768)] * 3 + [(1, 768)]),
}
POLICIES = ("wide", "R", "M", "low")
METHODS = ("dx", "joint", "pair", "adaptive", "conflict", "tie_probe", "tolerance")
TIE = "abstain"
KEYS = ("model", "image", "dtype", "arm")
NET_FIELDS = (*KEYS, "target", "loss", "logits", "image_grad",
              "grad_changed_words", "grad_clean_l2", "grad_delta_l2", "logits_changed_words")
SCORE_FIELDS = tuple(f"{arm}_{k}" for arm in ("d", "s", "p") for k in POLICIES)
LAYER_FIELDS = (*KEYS, "target", "layer", "name", *METHODS, "ask", "extra",
                "gain", "ratio", "calls", "saved", "bias_residual", "rows", "width", *SCORE_FIELDS)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_table(path, fields):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        names = rows.fieldnames or []
        missing = set(fields) - set(names)
        require(not missing, f"{path.name}: missing fields {sorted(missing)}")
        require(len(set(names)) == len(names), f"{path.name}: duplicate columns")
        for row in rows:
            require(None not in row and None not in row.values(),
                    f"{path.name} line {rows.line_num}: bad row length")
            yield row


def design():
    runs = {}
    for model, names in LAYERS.items():
        n = len(names)
        fixed = {"clean": -1, "first": 0, "middle": n // 2, "last": n - 1}
        other = [i for i in range(n) if i not in fixed.values()]
        for i in range(50):
            targets = {**fixed, "rotate": other[i % len(other)]}
            for dtype in ("fp16", "bf16"):
                for arm, target in targets.items():
                    runs[model, str(i), dtype, arm] = target
    return runs


def key_for(row, expected):
    key = tuple(row[k] for k in KEYS)
    require(key in expected, f"unexpected run {key}")
    require(row["target"] == str(expected[key]), f"bad target for {key}")
    return key


def number(s):
    value = float(s)
    require(math.isfinite(value) and value >= 0, f"invalid measurement {s!r}")
    return value


def pick(scores):
    best = min(scores.values())
    winners = [k for k in scores if scores[k] == best]
    return winners[0] if len(winners) == 1 else TIE


def replay(row):
    """Use exact comparisons of the round-tripped binary64 scores."""
    inputs = {k: number(row["d_" + k]) for k in POLICIES}
    joint = {k: number(row["s_" + k]) for k in POLICIES}
    require(all(inputs[k] <= joint[k] for k in POLICIES), "joint score below input score")
    dx, one = pick(inputs), pick(joint)
    gain = pick({k: joint[k] - inputs[k] for k in POLICIES})
    ask = TIE in (dx, one) or dx != one
    extra = not ask and gain != TIE and gain != one
    probe = ask or extra
    if probe:
        two = pick({k: number(row["p_" + k]) for k in POLICIES})
    else:
        require(all(row["p_" + k] == "" for k in POLICIES), "unexpected probe scores")
        two = None
    actual = dict(
        dx=dx, joint=one, gain=gain,
        pair=pick({k: joint[k] for k in ("wide", "low")}),
        adaptive=two if ask else one,
        conflict=two if probe else one,
        tie_probe=two if one == TIE else one,
        tolerance="low" if number(row["ratio"]) > 1.0 else "wide",
        ask=str(int(ask)), extra=str(int(extra)), calls=str(1 + int(probe)),
    )
    for name, value in actual.items():
        require(row[name] == value, f"{name} recorded {row[name]!r}, expected {value!r}")
    return actual


def checked_net(rows, expected):
    net = {}
    diagnostics = {}
    for i, row in enumerate(rows, 2):
        try:
            key = key_for(row, expected)
            require(key not in net, f"duplicate run {key}")
            for name in ("logits", "image_grad"):
                require(re.fullmatch("[0-9a-f]{64}", row[name]), f"invalid {name} fingerprint")
            net[key] = (row["logits"], number(row["loss"]), row["image_grad"])
            glogits, gwords = int(row["logits_changed_words"]), int(row["grad_changed_words"])
            require(0 <= glogits <= 1000 and 0 <= gwords <= 3 * 224 * 224, "invalid changed count")
            diagnostics[key] = (glogits, gwords, number(row["grad_clean_l2"]), number(row["grad_delta_l2"]))
        except (KeyError, ValueError) as exc:
            raise ValueError(f"net.csv record {i}: {exc}") from exc
    require(net.keys() == expected.keys(), f"incomplete net.csv ({len(net)} runs)")
    for key, (logits, words, norm, delta) in diagnostics.items():
        base_key = key[:3] + ("clean",)
        require((logits > 0) == (net[key][0] != net[base_key][0]), f"logit count vs hash: {key}")
        require((words > 0) == (net[key][2] != net[base_key][2]), f"gradient count vs hash: {key}")
        require(norm == diagnostics[base_key][2], f"clean gradient norm changed: {key}")
        # Different signed-zero encodings can change a word at zero L2 distance.
        require(words or delta == 0, f"nonzero delta despite identical gradient words: {key}")
    return net


def checked_layers(rows, expected):
    layers = {key: {} for key in expected}
    counts = Counter()
    for i, row in enumerate(rows, 2):
        try:
            key = key_for(row, expected)
            layer = int(row["layer"])
            names = LAYERS[key[0]]
            require(0 <= layer < len(names) and names[layer] == row["name"], "bad layer name/index")
            require(layer not in layers[key], "duplicate layer")
            require((int(row["rows"]), int(row["width"])) == SHAPES[key[0]][layer], "layer shape")
            rounded = {"fp16": "float16", "bf16": "bfloat16"}[key[2]]
            stored = rounded if layer == expected[key] else "float32"
            require(row["saved"] == stored, f"saved precision mismatch for {key} layer {layer}")
            number(row["bias_residual"])
            results = replay(row)
            layers[key][layer] = results
            counts["rows"] += 1
            for field in ("ask", "extra", "calls"):
                counts[field] += int(results[field])
            counts["tie_probe"] += results["joint"] == TIE
        except (KeyError, ValueError) as exc:
            raise ValueError(f"layers.csv record {i}: {exc}") from exc
    for key, by_index in layers.items():
        require(len(by_index) == len(LAYERS[key[0]]), f"missing layer(s) for {key}")
    require(counts["rows"] == 24000, "layer coverage")
    require(counts["calls"] == counts["rows"] + counts["ask"] + counts["extra"], "call count")
    return layers, counts


def summarise(expected, net, layers, counts):
    comparisons = Counter()
    for key, target in expected.items():
        if target == -1:
            continue
        base = net[key[:3] + ("clean",)]
        comparisons["same_logits"] += net[key][0] == base[0]
        comparisons["same_loss"] += net[key][1] == base[1]
        comparisons["changed_image_grad"] += net[key][2] != base[2]
    methods = {}
    for method in METHODS:
        stats = Counter()
        paired = Counter()
        for key, target in expected.items():
            decisions = {idx: result[method] for idx, result in layers[key].items()}
            alarms = {idx for idx, label in decisions.items() if label in ("R", "M", "low")}
            abstained = TIE in decisions.values()
            if target == -1:
                stats["clean_pass"] += not alarms and not abstained
                stats["clean_false_alarm"] += bool(alarms)
                stats["clean_abstain"] += abstained
            else:
                success = alarms == {target} and not abstained
                stats["located"] += success
                stats["target_not_flagged"] += target not in alarms
                stats["non_target_alarm"] += bool(alarms - {target})
                stats["rollback_abstain"] += abstained
                if method != "tolerance":
                    stats["located_and_exact"] += success and decisions[target] == "low"
                paired[key[0], key[1], target] += success
        require(len(paired) == 400, "incomplete format pairing")
        stats["both_formats_located"] = sum(n == 2 for n in paired.values())
        stats["additional_calls"] = {
            "adaptive": counts["ask"], "conflict": counts["ask"] + counts["extra"],
            "tie_probe": counts["tie_probe"],
        }.get(method, 0)
        methods[method] = dict(stats)
    return dict(
        status="PASS", images=100, runs=len(net), layers=counts["rows"],
        denominators=dict(clean=200, rollback=800, paired=400),
        calls=dict(first=counts["rows"], adaptive_probes=counts["ask"],
                   additional_conflict_probes=counts["extra"], total=counts["calls"]),
        compared_to_clean=dict(comparisons), methods=methods,
        note="Error categories may overlap. PASS refers to replay and coverage checks only.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    files = {"net.csv": NET_FIELDS, "layers.csv": LAYER_FIELDS}

    def digests():
        return {n: hashlib.sha256((args.data / n).read_bytes()).hexdigest() for n in files}

    before = digests()
    expected = design()
    net = checked_net(read_table(args.data / "net.csv", NET_FIELDS), expected)
    layers, counts = checked_layers(read_table(args.data / "layers.csv", LAYER_FIELDS), expected)
    summary = summarise(expected, net, layers, counts)
    require(before == digests(), "input files changed during verification")
    summary["sha256"] = before
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
