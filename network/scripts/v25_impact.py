"""Post hoc gradient and error analysis from the two D-panel tables.

Python 3.10+, NumPy. Use v25_verify.py for independent decision replay.
This script reads the recorded decisions and FP64 norms only.
"""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import hashlib
import itertools
import json
import math

import numpy as np


MODELS = {"ViT": 25, "ConvNeXt": 23}
DTYPES = ("fp16", "bf16")
ARMS = ("first", "middle", "last", "rotate")
ALARMS = {"R", "M", "low"}
WORDS = 3 * 224 * 224


def check(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        check(len(reader.fieldnames) == len(set(reader.fieldnames)), path.name)
        for row in reader:
            check(None not in row and None not in row.values(), path.name)
            yield row


def key(r):
    return r["model"], int(r["image"]), r["dtype"], int(r["target"]), r["arm"]


def design():
    for m, n in MODELS.items():
        fixed = (0, n//2, n-1)
        rem = [i for i in range(n) if i not in fixed]
        for img, dt in itertools.product(range(50), DTYPES):
            yield m, img, dt, -1, "clean"
            for target, arm in zip((*fixed, rem[img % len(rem)]), ARMS, strict=True):
                yield m, img, dt, target, arm


def load(folder):
    expected = set(design())
    nets, labels = {}, defaultdict(dict)
    for r in rows(folder / "net.csv"):
        k = key(r)
        check(k in expected and k not in nets, k)
        nets[k] = r
    check(nets.keys() == expected, "net design")
    for r in rows(folder / "layers.csv"):
        k, i = key(r), int(r["layer"])
        check(k in expected and 0 <= i < MODELS[k[0]] and i not in labels[k], (k, i))
        check(r["adaptive"] in ALARMS | {"abstain", "wide"}, (k, i))
        labels[k][i] = r["adaptive"]
    check(all(len(labels[k]) == MODELS[k[0]] for k in expected), "layer design")
    return nets, labels


def case(k, nets, labels):
    m, i, dt, target, arm = k
    base = (m, i, dt, -1, "clean")
    n, clean = nets[k], nets[base]
    z, c = labels[k], labels[base]
    norm = float(clean["grad_clean_l2"])
    delta, words = float(n["grad_delta_l2"]), int(n["grad_changed_words"])
    check(float(clean["grad_delta_l2"]) == 0 and int(clean["grad_changed_words"]) == 0, base)
    check(norm == float(n["grad_clean_l2"]) and min(norm, delta) >= 0 and
          math.isfinite(norm) and math.isfinite(delta), k)
    check(0 <= words <= WORDS and (words > 0) == (n["image_grad"] != clean["image_grad"]), k)
    check(words > 0 or delta == 0, k)
    same_logits = n["logits"] == clean["logits"]
    check(same_logits == (int(n["logits_changed_words"]) == 0), k)
    alarms = sorted(j for j in z if j != target and z[j] in ALARMS)
    ties = sorted(j for j in z if j != target and z[j] == "abstain")
    repeat_alarm = [j for j in alarms if c[j] in ALARMS]
    repeat_tie = [j for j in ties if c[j] == "abstain"]
    exact_repeat = [j for j in sorted(alarms + ties) if z[j] == c[j]]
    success = z[target] in ALARMS and not alarms and not ties

    def encode(indices, source):
        return " ".join(f"{j}={source[j]}" for j in indices)

    return dict(model=m, image=i, dtype=dt, target=target, arm=arm, grad_delta_l2=delta,
                grad_clean_l2=norm, rel_l2_pct=100*delta/norm if norm else "",
                grad_changed_words=words, words_pct=100*words/WORDS,
                same_logits=int(same_logits), same_loss=int(float(n["loss"]) == float(clean["loss"])),
                zero_norm=int(norm == 0), numeric_change=int(delta > 0),
                word_change=int(words > 0), bits_only=int(delta == 0 and words > 0),
                located=int(success), target_label=z[target], target_missed=int(z[target] not in ALARMS),
                target_abstain=int(z[target] == "abstain"), non_target_alarm=int(bool(alarms)),
                non_target_abstain=int(bool(ties)), same_alarm=int(bool(repeat_alarm)),
                same_abstain=int(bool(repeat_tie)), same_issue=int(bool(repeat_alarm or repeat_tie)),
                same_label=int(bool(exact_repeat)), clean_pass=int(all(v == "wide" for v in c.values())),
                non_target_labels=encode(sorted(alarms + ties), z),
                clean_labels=encode(sorted(j for j in c if c[j] != "wide"), c),
                repeated_labels=encode(exact_repeat, z))


def stats(rs):
    result = dict(n=len(rs), images=len({(r["model"], r["image"]) for r in rs}))
    for field in ("rel_l2_pct", "grad_changed_words", "words_pct"):
        vals = [r[field] for r in rs if r[field] != ""]
        quant = np.percentile(vals, [0, 25, 50, 75, 100], method="linear") if vals else [""]*5
        for s, v in zip(("min", "q1", "median", "q3", "max"), quant, strict=True):
            result[field + "_" + s] = float(v) if vals else ""
    for f in ("zero_norm", "numeric_change", "word_change", "bits_only", "same_logits", "same_loss",
              "located", "target_missed", "target_abstain", "non_target_alarm", "non_target_abstain",
              "same_alarm", "same_abstain", "same_issue", "same_label"):
        result[f] = sum(r[f] for r in rs)
    result["failed"] = len(rs) - result["located"]
    for f in ("located", "same_issue", "same_label"):
        result["images_" + ("failed" if f == "located" else f)] = len(
            {(r["model"], r["image"]) for r in rs if r[f] == int(f != "located")})
    return result


def summarize(cases):
    groups, images = [], []
    for m, dt, arm in itertools.product(("all", *MODELS), ("all", *DTYPES), ("all", *ARMS)):
        part = [r for r in cases if m in ("all", r["model"]) and dt in ("all", r["dtype"])
                and arm in ("all", r["arm"])]
        groups.append(dict(model=m, dtype=dt, arm=arm, **stats(part)))
    for m, img in itertools.product(MODELS, range(50)):
        part = [r for r in cases if (r["model"], r["image"]) == (m, img)]
        check(len(part) == 8, (m, img))
        s = stats(part)
        images.append(dict(model=m, image=img, **{k: s[k] for k in (
            "n", "failed", "non_target_alarm", "non_target_abstain", "target_missed",
            "target_abstain", "same_alarm", "same_abstain", "same_issue", "same_label",
            "numeric_change", "rel_l2_pct_median")}))
    return groups, images


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    check(not args.out.exists(), "choose a fresh output directory")
    files = ("net.csv", "layers.csv")
    hashes = {f: sha(args.data/f) for f in files}
    nets, labels = load(args.data)
    cases = [case(k, nets, labels) for k in design() if k[3] >= 0]
    groups, images = summarize(cases)
    summary = groups[0]
    check(len(cases) == 800 and len(images) == 100, "counts")
    check(hashes == {f: sha(args.data/f) for f in files}, "input changed")
    doc = {
        "sha256": hashes, "code_sha256": sha(Path(__file__)), "numpy": np.__version__,
        "summary": summary, "notes": [
            "Post hoc. All counts use rollback runs except images_* (distinct model/image keys).",
            "Relative L2 in percent = 100 * norm(g_rollback - g_clean) / norm(g_clean). "
            "Zero denominators are left blank and excluded from percentiles. Linear interpolation.",
            "words_pct counts changed 16-bit words out of 150528. bits_only requires a changed "
            "word and zero numerical distance. Same logits means identical recorded fingerprints.",
            "Failure uses the adaptive rule. same_issue counts a non-target alarm or abstention "
            "also observed on that layer in the corresponding clean run (same image and precision). "
            "same_label additionally requires the identical predicted label. Categories can overlap.",
            "The clean run is shared across four comparisons. Co-occurrence does not establish cause.",
        ],
    }
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rs in (("impact", cases), ("groups", groups), ("images", images),
                     ("failures", [r for r in cases if not r["located"]])):
        with (args.out/(name + ".csv")).open("x", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list((rs or cases)[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rs)
    (args.out/"summary.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8", newline="\n")
    entries = [f"{sha(f)}  {f.name}\n" for f in sorted(args.out.iterdir())]
    (args.out/"SHA256SUMS.txt").write_text("".join(entries), encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
