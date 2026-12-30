"""Offline D-panel analysis on paired whole-network records (Python 3.10+, NumPy).

Run v25_verify.py first to replay score decisions independently. This program
uses the recorded decisions and reproduces the image-based analysis without
GPU, model weights, image files, or any files outside the input directory.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import NormalDist

import numpy as np


SIZES = {"ViT": 25, "ConvNeXt": 23}
FORMATS = ("fp16", "bf16")
ARMS = ("clean", "first", "middle", "last", "rotate")
METHODS = {
    "tolerance": "固定容差", "dx": "仅输入", "joint": "单次联合",
    "tie_probe": "仅联合并列补测", "adaptive": "按需补测", "conflict": "扩展补测",
    "pair": "已知两版本",
}
SEED = 122929
REPS = 10000


def require(condition, detail):
    if not condition:
        raise ValueError(str(detail))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes(path):
    return {name: digest(path / name) for name in ("net.csv", "layers.csv")}


def rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        names = reader.fieldnames or []
        require(len(set(names)) == len(names) and set(required) <= set(names), path.name)
        for i, row in enumerate(reader, 2):
            require(None not in row and None not in row.values(), (path.name, i))
            yield row


def plan():
    for model, n in SIZES.items():
        fixed = [0, n // 2, n - 1]
        varying = [i for i in range(n) if i not in fixed]
        for image in range(50):
            for fmt in FORMATS:
                for arm, target in zip(ARMS, [-1, *fixed, varying[image % len(varying)]], strict=True):
                    yield model, image, fmt, arm, target


def read_data(folder):
    keys = ("model", "image", "dtype", "arm", "target")
    design = dict.fromkeys(plan())

    def identity(row):
        key = row["model"], int(row["image"]), row["dtype"], row["arm"], int(row["target"])
        require(key in design, ("unplanned", key))
        return key

    nets, layers, names = {}, defaultdict(dict), defaultdict(dict)
    for row in rows(folder / "net.csv", (*keys, "logits", "loss", "image_grad")):
        k = identity(row)
        require(k not in nets and math.isfinite(float(row["loss"])), ("net", k))
        require(all(re.fullmatch("[0-9a-f]{64}", row[j]) for j in ("logits", "image_grad")), k)
        nets[k] = row
    require(nets.keys() == design.keys(), ("incomplete network", len(nets)))
    fields = (*keys, "layer", "name", *METHODS, "ask", "extra")
    for row in rows(folder / "layers.csv", fields):
        k = identity(row)
        idx = int(row["layer"])
        require(0 <= idx < SIZES[k[0]] and idx not in layers[k], ("layer", k, idx))
        require(row["name"] and names[k[0]].setdefault(idx, row["name"]) == row["name"], k)
        require(all(row[m] in ("wide", "low", "R", "M", "abstain") for m in METHODS), k)
        require(row["pair"] in ("wide", "low", "abstain") and row["tolerance"] in ("wide", "low"), k)
        ask = row["joint"] == "abstain" or row["dx"] != row["joint"]
        require(row["ask"] == str(int(ask)) and row["extra"] in ("0", "1"), k)
        extra = int(row["extra"])
        require(not (ask and extra), k)
        require(row["adaptive"] == (row["conflict"] if ask else row["joint"]), k)
        require(extra or row["adaptive"] == row["conflict"], k)
        require(row["tie_probe"] == (row["adaptive"] if row["joint"] == "abstain" else row["joint"]), k)
        layers[k][idx] = row
    for model, n in SIZES.items():
        require(len(set(names[model].values())) == n, ("name mapping", model))
    require(all(len(layers[k]) == SIZES[k[0]] for k in design), "incomplete layers")
    return design, nets, layers


def make_cases(design, nets, layers):
    cases, comparisons = [], []
    for key in design:
        model, image, fmt, arm, target = key
        cur = layers[key]
        tag = dict(model=model, image=image, dtype=fmt, arm=arm, target=target,
                   name=cur[target]["name"] if target >= 0 else "")
        if target >= 0:
            a, b = nets[model, image, fmt, "clean", -1], nets[key]
            comparisons.append(dict(**tag, same_logits=int(a["logits"] == b["logits"]),
                                    same_loss=int(float(a["loss"]) == float(b["loss"])),
                                    changed_image_grad=int(a["image_grad"] != b["image_grad"])))
        probes = sum(int(v["ask"]) for v in cur.values())
        costs = {"adaptive": probes, "conflict": probes + sum(int(v["extra"]) for v in cur.values()),
                 "tie_probe": sum(v["joint"] == "abstain" for v in cur.values())}
        for method in METHODS:
            flagged = sorted(i for i, v in cur.items() if v[method] in ("R", "M", "low"))
            abstain = sorted(i for i, v in cur.items() if v[method] == "abstain")
            success = not abstain and flagged == ([] if target < 0 else [target])
            exact = "" if method == "tolerance" else int(success and
                         (target < 0 or cur[target][method] == "low"))
            cases.append(dict(**tag, method=method, layers=len(cur), success=int(success), exact=exact,
                              target_not_flagged=int(target >= 0 and target not in flagged),
                              non_target_alarm=int(any(i != target for i in flagged)),
                              abstained=int(bool(abstain)), additional_calls=costs.get(method, 0),
                              alarms=" ".join(map(str, flagged)), abstain_layers=" ".join(map(str, abstain))))
    return cases, comparisons


def groups(records, *keys):
    result = defaultdict(list)
    for row in records:
        result[tuple(row[k] for k in keys)].append(row)
    return result


def summary(records):
    method = records[0]["method"]
    clean = [r for r in records if r["target"] < 0]
    roll = [r for r in records if r["target"] >= 0]
    dual = [v for v in groups(roll, "model", "image", "target").values() if len(v) == 2]
    return dict(method=method, runs=len(records), layers=sum(r["layers"] for r in records),
                clean=len(clean), clean_pass=sum(r["success"] for r in clean),
                clean_false_alarm=sum(r["non_target_alarm"] for r in clean),
                clean_abstain=sum(r["abstained"] for r in clean),
                rollback=len(roll), located=sum(r["success"] for r in roll),
                located_and_exact="" if method == "tolerance" else sum(r["exact"] for r in roll),
                target_not_flagged=sum(r["target_not_flagged"] for r in roll),
                non_target_alarm=sum(r["non_target_alarm"] for r in roll),
                rollback_abstain=sum(r["abstained"] for r in roll),
                paired=len(dual), both_formats_located=sum(all(r["success"] for r in pair) for pair in dual),
                additional_calls=sum(r["additional_calls"] for r in records))


def breakdown(cases):
    out = []
    for model in (*SIZES, "all"):
        part = [r for r in cases if model in ("all", r["model"])]
        for fmt in (*FORMATS, "all"):
            fmt_rows = [r for r in part if fmt in ("all", r["dtype"])]
            for arm in (*ARMS, "fixed", "all"):
                sub = [r for r in fmt_rows if arm in ("all", r["arm"])
                       or (arm == "fixed" and r["arm"] in ARMS[1:4])]
                for records in groups(sub, "method").values():
                    out.append(dict(model=model, dtype=fmt, arm=arm, **summary(records)))
    return out


def wilson(k, n):
    z = NormalDist().inv_cdf(.975)
    p, zz = k / n, z * z
    c = (p + zz / (2*n)) / (1 + zz/n)
    d = z * math.sqrt(p*(1-p)/n + zz/(4*n*n)) / (1 + zz/n)
    return (0.0 if k == 0 else 100*(c-d), 100.0 if k == n else 100*(c+d))


def image_analysis(cases):
    images = []
    for (model, image, method), rs in groups(cases, "model", "image", "method").items():
        stats = summary(rs)
        require((stats["clean"], stats["rollback"], stats["paired"]) == (2, 8, 4), "pairing")
        images.append(dict(model=model, image=image, **stats,
                           clean_all=int(stats["clean_pass"] == 2), rollback_all=int(stats["located"] == 8),
                           image_all=int(stats["clean_pass"] == 2 and stats["located"] == 8)))
    intervals = []
    for (model, method), rs in groups(images, "model", "method").items():
        for metric in ("image_all", "clean_all", "rollback_all"):
            k, n = sum(r[metric] for r in rs), len(rs)
            low, high = wilson(k, n)
            intervals.append(dict(model=model, method=method, metric=metric, passed=k, images=n,
                                  pct=100*k/n, lo_pct=low, hi_pct=high))
    return images, intervals


def primary_comparison(cases):
    rng = np.random.default_rng(SEED)
    paired = groups([r for r in cases if r["method"] in ("adaptive", "joint") and r["target"] >= 0],
                    "model", "image", "dtype", "arm")
    changes, bootstrap, results = {}, {}, []
    for model in SIZES:
        matrix = []
        for i in range(50):
            seq = []
            for fmt in FORMATS:
                for arm in ARMS[1:]:
                    vals = {r["method"]: r["success"] for r in paired[model, i, fmt, arm]}
                    seq.append(vals["adaptive"] - vals["joint"])
            matrix.append(seq)
        changes[model] = np.asarray(matrix, dtype=np.int64)
        indices = rng.integers(0, 50, size=(REPS, 50))
        bootstrap[model] = changes[model].sum(axis=1)[indices].sum(axis=1)
    changes["all"] = np.concatenate(list(changes.values()), axis=0)
    bootstrap["all"] = bootstrap["ViT"] + bootstrap["ConvNeXt"]
    for model, a in changes.items():
        n, d = a.size, int(a.sum())
        lo, hi = np.percentile(100.0 * bootstrap[model] / n, [2.5, 97.5])
        image_delta = a.sum(axis=1)
        leave_one = 100 * (d - image_delta) / (n - a.shape[1])
        results.append(dict(model=model, rollback=n, images=len(a), recovered=int((a == 1).sum()),
                            lost=int((a == -1).sum()), net=d, delta_pp=100*d/n,
                            lo_pp=float(lo), hi_pp=float(hi), improved=int((image_delta > 0).sum()),
                            tied=int((image_delta == 0).sum()), worsened=int((image_delta < 0).sum()),
                            leave_one_min_pp=float(leave_one.min()), leave_one_max_pp=float(leave_one.max())))
    return results


def count_network(rows):
    return dict(rollback=len(rows), **{k: sum(r[k] for r in rows)
                for k in ("same_logits", "same_loss", "changed_image_grad")})


def report(overall, paired, wilsons, network):
    lines = [
        "# D 组整网回退统计",
        "",
        "ViT-B/16、ConvNeXt-Tiny 各 50 张图像。每张图像在 FP16 和 BF16 下分别运行全修复对照及四个单层回退配置。各方法共享同一批 1,000 次整网运行的 24,000 份局部观测。",
        "",
        "## 各方法的定位和全修复表现",
        "",
        "| 方法 | 全修复通过 /200 | 全修复误报 | 全修复弃权 | 唯一定位 /800 | 定位且版本正确 /800 | 双格式均定位 /400 | 追加局部反向 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m, s in overall.items():
        version = s["located_and_exact"] if m != "tolerance" else "—"
        lines.append(f'| {METHODS[m]} | {s["clean_pass"]} | {s["clean_false_alarm"]} | {s["clean_abstain"]} | '
                     f'{s["located"]} | {version} | {s["both_formats_located"]} | {s["additional_calls"]} |')
    lines += [
        "",
        "定位要求仅目标层告警且所有层均作答，精确版本另要求目标判为 low。固定容差只报告是否超限。双格式按同图同层配对。追加次数含全修复和回退，不代表耗时。规则共享补测结果，不能把不同方法的调用数相加。",
        "",
        "## 回退失败原因",
        "",
        "| 方法 | 漏报目标 | 非目标告警 | 至少一层弃权 |",
        "|---|---:|---:|---:|",
    ]
    for m, s in overall.items():
        lines.append(f'| {METHODS[m]} | {s["target_not_flagged"]} | {s["non_target_alarm"]} | {s["rollback_abstain"]} |')
    lines += [
        "",
        "漏报包含目标层弃权。一次运行可同时出现多类错误，全修复误报与弃权也可能重叠。",
        "",
        "## 按需补测与单次联合的配对比较",
        "",
        "| 模型 | 挽回 | 损失 | 净增 | 定位增量（百分点） | 95% 区间（百分点） | 改善、持平、退化图像数 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in paired:
        lines.append(f'| {s["model"]} | {s["recovered"]} | {s["lost"]} | {s["net"]} | {s["delta_pp"]:.3f} | '
                     f'[{s["lo_pp"]:.3f}, {s["hi_pp"]:.3f}] | {s["improved"]}、{s["tied"]}、{s["worsened"]} |')
    lines += [
        "",
        "按模型独立重抽图像，保留图内全部 8 次回退的配对结果。采用 NumPy default_rng(122929)，按 ViT、ConvNeXt 顺序各重抽 10,000 次，合并两模型每次重抽的净增后除以 800。区间取第 2.5 和 97.5 百分位。若重抽区间退化，不能由此认定两法总体等效。paired.csv 另列逐次删去一张图后，剩余回退定位率差的范围，供探索性敏感性检查。",
        "",
        "## 整图全部通过",
        "",
        "每张图像的两次全修复、八次回退都满足条件才算通过。以下为每个模型各 50 张图像的通过张数和 Wilson 95% 区间（%）。",
        "",
        "| 方法 | ViT-B/16 | ConvNeXt-Tiny |",
        "|---|---:|---:|",
    ]
    for m in METHODS:
        cells = []
        for model in SIZES:
            s, = [r for r in wilsons if r["model"] == model and r["method"] == m and r["metric"] == "image_all"]
            cells.append(f'{s["passed"]}/50 [{s["lo_pct"]:.2f}, {s["hi_pct"]:.2f}]')
        lines.append("| " + " | ".join([METHODS[m], *cells]) + " |")
    lines += [
        "",
        "## 整网对照",
        "",
        f'800 次回退与同图同格式的全修复运行比较，分类输出指纹相同 {network["same_logits"]} 次，'
        f'交叉熵数值相同 {network["same_loss"]} 次，输入梯度指纹改变 {network["changed_image_grad"]} 次。',
        "",
        "## 复算文件",
        "",
        "- methods.csv 汇总方法，cases.csv 保留每次运行的告警和弃权层，images.csv 按模型内图像编号汇总。",
        "- by_group.csv 按模型、格式和配置拆分。fixed 为首、中、末三处合计，rotate 为其余轮换层。all 行与子组重叠。单一格式的 paired 列为 0，表示未在该子组内配对。",
        "- by_target.csv 保留每个实际回退位置的计数。各位置出现次数不等。network.csv 记录回退相对全修复的输出、损失和梯度对照。",
        "- wilson.csv 的 image_all 要求整图通过，clean_all 仅要求两次全修复通过，rollback_all 仅要求八次回退均定位。输入文件及脚本摘要见 summary.json。",
        "",
        "本组只覆盖两个模型、两种格式、一次公开补丁的两个版本。统计由逐层决策和整网记录计算，未合并历史图像或局部拼接案例。",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), "choose a new --out directory")
    before = source_hashes(args.data)
    design, nets, layers = read_data(args.data)
    cases, comparisons = make_cases(design, nets, layers)
    overall = {method: summary(rs) for (method,), rs in groups(cases, "method").items()}
    images, intervals = image_analysis(cases)
    paired = primary_comparison(cases)
    network = count_network(comparisons)
    targets = [dict(model=m, target=t, arm=a, name=name, **summary(rs))
               for (m, t, a, name, method), rs in groups(
                   [r for r in cases if r["target"] >= 0], "model", "target", "arm", "name", "method").items()]
    require(len(targets) == sum(SIZES.values()) * len(METHODS), "target coverage")
    require(len(cases) == 7000 and len(images) == 700 and len(comparisons) == 800, "design counts")
    for s in overall.values():
        require((s["layers"], s["clean"], s["rollback"], s["paired"]) == (24000, 200, 800, 400), "counts")
    require(paired[-1]["net"] == overall["adaptive"]["located"] - overall["joint"]["located"], "pairing")
    tables = dict(methods=list(overall.values()), by_group=breakdown(cases), by_target=targets, cases=cases,
                  network=comparisons, images=images, wilson=intervals, paired=paired)
    meta = dict(sha256=before, script=digest(Path(__file__)), seed=SEED, bootstrap=REPS,
                numpy=np.__version__, methods=METHODS, overall=overall, primary={r["model"]: r for r in paired},
                compared_to_clean=network)
    brief = report(overall, paired, intervals, network)
    require(before == source_hashes(args.data), "raw records changed")
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    for key, table in tables.items():
        with (out / (key + ".csv")).open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    (out / "summary.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
    (out / "report.md").write_text(brief, encoding="utf8", newline="\n")
    entries = [f"{digest(f)}  {f.name}\n" for f in sorted(out.iterdir()) if f.is_file()]
    (out / "SHA256SUMS.txt").write_text("".join(entries), encoding="utf8", newline="\n")
    print("PASS: D panel metrics written.", out)


if __name__ == "__main__":
    main()
