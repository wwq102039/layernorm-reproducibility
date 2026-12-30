"""Run directories are append-only. No pickle, network or device calls here."""
import csv
import hashlib
import json
import platform
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from . import VERSION


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT.parent / "实验"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    files = [ROOT / "run.py", *sorted((ROOT / "opbench").glob("*.py"))]
    return {f.relative_to(ROOT).as_posix(): sha(f) for f in files}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def new_dir(parent, name, kind):
    name = name or datetime.now().strftime("%Y%m%d_%H%M%S_%f_") + kind
    if not re.fullmatch(r"[A-Za-z0-9_\-\u4e00-\u9fff]{1,80}", name):
        raise ValueError("目录名只接受汉字、字母、数字、下划线和连字符，长度 1 至 80")
    out = parent / name
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError as e:
        raise ValueError(f"已存在 {out}，请另取名称以保留历史记录") from e
    return out


def metadata(run_id, device, cfg, profile):
    import torch
    name = platform.processor() or platform.machine()
    backend = {}
    if device.startswith("cuda"):
        name = torch.cuda.get_device_name(torch.device(device))
        backend["cuda"] = torch.version.cuda
    elif device.startswith("npu"):
        import torch_npu
        name = torch.npu.get_device_name(torch.device(device).index)
        backend["torch_npu"] = str(torch_npu.__version__)
    return {
        "version": VERSION, "run_id": run_id, "profile": profile,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "device": device, "hardware": name, "backend": backend,
        "python_version": platform.python_version(), "torch_version": str(torch.__version__),
        "platform": platform.platform(), "threads": torch.get_num_threads(),
        "seed": cfg["seed"], "repeats": cfg["repeats"], "config": cfg,
        "source_sha256": sources(),
    }


def save(out, manifest, rows):
    if not rows or len({r["case_id"] for r in rows}) != len(rows):
        raise ValueError("用例为空或 ID 重复")
    with (out / "cases.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (out / "results.jsonl").open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    manifest["count"] = len(rows)
    manifest["statuses"] = dict(Counter(r["status"] for r in rows))
    manifest["paired_count"] = sum(r["pair_valid"] is True for r in rows)
    manifest["paired_grad_review"] = sum(
        r["pair_valid"] is True and r["pair_y_equal"] is True and r["grad_ok"] is False
        for r in rows)
    manifest["completed_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    write_json(out / "manifest.json", manifest)


def seal(out):
    files = sorted(p for p in out.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt")
    content = "".join(f"{sha(p)}  {p.name}\n" for p in files)
    (out / "SHA256SUMS.txt").write_text(content, encoding="utf-8")


def check_integrity(path):
    path = Path(path)
    if not path.is_absolute() and path.parent == Path("."):
        path = EXPERIMENTS / path
    path = path.resolve()
    verified = set()
    for line in (path / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if not name or Path(name).name != name or name in verified or sha(path / name) != digest:
            raise ValueError(f"校验失败 {name}")
        verified.add(name)
    if not verified:
        raise ValueError("校验清单为空")
    return path, verified


def load(path):
    path, verified = check_integrity(path)
    if not {"cases.csv", "results.jsonl", "manifest.json", "report.html", "report.md"} <= verified:
        raise ValueError("不完整的实验清单")
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    rows = [json.loads(s) for s in (path / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    if (len(rows) != manifest["count"] or len({r["case_id"] for r in rows}) != len(rows)
            or Counter(r["status"] for r in rows) != manifest["statuses"]):
        raise ValueError("实验记录条数、ID 或状态与清单不符")
    return path, manifest, rows
