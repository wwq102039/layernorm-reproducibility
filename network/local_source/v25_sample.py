"""Freeze D inputs on CPU before running any inference. Never replace an existing panel."""
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import io
from pathlib import PurePosixPath
import tarfile

import numpy as np
from PIL import Image
import torch
import torchvision as tv

from opbench.engine import fingerprint as fp
from opbench.storage import ROOT, EXPERIMENTS as EXP, new_dir, seal, sha, write_json, check_integrity
from maxvit_blind_report import require, read, pinned, csv_bytes
import v20_design as a
from v20_design import d
from v20_collect import IMAGE as C_PIN

PLAN = "v25_D整网方案_20261229.md"
PIN = "c7c1f64fc3bc82186375c9099b4f339b9bc0c5b6d1df78d7be79cd2d649ceea3"
SAMPLE = "v25_D图像_01"
PRIOR = {**a.PRIOR, a.SAMPLE: C_PIN}
PREFIX = "v25/D/122929/"


def rank(path):
    return hashlib.sha256((PREFIX + path).encode("utf8")).hexdigest()


def prior_rows():
    a.check()
    old = a.old()
    cm = pinned(a.SAMPLE, C_PIN, ["manifest.json", "images.csv"])
    require(cm["plan"] == a.PIN and cm["prior"] == a.PRIOR, "C ancestry")
    old.extend(read(a.SAMPLE, "images"))
    require(len(old) == 588 and all(len({r[k] for r in old}) == 588 for k in d.KEYS), "prior")
    return old, cm


def freeze():
    require(not (EXP / SAMPLE).exists(), "existing D panel")
    require(sha(EXP / PLAN) == PIN, "D plan changed")
    code = sha(ROOT / "v25_sample.py")
    old, cm = prior_rows()
    seen = {k: {r[k] for r in old} for k in d.KEYS}
    require(sha(d.DATA) == d.DATA_SHA == cm["archive"], "input archive")
    weights = [tv.models.ViT_B_16_Weights.IMAGENET1K_V1, tv.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1]
    transforms = [w.transforms() for w in weights]
    require(list(map(repr, transforms)) == cm["transforms"], "preprocessing")
    require(str(torch.__version__) == cm["torch"] and str(tv.__version__) == cm["torchvision"], "runtime")
    for model, w in zip(a.MODELS, weights, strict=True):
        path, digest = a.WEIGHTS[model]
        require(sha(path) == digest == cm["weights"][model], "checkpoint")
        require({key: w.meta["categories"].index(v[0]) for key, v in
                 tv.datasets.Imagenette._WNID_TO_CLASS.items()} == d.WNIDS, "labels")
    blobs, groups = {}, defaultdict(list)
    with tarfile.open(d.DATA, "r|gz") as arc:
        for member in arc:
            path = PurePosixPath(member.name)
            if (member.isfile() and len(path.parts) == 4 and path.parts[:2] == ("imagenette2-320", "val")
                    and path.suffix.lower() == ".jpeg" and not path.name.startswith(".")):
                require(member.name not in blobs and path.parts[2] in d.WNIDS, "path")
                groups[path.parts[2]].append(member.name)
                blobs[member.name] = arc.extractfile(member).read()
    require(len(blobs) == 3925 and groups.keys() == d.WNIDS.keys(), "inventory")
    streams = {k: iter(sorted(v, key=rank)) for k, v in groups.items()}
    imgs, rows, skipped, reasons = [], [], [], []
    for rnd in range(10):
        for j, key in enumerate(sorted(streams)):
            for path in streams[key]:
                data = blobs[path]
                with Image.open(io.BytesIO(data)) as im:
                    rgb = im.convert("RGB")
                x = transforms[rnd % 2](rgb)
                require(x.device.type == "cpu" and x.dtype == torch.float32 and
                        x.shape == (3, 224, 224) and bool(torch.isfinite(x).all()), "image")
                row = dict(i=len(rows), model=a.MODELS[rnd % 2], batch=10*(rnd//2)+j,
                           wnid=key, label=d.WNIDS[key], path=path, rank=rank(path),
                           file_sha=hashlib.sha256(data).hexdigest(),
                           rgb_sha=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest(),
                           tensor=fp(x))
                matches = [k for k in seen if row[k] in seen[k]]
                if matches:
                    skipped.append(path)
                    reasons.append(matches)
                    continue
                for k in seen:
                    seen[k].add(row[k])
                imgs.append(x)
                rows.append(row)
                break
            else:
                raise ValueError(f"No qualifying image for {key}")
    require(len(rows) == 100 and all(len(s) == 688 for s in seen.values()), "sample")
    require(Counter((r["model"], r["wnid"]) for r in rows)
            == {(m, key): 5 for m in a.MODELS for key in d.WNIDS}, "class counts")
    require(all([r["batch"] for r in rows if r["model"] == m] == list(range(50))
                for m in a.MODELS), "batch indices")
    require(sha(EXP / PLAN) == PIN and code == sha(ROOT / "v25_sample.py"), "freeze changed")
    dest = new_dir(EXP, SAMPLE, "sample")
    np.savez(dest / "inputs.npz", x=torch.stack(imgs).numpy(), y=np.array([r["label"] for r in rows], np.int64))
    (dest / "images.csv").write_bytes(csv_bytes(rows))
    write_json(dest / "manifest.json", dict(
        plan=PIN, prior=PRIOR, prior_count=len(old), weights={m: digest for m, (_, digest) in a.WEIGHTS.items()},
        inventory=len(blobs), sources=[w.url for w in weights], transforms=list(map(repr, transforms)),
        archive=d.DATA_SHA, skipped=skipped, skipped_keys=reasons, torch=str(torch.__version__),
        torchvision=str(tv.__version__), code=code, design=sha(ROOT / "v20_design.py"),
        dependencies={name: sha(ROOT / name) for name in (
            "v14_design.py", "v18_design.py", "v20_design.py", "v20_collect.py",
            "maxvit_blind_report.py", "opbench/engine.py", "opbench/storage.py")},
        prefix=PREFIX, images=len(rows), seed=122929, model_counts=dict(Counter(r["model"] for r in rows)),
        frozen=datetime.now().astimezone().isoformat()))
    seal(dest)
    require(check_integrity(dest)[1] == {"images.csv", "inputs.npz", "manifest.json"}, "archive files")
    with np.load(dest / "inputs.npz", allow_pickle=False) as f:
        X, Y = f["x"], f["y"]
    loaded = read(SAMPLE, "images")
    require(len(loaded) == len(X) == len(Y) == 100 and
            all(int(r["i"]) == i and r["tensor"] == fp(torch.from_numpy(X[i]))
                and int(r["label"]) == Y[i] for i, r in enumerate(loaded)), "round trip")
    print(dest.name, sha(dest / "SHA256SUMS.txt"), len(rows), len(skipped))


if __name__ == "__main__":
    torch.set_num_threads(1)
    freeze()
