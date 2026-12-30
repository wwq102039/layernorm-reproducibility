"""Check panel D against the early image indices and recompute its outcome tables."""
import csv, json, subprocess, sys
from pathlib import Path
from collections import Counter

HERE=Path(__file__).resolve().parent

def read(name):
    with (HERE/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def need(ok,why):
    if not ok:raise ValueError(why)

def main():
    d=read("data/sample/images.csv")
    panels=read("../early/panels.csv")+d
    need(len(d)==100 and len(panels)==300,"panel size")
    for column in ("file_digest","rgb_digest","transform_digest"):
        need(len(set(r[column] for r in panels))==300,column)
    need({(r["model"],int(r["image"])) for r in d}=={(m,i) for m in ("ViT","ConvNeXt") for i in range(50)},"D index")
    counts=Counter((r["model"],r["target"]) for r in d)
    need(len(counts)==20 and set(counts.values())=={5},"D class balance")
    bridge=read("data/bridge/net.csv")
    layers=read("data/bridge/layers.csv")
    names={(r["model"],r["layer"]):r["name"] for r in layers}
    orig=read("../patch/data/net.csv")
    def key(r,t):
        return r["model"],t,r["dtype"],r["loss"],r["logits"],r["image_grad"]
    need(len(bridge)==len(orig)==16 and len(layers)==384,"C bridge")
    need(Counter(key(r,r["target"]) for r in orig)==Counter(
        key(r,"" if r["target"]=="-1" else names[r["model"],r["target"]]) for r in bridge),"C bridge match")
    print("PASS: D sample distinct from A-C. Original C bridge matched.",flush=True)
    subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/"recheck.py")],check=True)

if __name__=="__main__":
    main()
