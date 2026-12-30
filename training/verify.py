"""Check the archived logits, convergence records and separate pilot results on CPU."""
from pathlib import Path
import csv, hashlib, json, math, subprocess, sys, tempfile
import numpy as np

ROOT=Path(__file__).resolve().parent
RAW=ROOT/"实验/v27_DeiT收敛_01"
CODE=ROOT/"框架"
PUB=ROOT/"结果"

def need(ok,why):
    if not ok:raise ValueError(why)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def close(x,y):
    if x==y:return True
    try:return math.isclose(float(x),float(y),rel_tol=1e-12,abs_tol=1e-12)
    except (TypeError,ValueError):return False

def check_dict(a,b):
    if isinstance(a,dict):
        need(a.keys()==b.keys(),"summary keys")
        for k in a:check_dict(a[k],b[k])
    elif isinstance(a,list):
        for x,y in zip(a,b,strict=True):check_dict(x,y)
    else:need(close(a,b),"summary value")

def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.reader(f))

def pilot():
    src=ROOT/"pilot/short"
    old=json.loads((src/"final.json").read_bytes())
    need(len(old)==4 and old[0]["control"]==1,"pilot")
    need(len(read(src/"steps.csv"))==121,"pilot count")
    with np.load(src/"outputs.npz",allow_pickle=False) as z, np.load(RAW/"split.npz",allow_pickle=False) as split:
        ids=[int(r[0]) for r in read(src/"test_ids.csv")[1:]]
        need(len(set(ids))==len(ids)==2000 and min(ids)>=128 and max(ids)<10000,"pilot indices")
        y=split["test_y"][ids]
        need(np.array_equal(z["target"],y),"pilot targets")
        need(np.array_equal(z["order9010"],z["order9011"]),"pilot A/A order")
        for r in old:
            need(z["order"+str(r["seed"])+str(r["control"])].shape==(30,16),"pilot steps")
            if r["control"]:
                need(r["weights_a"]==r["weights_b"] and r["grad_a"]==r["grad_b"],"pilot A/A")
                continue
            for k in "ab":
                logits=z[f"seed{r['seed']}_{k}"].astype(float)
                w=logits-logits.max(axis=1,keepdims=True)
                ce=float((np.log(np.exp(w).sum(axis=1))-w[np.arange(2000),y]).mean())
                need((logits.argmax(axis=1)==y).sum()==r[k+"_correct"] and close(ce,r[k+"_ce"]),"pilot logits")
    timing=ROOT/"pilot/timing"
    need(np.load(timing/"order.npy",allow_pickle=False).shape==(132,16),"timing orders")
    with (timing/"timings.csv").open(encoding="utf-8-sig",newline="") as f:
        rr=list(csv.DictReader(f))
    need(len(rr)==528,"timing row count")
    for j in range(132):
        step={int(r["arm"]):r for r in rr if int(r["step"])==j}
        need(len(step)==4 and step[0]["loss"]==step[1]["loss"] and step[2]["loss"]==step[3]["loss"],"replicas")
    print("PASS: separate 30-step and four-replica pilots.")

def main():
    m=json.loads((RAW/"manifest.json").read_bytes())
    need(m["plan"]==digest(ROOT/"实验/v27_训练方案.md"),"training protocol")
    for n,h in m["sources"].items():
        if n.endswith(".py"):need(digest(CODE/n)==h,n)
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)
        subprocess.run([sys.executable,"-B","-X","utf8",str(CODE/"v27_analyze.py"),str(RAW),tmp],
                       check=True,stdout=subprocess.DEVNULL)
        for f in ("steps.csv","epochs.csv","endpoints.csv","pairs.csv","flips.csv"):
            for i,(a,b) in enumerate(zip(read(out/f),read(PUB/f),strict=True)):
                need(all(close(x,y) for x,y in zip(a,b,strict=True)),f"{f} row {i+1}")
        check_dict(json.loads((out/"summary.json").read_bytes()),json.loads((PUB/"summary.json").read_bytes()))
    subprocess.run([sys.executable,"-B","-X","utf8",str(CODE/"v27_independent.py"),str(RAW)],check=True)
    print("PASS: 24 fine-tuning runs, 9600 updates, five tables and summary.")
    pilot()

if __name__=="__main__":
    main()
