"""Verify the sealed local results and recompute summaries on CPU. Python 3.10+, NumPy."""
from pathlib import Path
import argparse, csv, hashlib, itertools, json, math
import numpy as np

SEEDS=list(range(2701,2709))
T=2.3646242515927844
NAMES={"F":"全部修复","M":"单层回退","O":"全部旧版"}

def must(cond,what):
    if not cond:
        raise ValueError(what)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def stats(z,y):
    z=z.astype("float64")
    must(np.isfinite(z).all() and z.shape==(len(y),10),"logits")
    w=z-z.max(axis=1,keepdims=True)
    ce=(np.log(np.exp(w).sum(axis=1))-w[np.arange(len(y)),y]).mean()
    hits=z.argmax(axis=1)==y
    return float(ce),int(hits.sum())

def validate(path):
    files={}
    for line in (path/"SHA256SUMS.txt").read_text(encoding="utf8").splitlines():
        h,n=line.split("  ")
        must(n not in files and Path(n).name==n and sha(path/n)==h,"checksum: "+n)
        files[n]=h
    expected={"manifest.json","complete.json","split.npz","progress.jsonl"}
    expected.update(f"{s}.{ext}" for s in SEEDS for ext in ("npz","json"))
    must(set(files)==expected,"inventory")
    meta=json.loads((path/"manifest.json").read_bytes())
    must(meta["seeds"]==SEEDS==json.loads((path/"complete.json").read_bytes())["seeds"],"seed list")
    must(len(meta["layers"])==25 and meta["layers"][12]=="blocks.6.norm1" and meta["parameters"]==5526346,"model")
    must(meta["epochs"]==10 and meta["batch"]==32,"budget")
    with np.load(path/"split.npz",allow_pickle=False) as s:
        hashes=set()
        for k,n in (("train",1280),("val",640),("test",10000)):
            must(np.array_equal(np.bincount(s[k+"_y"]),np.full(10,n//10)),"class counts")
            must(len(set(s[k+"_id"]))==n,"sample ids")
            hashes.update(s[k+"_hash"])
        must(len(hashes)==11920 and set(s["head_id"])<=set(s["train_id"]) and len(set(s["head_id"]))==320,"overlap")
        must(np.array_equal(s["test_id"],np.arange(10000)),"test order")
        b,v=s["val_y"],s["test_y"]
    return meta,b,v

def paired(diff,flip=False):
    d=np.array(diff,dtype=float)
    mu=float(d.mean())
    sd=float(d.std(ddof=1))
    half=T*sd/math.sqrt(len(d))
    ci=[mu-half,mu+half]
    res={"values":d.tolist(),"mean":mu,"sd":sd,"ci":ci}
    if flip:
        counts=np.rint(d*100).astype("int64")
        must(np.allclose(counts,d*100),"integer accuracy")
        null=np.array(list(itertools.product([-1,1],repeat=len(d))))@counts
        res.update(p=float(np.mean(np.abs(null)>=abs(counts.sum()))),
                   win=int((counts>0).sum()),loss=int((counts<0).sum()),tie=int((counts==0).sum()))
    return res

def write_csv(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def analyze(path,out):
    meta,b,v=validate(path)
    steps,curve,scores,changes,flips=[],[],[],[],[]
    orders=set()
    baseline=None
    history=[json.loads(line) for line in (path/"progress.jsonl").read_text().splitlines()]
    must(len(history)==80,"history")
    for s in SEEDS:
        rec=json.loads((path/f"{s}.json").read_bytes())
        must(rec["seed"]==s and rec["init"]==meta["init"] and len(rec["epochs"])==10,"record")
        first=rec["first"]
        must(len({(r["logits"],r["loss"]) for r in first.values()})==1,"first forward")
        must(rec["arms"]==("FMOR" if s==SEEDS[0] else "FMO"),"arms")
        with np.load(path/f"{s}.npz",allow_pickle=False) as z:
            order=z["order"]
            must(order.shape==(10,1280) and np.all(np.sort(order,axis=1)==np.arange(1280)),"order")
            orders.add(hashlib.sha256(order.tobytes()).hexdigest())
            if "R" in rec["arms"]:
                must(all(z["R_"+q].tobytes()==z["F_"+q].tobytes() for q in ("loss","correct","val","test")),"A/A outputs")
                must(first["R"]==first["F"] and all(row["F"]==row["R"] for row in rec["epochs"]),"A/A weights")
            pred={}
            local={}
            for k in "FMO":
                tr,c,vz,tz=[z[k+"_"+suffix] for suffix in ("loss","correct","val","test")]
                must(tr.shape==c.shape==(10,40) and vz.shape==(11,640,10),"arrays")
                must((c>=0).all() and (c<=32).all() and np.isfinite(tr).all() and (tr>=0).all(),"bad step")
                must(float(tr[0,0])==first[k]["loss"],"loss vs initial")
                if baseline is None:
                    baseline=vz[0].copy()
                must(np.array_equal(baseline,vz[0]),"baseline")
                val_ce,val_acc=[],[]
                for e in range(11):
                    ce,hits=stats(vz[e],b)
                    val_ce.append(ce)
                    val_acc.append(hits/6.4)
                    ref=rec["initial_val"] if e==0 else rec["epochs"][e-1][k]["val"]
                    must(abs(ce-ref["ce"])<1e-12 and hits==ref["correct"],"val replay")
                    item=dict(seed=s,arm=k,epoch=e,train_ce="",train_pct="",val_ce=ce,val_pct=hits/6.4,weight_rel=0.)
                    if e:
                        row=rec["epochs"][e-1]
                        hist=history[(s-SEEDS[0])*10+e-1]
                        must(row["epoch"]==e and hist["seed"]==s and hist[k]==row[k],"epoch")
                        must(abs(row["lr"]-(2e-6+9e-6*(1+math.cos(math.pi*(e-1)/9))))<1e-16,"lr")
                        tc=float(tr[e-1].mean(dtype=float))
                        n=int(c[e-1].sum())
                        must(tc==row[k]["train_ce"] and n==row[k]["train_correct"],"training replay")
                        item.update(train_ce=tc,train_pct=n/12.8,weight_rel=row[k]["weight_rel"])
                        for j in range(40):
                            steps.append(dict(seed=s,arm=k,epoch=e,step=(e-1)*40+j+1,lr=row["lr"],
                                              train_ce=float(tr[e-1,j]),correct=int(c[e-1,j])))
                    curve.append(item)
                ce,hits=stats(tz,v)
                must(abs(ce-rec["test"][k]["ce"])<1e-12 and hits==rec["test"][k]["correct"],"test replay")
                pred[k]=tz.argmax(axis=1)
                reached=[e for e,a in enumerate(val_acc) if a>=85]
                local[k]=dict(seed=s,arm=k,test_correct=hits,test_pct=hits/100,test_ce=ce,
                       grad_rel=first[k]["grad_rel"],weight_rel=item["weight_rel"],
                       val_avg_ce=float((sum(val_ce)-.5*(val_ce[0]+val_ce[-1]))/10),
                       val85_epoch=min(reached) if reached else None,
                       train_ce1=float(tr[0].mean(dtype=float)),train_ce10=tc,train_pct10=n/12.8,
                       val_ce0=val_ce[0],val_pct0=val_acc[0],val_ce10=val_ce[-1],val_pct10=val_acc[-1],
                       train_change=tc-float(tr[7].mean(dtype=float)),val_change=val_ce[-1]-val_ce[8])
                scores.append(local[k])
            for k in "MO":
                diff=pred["F"]!=pred[k]
                gain=int(((pred["F"]==v)&diff).sum())
                harm=int(((pred[k]==v)&diff).sum())
                diff_n=int(diff.sum())
                delta=local["F"]["test_correct"]-local[k]["test_correct"]
                must(delta==gain-harm,"transition balance")
                changes.append(dict(seed=s,compare="F-"+k,test_pp=delta/100,changed=diff_n,gained=gain,lost=harm,
                             both_wrong=diff_n-gain-harm,**{q:local["F"][q]-local[k][q] for q in
                             ("test_ce","val_avg_ce","val_ce10","train_ce10","val_change","train_change")}))
                for i in np.nonzero(diff)[0]:
                    flips.append(dict(seed=s,compare="F-"+k,test_index=int(i),truth=int(v[i]),
                                      before=int(pred[k][i]),after=int(pred["F"][i])))
    must(len(orders)==8,"unique shuffles")
    summary={"arms":{},"diff":{},"run_sha256":sha(path/"SHA256SUMS.txt")}
    for k in "FMO":
        rows=[r for r in scores if r["arm"]==k]
        avg={key:float(np.mean([r[key] for r in rows])) for key in rows[0] if key not in ("arm","seed","val85_epoch")}
        avg["val85_epoch"]=[r["val85_epoch"] for r in rows]
        summary["arms"][k]=avg
    for k in "MO":
        rows=[r for r in changes if r["compare"]=="F-"+k]
        summary["diff"][k]={q:paired([r[q] for r in rows],q=="test_pp") for q in rows[0] if q not in ("seed","compare")}
    out.mkdir(parents=True,exist_ok=True)
    for key,rows in (("steps",steps),("epochs",curve),("endpoints",scores),("pairs",changes),("flips",flips)):
        write_csv(out/(key+".csv"),rows)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(summary["arms"],indent=2))
    for k in "MO":
        for q in ("test_pp","changed","gained","lost","val_avg_ce"):
            print(k,q,summary["diff"][k][q])
    return summary

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("run",type=Path)
    ap.add_argument("out",type=Path)
    a=ap.parse_args()
    if a.out.resolve()==a.run.resolve() or a.run.resolve() in a.out.resolve().parents:
        raise ValueError("use a separate output directory")
    analyze(a.run,a.out)
