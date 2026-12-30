"""Post hoc evaluation of two ViT cases affected during a fresh full-panel replay."""
import os, argparse, hashlib
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("--setting",choices=["default","deterministic"],required=True)
p.add_argument("--out",required=True)
a=p.parse_args()
if a.setting=="deterministic": os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
from v25_mixed import setup,model_for
import v25_collect as d
from opbench.storage import new_dir,write_json,sha,seal,EXPERIMENTS as EXP
from maxvit_blind_report import require
PLAN=EXP/"v25_重复性检查_20261229.md"
require(sha(PLAN)=="2f4aca3f8af2cbe7eee01a74883d63f5ab3f8a340c28616fa8e8bed4bbed449e","plan")
require(a.out.startswith("v25_") and Path(a.out).name==a.out,"out")
mods,images,labels,rows,meta=setup()
torch=d.torch
if a.setting=="deterministic":
    torch.use_deterministic_algorithms(True)
require(torch.are_deterministic_algorithms_enabled()==(a.setting=="deterministic"),"determinism")
meta["env"]["seed"]=torch.initial_seed()
meta.update(start=d.NOW(),setting=a.setting,plan_repeat=sha(PLAN),script_repeat=sha(Path(__file__)),
            cublas=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),algo=torch.are_deterministic_algorithms_enabled())
out=new_dir(EXP,a.out,"repeats")
write_json(out/"start.json",meta)
state={}
net=model_for("ViT",torch.float16)
names=d.instrument(net,mods,"ViT",state)
indices={int(r["batch"]):int(r["i"]) for r in rows if r["model"]=="ViT"}
netrows,sites=[],[]
ref={}
order=[(23,-1),(23,0),(36,-1),(36,0)]
for trial in range(20):
    hold={}
    for j,t in (order if trial%2==0 else order[::-1]):
        i=indices[j]
        x=torch.from_numpy(images[i:i+1]).cuda().half()
        y=torch.from_numpy(labels[i:i+1]).cuda()
        state.update(target=t,calls={})
        x.requires_grad_(True)
        pred=net(x)
        loss=torch.nn.functional.cross_entropy(pred.float(),y)
        gx,=torch.autograd.grad(loss,(x,))
        require(torch.isfinite(gx).all().item() and torch.isfinite(loss).item(),"nonfinite")
        tag=dict(model="ViT",image=j,dtype="fp16",target=t,arm="clean" if t<0 else "first",trial=trial)
        score=[dict(**tag,layer=k,name=name,**d.score(state["calls"].pop(k))) for k,name in enumerate(names)]
        digest=lambda b:hashlib.sha256(b).hexdigest()
        result=dict(**tag,loss=loss.item(),logits=d.fp(pred),image_grad=d.fp(gx),
            score_hash=digest(d.as_csv([{k:v for k,v in r.items() if k!="trial"} for r in score])),
            decisions=digest(d.as_csv([{k:r[k] for k in ("dx","joint","pair","adaptive","conflict","tie_probe","tolerance")} for r in score])),
            first_diff_l2=(gx.double()-ref.setdefault((j,t),gx).double()).norm().item())
        hold[j,t]=gx,result
        sites.extend(score)
    for j,t in order:
        g,r=hold[j,t]
        clean=hold[j,-1][0]
        r.update(diff_l2=(g.double()-clean.double()).norm().item(),norm=clean.double().norm().item())
        netrows.append(r)
    if trial%5==4: print(a.setting,trial+1,d.NOW(),flush=True)
for key,tab in [("net",netrows),("layers",sites)]:
    with (out/(key+".csv")).open("xb") as f:f.write(d.as_csv(tab))
write_json(out/"manifest.json",dict(**meta,finished=d.NOW(),runs=len(netrows),sites=len(sites)))
seal(out)
print("SEALED",sha(out/"SHA256SUMS.txt"))
