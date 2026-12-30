"""D holdout: independent full-network backward runs using both pinned Liger implementations.
Run from 科研/框架. No networks downloaded. Scores use actual captured upstream gradients.
"""
import argparse
import csv
import io
import json
import os
from datetime import datetime
from pathlib import Path
import time

from opbench.storage import ROOT, EXPERIMENTS as EXP, sha, write_json, seal, new_dir
from maxvit_blind_report import require, pinned, read
import v20_design as study
import v20_collect as c
import v20_integration as old

PLAN = "v25_D整网方案_20261229.md"
PIN = "c7c1f64fc3bc82186375c9099b4f339b9bc0c5b6d1df78d7be79cd2d649ceea3"
PRIOR_RUN = "2fa4370a61ec064ebcc497bd3f191a9dfa5df89138d981d7e3acdaf897e0c54d"
SAMPLE = "v25_D图像_01"
SEED = 122929
FORMATS = ("fp16", "bf16")
CANDIDATES = ("wide", "R", "M", "low")
NOW = lambda: datetime.now().astimezone().isoformat(timespec="seconds")


def grid(n, image):
    fixed = (0, n//2, n-1)
    other = [j for j in range(n) if j not in fixed]
    return list(zip(("clean","first","middle","last","rotate"),(-1,*fixed,other[image%len(other)])))


def as_csv(rows):
    f = io.StringIO(newline="")
    w = csv.DictWriter(f, list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode("utf8")


def instrument(net, mods, model, data):
    layers = [(name,m) for name,m in net.named_modules() if isinstance(m,torch.nn.LayerNorm)]
    require(len(layers)==study.N[model] and all(m.eps==c.EPS and m.elementwise_affine for _,m in layers),"layout")
    class LNFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x,g,b,idx):
            op = mods[0 if data["target"]==idx else 1]
            y,flat,m,r,*_ = op.layer_norm_forward(x,g,b,c.EPS)
            expected = x.dtype if idx==data["target"] else torch.float32
            require(m.dtype==r.dtype==expected and m.numel()==r.numel()==flat.size(0),"actual saved precision")
            ctx.save_for_backward(flat,g,b,m,r)
            ctx.idx,ctx.op = idx,op
            return y

        @staticmethod
        def backward(ctx,dy):
            idx,op=ctx.idx,ctx.op
            x,g,b,m,r=ctx.saved_tensors
            v=dy.contiguous()
            dx,dg,db=op.layer_norm_backward(v,x,g,b,m,r)
            require(idx not in data["calls"],"duplicate node")
            # Keep references until full backprop is over. A probe cannot change the model gradient.
            data["calls"][idx]=(x,v.reshape_as(x),g,b,m,r,op,(dx.reshape_as(x),dg,db))
            return dx.reshape_as(v),dg,db,None

    class LN(torch.nn.Module):
        def __init__(self,mod,index):
            super().__init__()
            self.weight,self.bias=mod.weight,mod.bias
            self.cfirst,self.index=isinstance(mod,LayerNorm2d),index
        def forward(self,x):
            z=x.permute(0,2,3,1) if self.cfirst else x
            y=LNFunction.apply(z.contiguous(),self.weight,self.bias,self.index)
            return y.permute(0,3,1,2).contiguous() if self.cfirst else y

    for idx,(key,mod) in enumerate(layers):
        net.set_submodule(key,LN(mod,idx))
    net.eval()
    return [k for k,_ in layers]


def score(trace):
    x,v,g,b,m,r,op,obs=trace
    seen=[]
    def query(up):
        # The first observation is the true model backward just executed, not a second replay.
        if not seen:
            require(up is v,"upstream")
            result=obs
        else:
            require(len(seen)==1,"unexpected extra probe")
            result=op.layer_norm_backward(up,x,g,b,m,r)
        seen.append(result)
        return result
    result=guard.diagnose(x,v,g,c.EPS,query,mode="conflict")
    first,probe=result["first"],result["probe"]
    dx,one,gain=first["dx"],first["joint"],first["gain"]
    ask=dx!=one or one==guard.TIE
    extra=not ask and gain not in (guard.TIE,one)
    require(result["calls"]==len(seen)==1+int(ask or extra),"callback routing")
    pair=guard._best({k:first["joint_scores"][k] for k in ("wide","low")})
    ref=c.oracle(x,v,g,b)
    ratio=c.verification(obs,ref,str(x.dtype).split(".")[-1])["tolerance"]
    second=probe["joint"] if probe else ""
    row=dict(rows=x.size(0),width=x.size(1),dx=dx,joint=one,pair=pair,
             adaptive=second if ask else one,conflict=result["decision"],
             tie_probe=second if one==guard.TIE else one,tolerance="low" if ratio>1 else "wide",
             ask=int(ask),extra=int(extra),gain=gain,ratio=ratio,calls=len(seen),
             saved=str(m.dtype).split(".")[-1],bias_residual=first["bias_residual"])
    for k in CANDIDATES:
        row["d_"+k]=first["input_scores"][k]
        row["s_"+k]=first["joint_scores"][k]
        row["p_"+k]=probe["joint_scores"][k] if probe else ""
    return row


def run_one(net,names,context,image,label,tag,base):
    context.update(target=tag["target"],calls={})
    x=image.detach().requires_grad_(True)
    y=net(x)
    loss=torch.nn.functional.cross_entropy(y.float(),label)
    gx,=torch.autograd.grad(loss,(x,))
    require(bool(torch.stack([torch.isfinite(t).all() for t in (y,loss,gx)]).all().item()),("nonfinite",tag))
    require(set(context["calls"])==set(range(len(names))),"node coverage")
    row=dict(**tag,loss=loss.item(),logits=fp(y),image_grad=fp(gx))
    if tag["target"]==-1:
        base["logits"],base["gx"]=y.detach(),gx.detach()
    row.update(grad_changed_words=int((gx.view(torch.int16)!=base["gx"].view(torch.int16)).sum().item()),
               grad_delta_l2=(gx.double()-base["gx"].double()).norm().item(),
               grad_clean_l2=base["gx"].double().norm().item(),
               logits_changed_words=int((y.detach().view(torch.int16)!=base["logits"].view(torch.int16)).sum().item()))
    observed=[]
    for idx,name in enumerate(names):
        trace=context["calls"].pop(idx)
        observed.append(dict(**tag,layer=idx,name=name,**score(trace)))
    return row,observed


def execute(args):
    global torch,LayerNorm2d,guard,fp
    study.check()
    require(sha(EXP/PLAN)==PIN,"protocol changed")
    prior=pinned(old.OUT,PRIOR_RUN,["manifest.json","net.csv","scores.csv"])
    require(all(sha(ROOT/f)==h for f,h in prior["files"].items()),"historical source drift")
    mods,version=c.lv.load()
    import torch
    import numpy as np
    import torchvision as tv
    from torchvision.models.convnext import LayerNorm2d
    from opbench.engine import fingerprint as fp
    import ln_guard as guard
    from v12_replay import runtime
    c.torch=torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    meta=runtime()
    meta.update(seed=SEED,eps=c.EPS,torchvision=str(tv.__version__),triton=version,
                source=PRIOR_RUN,plan=PIN,parent=c.lv.PARENT,fix=c.lv.FIX,files=prior["files"],
                collector=sha(Path(__file__)),weights={k:h for k,(p,h) in study.WEIGHTS.items()})
    for k in ("device","torch","cuda","triton","torchvision","parent","fix","eps","numpy","python"):
        require(meta[k]==prior[k],k)
    if args.smoke:
        sample,pin=study.SAMPLE,c.IMAGE
        oldnet={(r["model"],r["dtype"],r["target"]):r for r in read(old.OUT,"net")}
        oldscores={(r["model"],r["dtype"],r["target"],r["layer"],r["mode"]):r for r in read(old.OUT,"scores")}
        count=match=0
    else:
        sample,pin=SAMPLE,args.sample
        require(pin is not None and len(pin)==64,"supply frozen --sample hash")
    manifest=pinned(sample,pin,["inputs.npz","images.csv","manifest.json"])
    require(manifest["weights"]==meta["weights"],"checkpoint hashes")
    if not args.smoke:
        require(manifest["plan"]==PIN,"sample protocol")
        meta.update(sampling_code=sha(ROOT/"v25_sample.py"))
    meta.update(sample=pin,sample_dir=sample)
    rows=read(sample,"images")
    with np.load(EXP/sample/"inputs.npz",allow_pickle=False) as f:
        inputs,labels=f["x"],f["y"]
    require(len(inputs)==len(rows)==len(labels)==(40 if args.smoke else 100),"images")
    if not args.smoke:
        oldrows=study.old()+read(study.SAMPLE,"images")
        for k in study.d.KEYS:
            require(len({z[k] for z in rows+oldrows})==len(rows)+588,k)
        for model in study.MODELS:
            entries=[r for r in rows if r["model"]==model]
            require([int(r["batch"]) for r in entries]==list(range(50)),"index")
            require([r["wnid"] for r in entries]==sorted(study.d.WNIDS)*5,"balanced")
    for i,r in enumerate(rows):
        require(i==int(r["i"]) and int(labels[i])==int(r["label"])==study.d.WNIDS[r["wnid"]]
            and r["tensor"]==fp(torch.from_numpy(inputs[i])),"image fingerprint")
    if args.resume:
        out=EXP/args.out
        state=json.loads((out/"start.json").read_text(encoding="utf8"))
        require(not (out/"SHA256SUMS.txt").exists() and state["meta"]==meta,"resume mismatch")
    else:
        out=new_dir(EXP,args.out,"smoke" if args.smoke else "full")
        state=dict(start=NOW(),meta=meta)
        write_json(out/"start.json",state)
    print("Ready",out.name,meta["device"],meta["torch"],meta["triton"],NOW(),flush=True)
    started=time.perf_counter()
    allnet,allobs=[],[]
    for model,factory in zip(study.MODELS,(tv.models.vit_b_16,tv.models.convnext_tiny)):
        path,pinw=study.WEIGHTS[model]
        require(sha(path)==pinw,"weights")
        weights=torch.load(path,map_location="cpu",weights_only=True)
        entries=[q for q in rows if q["model"]==model and (not args.smoke or q["batch"]=="0")]
        for fmt,dt in zip(FORMATS,(torch.float16,torch.bfloat16)):
            net=factory(weights=None)
            net.load_state_dict(weights,strict=True)
            net=net.to(device="cuda",dtype=dt).eval()
            context={}
            names=instrument(net,mods,model,context)
            for row in entries:
                j,i=int(row["batch"]),int(row["i"])
                key=f"{model}_{fmt}_{j:02d}"
                dst=out/(key+".json")
                if dst.exists():
                    require(args.resume and sha(dst)==(out/(key+".sha256")).read_text().strip(),"unsafe resume")
                    segment=json.loads(dst.read_text(encoding="utf8"))
                else:
                    img=torch.from_numpy(inputs[i:i+1]).to("cuda",dt)
                    label=torch.from_numpy(labels[i:i+1]).cuda()
                    segment={"net":[],"layers":[]}
                    base={}
                    for arm,target in grid(len(names),j)[:4 if args.smoke else 5]:
                        tag=dict(model=model,image=j,dtype=fmt,target=target,arm=arm)
                        rr,zz=run_one(net,names,context,img,label,tag,base)
                        segment["net"].append(rr)
                        segment["layers"].extend(zz)
                        if args.smoke:
                            t="" if target<0 else names[target]
                            orig=oldnet[model,fmt,t]
                            require(rr["logits"]==orig["logits"] and rr["image_grad"]==orig["image_grad"] and
                                    rr["loss"]==float(orig["loss"]),("prior net replay",model,fmt,t))
                            for z in zz:
                                for mode in ("pair","single"):
                                    one=oldscores[model,fmt,t,z["name"],mode]
                                    match+=int(one["decision"]==z["pair" if mode=="pair" else "joint"])
                                    count+=1
                    tmp=out/(key+".tmp")
                    write_json(tmp,segment)
                    tmp.rename(dst)
                    (out/(key+".sha256")).write_text(sha(dst)+"\n",encoding="ascii")
                allnet.extend(segment["net"])
                allobs.extend(segment["layers"])
                if j%5==4 or j==0:
                    print(key,"network",len(allnet),"sites",len(allobs),f"{time.perf_counter()-started:.1f}s",NOW(),flush=True)
            del net,context
        del weights
    require((len(allnet),len(allobs))==((16,384) if args.smoke else (1000,24000)),"total")
    require(meta["collector"]==sha(Path(__file__)) and sha(EXP/PLAN)==PIN and
            all(sha(ROOT/f)==h for f,h in prior["files"].items()),"source drift")
    if args.smoke:
        meta.update(cpu_cuda_matched=match,cpu_cuda_comparisons=count,original_network_reproduced=16)
        print("V20 network hashes and losses 16/16. CPU/CUDA decisions:",match,count,flush=True)
    for k,values in [("net",allnet),("layers",allobs)]:
        with (out/(k+".csv")).open("xb") as stream:
            stream.write(as_csv(values))
    write_json(out/"manifest.json",dict(**meta,start=state["start"],finished=NOW(),smoke=args.smoke,
              net_rows=len(allnet),site_rows=len(allobs),label="Original Liger operators, fresh per-site backward inside full network. CUDA diagnostic only."))
    seal(out)
    print("SEALED",sha(out/"SHA256SUMS.txt"),NOW(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--sample")
    parser.add_argument("--out",required=True)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    require(args.out.startswith("v25_") and Path(args.out).name==args.out and not (args.resume and args.smoke),"output")
    execute(args)
