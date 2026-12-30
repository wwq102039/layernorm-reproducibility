"""Post hoc D study. Execute single-statistic interventions inside whole-model backprop."""
import argparse
from pathlib import Path
import json
import v25_collect as d
from opbench.storage import EXPERIMENTS as EXP, ROOT, new_dir, seal, sha, write_json
from maxvit_blind_report import require, read, pinned

DATA="v25_D整网实测_01"
PIN="85990c007f6cef9cc8bbb098fe72e19019bb065565e2dabe31c580bdc1bee654"
PLAN="v25_同图干预方案_20261229.md"
PLAN_HASH="0c2b7b8763b7bcd40142e2a59e7873362cc49286992dfe940d5851bb2521a913"
NOW=d.NOW


def setup():
    global torch,tv,LayerNorm2d
    require(sha(EXP/PLAN)==PLAN_HASH,"changed protocol")
    a=pinned(DATA,PIN,["manifest.json","net.csv","layers.csv"])
    require(sha(ROOT/"v25_collect.py")==a["collector"] and
            all(sha(ROOT/f)==h for f,h in a["files"].items()),"dependency")
    pinned(d.SAMPLE,a["sample"],["manifest.json","images.csv","inputs.npz"])
    mods,version=d.c.lv.load()
    import torch,torchvision as tv, numpy as np, ln_guard
    from torchvision.models.convnext import LayerNorm2d
    from opbench.engine import fingerprint
    from v12_replay import runtime
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(d.SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    d.torch=d.c.torch=torch
    d.LayerNorm2d=LayerNorm2d
    d.guard,d.fp=ln_guard,fingerprint
    env=runtime()
    env.update(triton=version,torchvision=str(tv.__version__))
    for k in ("device","torch","cuda","triton","torchvision","numpy","python"):
        require(env[k]==a[k],k)
    with np.load(EXP/d.SAMPLE/"inputs.npz",allow_pickle=False) as f:
        images,labels=f["x"],f["y"]
    entries=read(d.SAMPLE,"images")
    for i,r in enumerate(entries):
        require(int(r["i"])==i and int(r["label"])==int(labels[i]) and
                r["tensor"]==fingerprint(torch.from_numpy(images[i])),"image")
    return mods,images,labels,entries,dict(env=env,source=PIN,protocol=PLAN_HASH,sample=a["sample"],
                   script=sha(Path(__file__)),model_weights=a["weights"],fix=a["fix"])


def model_for(key,dt):
    path,h=d.study.WEIGHTS[key]
    require(sha(path)==h,"checkpoint")
    net=(tv.models.vit_b_16 if key=="ViT" else tv.models.convnext_tiny)(weights=None)
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
    return net.to(device="cuda",dtype=dt).eval()


def bind(net,fix,key,state):
    layers=[(name,m) for name,m in net.named_modules() if isinstance(m,torch.nn.LayerNorm)]
    require(len(layers)==d.study.N[key] and all(m.eps==d.c.EPS and m.elementwise_affine for _,m in layers),"LN")
    class Active(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x,w,b,i):
            y,z,m,r,*_=fix.layer_norm_forward(x,w,b,d.c.EPS)
            require(m.dtype==r.dtype==torch.float32,"FP32 required")
            if i==state["target"]:
                src=m if state["mode"]=="R" else r
                q=src.to(x.dtype).float()
                state["changed"]=(q.view(torch.int32)!=src.view(torch.int32)).sum()
                if state["mode"]=="R": m=q
                else: r=q
            ctx.save_for_backward(z,w,b,m,r)
            ctx.i=i
            return y

        @staticmethod
        def backward(ctx,v):
            z,w,b,m,r=ctx.saved_tensors
            v=v.contiguous()
            dx,dg,db=fix.layer_norm_backward(v,z,w,b,m,r)
            require(ctx.i not in state["calls"],"duplicate")
            state["calls"][ctx.i]=(z,v.reshape_as(z),w,b,m,r,fix,(dx.reshape_as(z),dg,db))
            return dx.reshape_as(v),dg,db,None

    class Wrapper(torch.nn.Module):
        def __init__(self,mod,i):
            super().__init__()
            self.weight,self.bias=mod.weight,mod.bias
            self.cfirst,self.i=isinstance(mod,LayerNorm2d),i
        def forward(self,x):
            z=x.permute(0,2,3,1) if self.cfirst else x
            y=Active.apply(z.contiguous(),self.weight,self.bias,self.i)
            return y.permute(0,3,1,2).contiguous() if self.cfirst else y
    for i,(name,m) in enumerate(layers):
        net.set_submodule(name,Wrapper(m,i))
    net.eval()
    return [s for s,_ in layers]


def exception(mods,images,labels,entries):
    """Replay exactly the no-change case. Keep hashes and scalar counts only."""
    key="ConvNeXt"
    net=model_for(key,torch.float16)
    state={}
    names=d.instrument(net,mods,key,state)
    i,=[i for i,x in enumerate(entries) if x["model"]==key and x["batch"]=="34"]
    label=torch.from_numpy(labels[i:i+1]).cuda()
    cap={}
    for target in (-1,22):
        state.update(calls={},target=target)
        x=torch.from_numpy(images[i:i+1]).cuda().half().requires_grad_(True)
        y=net(x)
        loss=torch.nn.functional.cross_entropy(y.float(),label)
        gx,=torch.autograd.grad(loss,(x,))
        z,v,g,b,m,r,op,obs=state["calls"][22]
        alt=(1-2*((torch.arange(z.size(0),device="cuda")[:,None]+torch.arange(z.size(1),device="cuda"))%2)).half()
        out=op.layer_norm_backward(alt,z,g,b,m,r)
        cap[target]=dict(x=z,upstream=v,weight=g,bias=b,mean=m.float(),rstd=r.float(),
                         dx=obs[0],dg=obs[1],db=obs[2],probe_dx=out[0],probe_dg=out[1],probe_db=out[2],
                         logits=y.detach(),image_grad=gx,loss=loss.detach().reshape(1))
    rows=[]
    for key,a in cap[-1].items():
        b=cap[22][key]
        require(a.shape==b.shape and a.dtype==b.dtype,"mismatch")
        typ=torch.int16 if a.element_size()==2 else torch.int32
        rows.append(dict(field=key,items=a.numel(),dtype=str(a.dtype),different=int(
            (a.contiguous().view(typ)!=b.contiguous().view(typ)).sum().item()),
            max_abs=(a.double()-b.double()).abs().max().item(),clean=d.fp(a.contiguous()),
            rollback=d.fp(b.contiguous()),clean_value=a.item() if a.numel()==1 else "",
            rollback_value=b.item() if b.numel()==1 else ""))
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    require(Path(args.out).name==args.out and args.out.startswith("v25_"),"out")
    mods,inputs,labels,entries,meta=setup()
    if args.resume:
        out=EXP/args.out
        initial=json.loads((out/"start.json").read_text(encoding="utf8"))
        require(not (out/"SHA256SUMS.txt").exists() and meta==initial["meta"],"unsafe resume")
    else:
        out=new_dir(EXP,args.out,"mixed")
        initial=dict(start=NOW(),meta=meta)
        write_json(out/"start.json",initial)
    print("Start",initial["start"],flush=True)
    pool={"net":[],"layers":[],"controls":[],"control_layers":[]}
    for model in ("ViT","ConvNeXt"):
        for fmt,dt in zip(d.FORMATS,(torch.float16,torch.bfloat16)):
            state={}
            net=model_for(model,dt)
            names=bind(net,mods[1],model,state)
            for row in (z for z in entries if z["model"]==model):
                j,i=int(row["batch"]),int(row["i"])
                f=out/f"{model}_{fmt}_{j:02d}.json"
                if f.exists():
                    require(args.resume and sha(f)==f.with_suffix(".sha256").read_text().strip(),"segment")
                    part=json.loads(f.read_text(encoding="utf8"))
                else:
                    part={k:[] for k in pool}
                    img=torch.from_numpy(inputs[i:i+1]).to("cuda",dt)
                    y=torch.from_numpy(labels[i:i+1]).cuda()
                    base={}
                    for arm,t in d.grid(len(names),j):
                        for mode in (["wide"] if t<0 else ["R","M"]):
                            state.update(mode=mode,changed=None)
                            tag=dict(model=model,image=j,dtype=fmt,target=t,arm=arm)
                            if t>=0: tag.update(intervention=mode)
                            r,z=d.run_one(net,names,state,img,y,tag,base)
                            if t<0:
                                part["controls"].append(r)
                                part["control_layers"].extend(z)
                            else:
                                r["changed_stats"]=int(state["changed"].item())
                                r["stat_count"]=z[t]["rows"]
                                part["net"].append(r)
                                part["layers"].extend(z)
                    tmp=f.with_suffix(".tmp")
                    write_json(tmp,part)
                    tmp.rename(f)
                    f.with_suffix(".sha256").write_text(sha(f)+"\n",encoding="ascii")
                for k in pool: pool[k].extend(part[k])
                if j==0 or j%10==9: print(f.stem,len(pool["net"]),NOW(),flush=True)
            del net,state
    require([len(v) for v in pool.values()]==[1600,38400,200,4800],"counts")
    pool["exception"]=exception(mods,inputs,labels,entries)
    for k,v in pool.items():
        with (out/(k+".csv")).open("xb") as f:f.write(d.as_csv(v))
    require(sha(Path(__file__))==meta["script"] and sha(EXP/PLAN)==PLAN_HASH,"changed")
    write_json(out/"manifest.json",dict(**meta,start=initial["start"],finished=NOW(),
             counts={k:len(v) for k,v in pool.items()},label="Exploratory D re-use. FP32 buffers with one rounded statistic at one target."))
    seal(out)
    print("SEALED",sha(out/"SHA256SUMS.txt"),NOW(),flush=True)

if __name__=="__main__":
    main()
