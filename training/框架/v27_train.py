"""Paired full-parameter fine-tuning with the two pinned Liger revisions. Offline."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse, copy, gc, hashlib, json, math, platform, tarfile, time
from datetime import datetime
import numpy as np
from opbench.storage import ROOT, EXPERIMENTS, new_dir, seal, sha, write_json
from liger_versions import load, PARENT, FIX
from cuda_train_data import select, digest, ARCHIVE_SHA256

PLAN = EXPERIMENTS / "v27_训练方案.md"
SEEDS = list(range(2701,2709))
BATCH, EPOCHS = 32, 10
FILES = ["v27_train.py","liger_versions.py","cuda_train_data.py","deit_public.py",
         "opbench/storage.py","opbench/__init__.py","public_data/prepare_cifar10.py",
         "public_data/cifar-10-binary.tar.gz","public_vit/model.safetensors"]

def check(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")

def data(out):
    with tarfile.open(ROOT/"public_data/cifar-10-binary.tar.gz","r:gz") as arc:
        def rows(key):
            f=arc.extractfile("cifar-10-batches-bin/"+key+".bin")
            return np.frombuffer(f.read(),dtype=np.uint8).reshape(10000,3073)
        train,valid,test=rows("data_batch_1"),rows("data_batch_5"),rows("test_batch")
    x,y,ix=select(train,128,0,{digest(t[1:]) for t in test[:128]})
    r,s,ir=select(train,32,0,set())
    u=test[:,1:].reshape(-1,3,32,32).copy()
    v=test[:,0].astype("<i8")
    excluded={digest(t) for t in u}|{digest(t) for t in x}
    check(len(excluded)==11280 and set(ir)<=set(ix),"split overlap or duplicates")
    a,b,ia=select(valid,64,0,excluded)
    store={"head_id":ir}
    for key,imgs,labels,idx in (("train",x,y,ix),("val",a,b,ia),("test",u,v,np.arange(len(v)))):
        check(np.all(np.bincount(labels,minlength=10)==len(labels)//10),"imbalance")
        store[key+"_hash"]=np.array([digest(t) for t in imgs])
        store[key+"_y"],store[key+"_id"]=labels,idx
    np.savez(out/"split.npz",**store)
    return tuple(torch.from_numpy(k) for k in (r,s,x,y,a,b,u,v))

def flat(model,grad=False):
    return torch.cat([(p.grad if grad else p.detach()).flatten() for p in model.parameters()])

def fp(t):
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()

def rel(x,y):
    return float((x.double()-y.double()).norm()/x.double().norm())

def resized(x):
    return prepare(x.float()/255).cuda()

def initial(r,s):
    with torch.no_grad():
        base=DeiT().cuda().eval()
        f=torch.cat([base.features(resized(t)).cpu() for t in r.split(32)]).double()
        labels=F.one_hot(s,10).double()
        z=f-f.mean(0)
        w=torch.linalg.solve(z.T@z+torch.eye(192,dtype=torch.float64),z.T@(labels-labels.mean(0)))
        base.head=torch.nn.Linear(192,10,device="cuda")
        base.head.weight.copy_(w.T)
        base.head.bias.copy_(labels.mean(0)-f.mean(0)@w)
    return base

def norms(m):
    return [(n,t) for n,t in m.named_modules() if isinstance(t,torch.nn.LayerNorm)]

def bind(layer,mod):
    def run(x):
        a,g,b=x.bfloat16(),layer.weight.bfloat16(),layer.bias.bfloat16()
        if mod is None:
            return F.layer_norm(a,layer.normalized_shape,g,b,layer.eps).float()
        return mod.LigerLayerNormFunction.apply(a,g,b,layer.eps).float()
    return run

def path(m,k):
    m.train(k is not None)
    for i,(_,layer) in enumerate(norms(m)):
        old=k=="O" or (k=="M" and i==12)
        layer.forward=bind(layer,None if k is None else mods[0 if old else 1])

def evaluate(models,x,raw=False):
    outputs={k:[] for k in models}
    for m in models.values():
        path(m,None)
    with torch.no_grad():
        for t in x.split(64):
            batch=resized(t) if raw else t
            for k,m in models.items():
                outputs[k].append(m(batch))
        out={k:torch.cat(v).cpu() for k,v in outputs.items()}
    check(all(torch.isfinite(t).all() for t in out.values()),"nonfinite eval")
    if "R" in out:
        check(fp(out["R"])==fp(out["F"]),"A/A inference mismatch")
    return out

def metrics(z,y):
    return dict(correct=int((z.argmax(1)==y).sum()),ce=float(F.cross_entropy(z.double(),y)))

def run(seed,base,x,y,a,b,u,v,out):
    start=time.perf_counter()
    arms="FMOR" if seed==SEEDS[0] else "FMO"
    models={k:copy.deepcopy(base) for k in arms}
    check(len(set(p.data_ptr() for m in models.values() for p in m.parameters()))==
          len(arms)*len(list(base.parameters())),"shared storage")
    init=fp(flat(base))
    check(all(fp(flat(m))==init for m in models.values()),"initial parameters")
    opts={k:torch.optim.AdamW(m.parameters(),lr=2e-5,weight_decay=.01,fused=True) for k,m in models.items()}
    g=torch.Generator().manual_seed(seed)
    order=torch.stack([torch.randperm(len(y),generator=g) for _ in range(EPOCHS)])
    arrays=dict(order=order.numpy())
    record=dict(seed=seed,arms=arms,init=init,start=now(),first={},epochs=[])
    valid=evaluate(models,a)
    check(len({fp(t) for t in valid.values()})==1,"initial validation")
    record["initial_val"]=metrics(valid["F"],b)
    for k in arms:
        arrays[k+"_val"]=[valid[k].numpy()]
        arrays[k+"_loss"]=[]
        arrays[k+"_correct"]=[]
    print(now(),seed,"start",record["initial_val"],flush=True)
    for e,indices in enumerate(order):
        lr=2e-6+9e-6*(1+math.cos(math.pi*e/(EPOCHS-1)))
        losses,acc={k:[] for k in arms},{k:[] for k in arms}
        for k in arms:
            path(models[k],k)
            opts[k].param_groups[0]["lr"]=lr
        for j,idx in enumerate(indices.cuda().split(BATCH)):
            xx,yy=x[idx],y[idx]
            offset=(e*40+j+seed)%len(arms)
            for k in arms[offset:]+arms[:offset]:
                opt=opts[k]
                opt.zero_grad(set_to_none=True)
                logits=models[k](xx)
                loss=F.cross_entropy(logits,yy)
                loss.backward()
                if e==j==0:
                    if "grads" not in locals():
                        grads={}
                    grads[k]=flat(models[k],True)
                    check(torch.isfinite(grads[k]).all(),"first gradient")
                    record["first"][k]=dict(logits=fp(logits),grad=fp(grads[k]),loss=float(loss.detach()))
                opt.step()
                losses[k].append(loss.detach())
                acc[k].append((logits.detach().argmax(1)==yy).sum())
            if e==j==0:
                first=record["first"]
                check(len({(d["logits"],d["loss"]) for d in first.values()})==1,"first forward")
                if "R" in arms:
                    check(first["F"]==first["R"],"A/A first gradient")
                for k in arms:
                    first[k]["grad_rel"]=rel(grads["F"],grads[k])
                del grads
                print(seed,"grad_rel",[(k,first[k]["grad_rel"]) for k in arms],flush=True)
        row=dict(epoch=e+1,lr=lr)
        valid=evaluate(models,a)
        ref=flat(models["F"])
        for k in arms:
            z=valid[k]
            series=torch.stack(losses[k]).cpu()
            counts=torch.stack(acc[k]).cpu()
            weights=flat(models[k])
            check(torch.isfinite(series).all() and torch.isfinite(weights).all(),"nonfinite training")
            arrays[k+"_loss"].append(series.numpy())
            arrays[k+"_correct"].append(counts.numpy())
            arrays[k+"_val"].append(z.numpy())
            row[k]=dict(train_ce=float(series.double().mean()),train_correct=int(counts.sum()),
                        weights=fp(weights),weight_rel=rel(ref,weights),val=metrics(z,b))
        if "R" in arms:
            check(row["F"]==row["R"] and all(np.array_equal(arrays["F"+suffix][-1],arrays["R"+suffix][-1])
                  for suffix in ("_loss","_correct")),"A/A training mismatch")
        record["epochs"].append(row)
        print(now(),seed,e+1,round(time.perf_counter()-start,1),
              [(k,round(row[k]["train_ce"],4),row[k]["val"]["correct"]) for k in arms],flush=True)
        with (out/"progress.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps(dict(seed=seed,time=now(),**row),allow_nan=False)+"\n")
    for o in opts.values():
        o.zero_grad(set_to_none=True)
    final=evaluate(models,u,raw=True)
    record["test"]={k:metrics(z,v) for k,z in final.items()}
    for k,m in models.items():
        arrays[k+"_test"]=final[k].numpy()
        for _,t in norms(m):
            del t.forward
    record["end"]=now()
    record["seconds"]=time.perf_counter()-start
    write_json(out/f"{seed}.json",record)
    np.savez(out/f"{seed}.npz",**arrays)
    print(now(),seed,"done",round(record["seconds"],1),record["test"],flush=True)

def main():
    global mods,torch,F,DeiT,prepare
    ap=argparse.ArgumentParser()
    ap.add_argument("--name",default="v27_DeiT收敛_01")
    args=ap.parse_args()
    pins={k:sha(ROOT/k) for k in FILES}
    check(pins["public_data/cifar-10-binary.tar.gz"]==ARCHIVE_SHA256,"archive")
    plan=sha(PLAN)
    print(now(),"loading",plan,flush=True)
    mods,triton=load()
    import torch
    import torch.nn.functional as F
    from deit_public import DeiT,prepare
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261230)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    check(torch.cuda.is_bf16_supported(),"CUDA BF16 required")
    out=new_dir(EXPERIMENTS,args.name,"training")
    r,s,x,y,a,b,u,v=data(out)
    base=initial(r,s)
    layers=[n for n,_ in norms(base)]
    check(len(layers)==25 and layers[12]=="blocks.6.norm1","layer ids")
    meta=dict(start=now(),seeds=SEEDS,batch=BATCH,epochs=EPOCHS,init=fp(flat(base)),layers=layers,
              train=len(y),val=len(b),test=len(v),head=len(s),parameters=sum(p.numel() for p in base.parameters()),
              torch=str(torch.__version__),triton=triton,device=torch.cuda.get_device_name(),
              numpy=np.__version__,cuda=torch.version.cuda,python=platform.python_version(),
              parent=PARENT,fix=FIX,plan=plan,sources=pins)
    write_json(out/"manifest.json",meta)
    print(now(),meta["device"],meta["parameters"],"caching",flush=True)
    def cache(t):
        z=torch.empty(len(t),3,224,224,device="cuda")
        for i in range(0,len(t),32):
            z[i:i+32]=resized(t[i:i+32])
        return z
    x,y,a=cache(x),y.cuda(),cache(a)
    for seed in SEEDS:
        run(seed,base,x,y,a,b,u,v,out)
        gc.collect()
    check(all(sha(ROOT/k)==h for k,h in pins.items()) and sha(PLAN)==plan,"inputs changed")
    write_json(out/"complete.json",dict(end=now(),seeds=SEEDS,peak_bytes=torch.cuda.max_memory_allocated()))
    seal(out)
    print(now(),out,sha(out/"SHA256SUMS.txt"),flush=True)

if __name__=="__main__":
    main()
