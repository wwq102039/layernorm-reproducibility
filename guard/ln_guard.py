"""Local LayerNorm diagnostic, last dimension only. The callback owns the saved state.
No downloads, model changes or tensor logging. Requires PyTorch with FP64 support.
"""
import math
import torch

POLICIES=("wide","R","M","low")
TIE="abstain"

def _validate(x,v,g,eps):
    if not all(isinstance(t,torch.Tensor) for t in (x,v,g)):
        raise TypeError("x, upstream and gain must be tensors")
    if x.ndim!=2 or min(x.shape)<1 or v.shape!=x.shape or g.shape!=(x.size(1),):
        raise ValueError("expected x and upstream [rows,width], gain [width], nonempty")
    if x.dtype not in (torch.float16,torch.bfloat16) or any(t.dtype!=x.dtype or
            t.device!=x.device or t.layout!=torch.strided for t in (x,v,g)):
        raise ValueError("dense FP16 or BF16 tensors on one device with the same dtype required")
    if isinstance(eps,bool) or not isinstance(eps,(int,float)) or not math.isfinite(eps) or eps<=0:
        raise ValueError("epsilon must be a finite positive number")
    if not torch.stack([torch.isfinite(t).all() for t in (x,v,g)]).all().item():
        raise ValueError("non-finite local inputs")

def _best(scores):
    z=min(scores.values())
    labels=[name for name,val in scores.items() if val==z]
    return labels[0] if len(labels)==1 else TIE

def _score(x,v,g,eps,obs):
    if not isinstance(obs,(tuple,list)) or len(obs)!=3:
        raise ValueError("backward must return (dx, dgamma, dbeta)")
    for t,u in zip(obs,(x,g,g)):
        if not isinstance(t,torch.Tensor) or t.shape!=u.shape or t.dtype!=u.dtype or t.device!=u.device or t.layout!=torch.strided:
            raise ValueError("each gradient must match the shape, device and dtype of its input")
    # Equivalent to the frozen observer ln_blind, without raw-template ablations.
    # Only keep one candidate's full-width templates live at a time.
    dx,dg,db=(t.double() for t in obs)
    ex=dx.square().sum().clamp_min(1e-30)
    eg=dg.square().sum().clamp_min(1e-30)
    z=x.double()
    vd=v.double()
    u=vd*g.double()
    pu=u-u.mean(-1,keepdim=True)
    center=z.mean(-1,keepdim=True)
    inv=((z-center).square().mean(-1,keepdim=True)+eps).rsqrt()
    mu,r=center.float(),inv.float()
    ml,rl=mu.to(x.dtype).float(),r.to(x.dtype).float()
    a=[]
    for m,t in ((mu,r),(ml,r),(mu,rl),(ml,rl)):
        h=(z-m.double())*t.double()
        d=(t.double()*(pu-h*(h*u).mean(-1,keepdim=True))).to(x.dtype).double()
        gain=(vd*h).sum(0).to(x.dtype).double()
        err=(dx-d).square().sum()/ex
        a.extend((err,err+(dg-gain).square().sum()/eg))
        del h,d,gain
    a.append((db-vd.sum(0).to(x.dtype).double()).square().sum())
    values=torch.stack(a).tolist()
    if not all(math.isfinite(t) and t>=0 for t in values):
        raise ValueError("non-finite gradient or template score")
    d=dict(zip(POLICIES,values[:8:2]))
    j=dict(zip(POLICIES,values[1:8:2]))
    gain=_best({k:j[k]-d[k] for k in POLICIES})
    return dict(dx=_best(d),joint=_best(j),gain=gain,input_scores=d,joint_scores=j,bias_residual=values[-1])

def _result(mode,first,probe=None):
    second=probe is not None
    if mode=="always":
        scores={k:first["joint_scores"][k]+probe["joint_scores"][k] for k in POLICIES}
    elif mode=="pair":
        scores={k:first["joint_scores"][k] for k in ("wide","low")}
    else:
        scores=(probe if second else first)["joint_scores"]
    label=_best(scores)
    return dict(mode=mode,decision=label,calls=0 if mode=="passive" else 1+int(second),
        observations=1+int(second),first=first,probe=probe,matched_rounded={
            "wide":[], "R":["mean"], "M":["rstd"], "low":["mean","rstd"],TIE:None}[label],
        checked_candidates=list(scores),triggered=second)

@torch.no_grad()
def inspect_gradients(x,v,g,eps,observed):
    """Use a single previously captured triplet. No actual backward invocation."""
    _validate(x,v,g,eps)
    return _result("passive",_score(x,v,g,eps,observed))

@torch.no_grad()
def diagnose(x,v,g,eps,query,mode="adaptive"):
    """Run local queries. Caller must retain state and allow replay for adaptive/always.
    pair compares only wide and low. Use it only if the two-state prior is justified.
    The returned label describes the best template match, not proven storage dtype.
    """
    if mode not in ("single","adaptive","always","pair","conflict") or not callable(query):
        raise ValueError("expected single, adaptive, always, pair or conflict and a callable query")
    _validate(x,v,g,eps)
    first=_score(x,v,g,eps,query(v))
    needs=first["dx"]!=first["joint"] or first["joint"]==TIE
    extra=first["gain"] not in (TIE,first["joint"])
    if mode=="always" or (mode in ("adaptive","conflict") and needs) or (mode=="conflict" and extra):
        m,n=x.shape
        q=(1-2*((torch.arange(m,device=x.device)[:,None]+torch.arange(n,device=x.device))%2)).to(x.dtype)
        probe=_score(x,q,g,eps,query(q))
        return _result(mode,first,probe)
    return _result(mode,first)
