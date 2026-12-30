"""Load the two pinned, unedited Triton LayerNorm modules without package dispatch."""
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import tarfile

ROOT=Path(__file__).resolve().parent/"public_liger"
PARENT="e064108ef633550bdd76e67dbc6f9db043b9255c"
FIX="0c9e8ad05627b9edb2d4d221c0d5c9387f7ea684"
PINS={PARENT:("981d5d703c7d89c9b268b84267eb2bc435884db66e2ce2575d82fffd6607fad0",
             "a9c541aac35b018d2ff025da0841b79f8ec73390"),
      FIX:("9102d626b8a8e6a1cdfb47f24313259f523006328c13b7bb450e52e72651d845",
           "e963e28f7b63d97c1ccd14d85bd2ce9ce3d74c0d")}


def prepare():
    for commit,(archive,blob) in PINS.items():
        f=ROOT/"sources"/(commit+".tgz")
        if hashlib.sha256(f.read_bytes()).hexdigest()!=archive:
            raise ValueError(f)
        with tarfile.open(f) as a:
            for member in ("ops/layer_norm.py","ops/utils.py","utils.py"):
                data=a.extractfile(f"Liger-Kernel-{commit}/src/liger_kernel/{member}").read()
                if member=="ops/layer_norm.py":
                    if hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()!=blob:
                        raise ValueError("operator blob")
                    dest=ROOT/"modules"/("ln_"+commit+".py")
                else:
                    dest=ROOT/"modules"/"liger_kernel"/member
                dest.parent.mkdir(parents=True,exist_ok=True)
                if not dest.exists():
                    dest.write_bytes(data)
                if dest.read_bytes()!=data:
                    raise ValueError("source mismatch "+str(dest))


def load():
    prepare()
    os.environ["TRITON_CACHE_DIR"]=os.path.relpath(ROOT/"cache")
    sys.path[:0]=[str(ROOT/"runtime"),str(ROOT/"modules")]
    import triton
    mods=[]
    for commit in (PARENT,FIX):
        n="ln_"+commit
        spec=importlib.util.spec_from_file_location(n,ROOT/"modules"/(n+".py"))
        m=importlib.util.module_from_spec(spec)
        sys.modules[n]=m
        spec.loader.exec_module(m)
        mods.append(m)
    for name in ("liger_kernel.ops.utils","liger_kernel.utils"):
        if not Path(sys.modules[name].__file__).resolve().is_relative_to(ROOT/"modules"):
            raise ValueError("unverified utilities")
    return mods,str(triton.__version__)


if __name__=="__main__":
    mods,version=load()
    import torch
    print(version)
    x=torch.ones(1,1024,dtype=torch.bfloat16,device="cuda")
    x[:,512:]=1.0078125
    g=torch.ones_like(x[0])
    b=torch.zeros_like(g)
    for mod in mods:
        y,flat,m,r,*_=mod.layer_norm_forward(x,g,b,1e-5)
        dx,dg,db=mod.layer_norm_backward(torch.ones_like(x),flat,g,b,m,r)
        print(mod.__name__,m.dtype,m.item(),r.item(),dx[0,-1].item(),dg[-1].item(),db[-1].item())
