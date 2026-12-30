"""DeiT-Tiny ImageNet checkpoint, explicit 12-block model, frozen ridge readout."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
WEIGHT=ROOT/"public_vit/model.safetensors"
SHA="21d4764d94f6c3ffdb6da3581115a0a1ee2d505537d96883b540e54766407c9e"


def read_weights():
    raw=WEIGHT.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SHA:
        raise ValueError("unexpected DeiT checkpoint")
    n=int.from_bytes(raw[:8],"little")
    header=json.loads(raw[8:8+n])
    result={}
    for key,meta in header.items():
        start,end=meta["data_offsets"]
        if meta["dtype"]!="F32":
            raise ValueError(key)
        result[key]=torch.from_numpy(np.frombuffer(raw,offset=8+n+start,count=(end-start)//4,
                                          dtype="<f4").copy().reshape(meta["shape"]))
    return result


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv=nn.Linear(192,576)
        self.proj=nn.Linear(192,192)

    def forward(self,x):
        b,n,d=x.shape
        q,k,v=self.qkv(x).reshape(b,n,3,3,64).permute(2,0,3,1,4).unbind()
        attn=((q*0.125)@k.transpose(-1,-2)).softmax(-1)
        return self.proj((attn@v).transpose(1,2).reshape(b,n,d))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1=nn.LayerNorm(192,eps=1e-6)
        self.norm2=nn.LayerNorm(192,eps=1e-6)
        self.attn=Attention()
        self.mlp=nn.Module()
        self.mlp.fc1=nn.Linear(192,768)
        self.mlp.fc2=nn.Linear(768,192)

    def forward(self,x):
        x=x+self.attn(self.norm1(x))
        return x+self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))


class DeiT(nn.Module):
    def __init__(self):
        super().__init__()
        self.cls_token=nn.Parameter(torch.empty(1,1,192))
        self.pos_embed=nn.Parameter(torch.empty(1,197,192))
        self.patch_embed=nn.Module()
        self.patch_embed.proj=nn.Conv2d(3,192,16,16)
        self.blocks=nn.Sequential(*(Block() for _ in range(12)))
        self.norm=nn.LayerNorm(192,eps=1e-6)
        self.head=nn.Linear(192,1000)
        self.load_state_dict(read_weights(),strict=True)

    def features(self,x):
        tokens=self.patch_embed.proj(x).flatten(2).transpose(1,2)
        tokens=torch.cat((self.cls_token.expand(len(x),-1,-1),tokens),dim=1)
        return self.norm(self.blocks(tokens+self.pos_embed))[:,0]

    def forward(self,x):
        return self.head(self.features(x))


def images(split):
    with np.load(ROOT/"public_data"/(split+".npz"),allow_pickle=False) as z:
        x=torch.from_numpy(z["images"]).permute(0,3,1,2).contiguous().float()/255
        y=torch.from_numpy(z["labels"]).long()
    if x.shape[1:]!=(3,32,32) or y.ndim!=1 or len(x)!=len(y) or not (0<=y.min() and y.max()<10):
        raise ValueError(split)
    return x,y


def prepare(x):
    x=F.interpolate(x,size=(224,224),mode="bicubic",align_corners=False,antialias=True).clamp(0,1)
    mu=x.new_tensor([.485,.456,.406])[None,:,None,None]
    std=x.new_tensor([.229,.224,.225])[None,:,None,None]
    return (x-mu)/std


@torch.no_grad()
def fit_head(model):
    x,y=images("train")
    if not torch.all(torch.bincount(y,minlength=10)==32):
        raise ValueError("expected 32 train images per class")
    a=torch.cat([model.features(prepare(part)) for part in x.split(8)]).double()
    labels=F.one_hot(y,10).double()
    z=a-a.mean(0)
    w=torch.linalg.solve(z.T@z+torch.eye(192,dtype=torch.float64),z.T@(labels-labels.mean(0)))
    model.head=nn.Linear(192,10)
    model.head.weight.copy_(w.T)
    model.head.bias.copy_(labels.mean(0)-a.mean(0)@w)
    return model.eval()


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model=DeiT().eval()
    print("parameters",sum(p.numel() for p in model.parameters()),flush=True)
    fit_head(model)
    x,y=images("cifar10")
    with torch.no_grad():
        z=torch.cat([model(prepare(t)) for t in x.split(8)])
        print("correct",int((z.argmax(1)==y).sum()),len(x),flush=True)
