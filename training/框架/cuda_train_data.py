"""Fixed disjoint CIFAR-10 splits for the paired fine-tuning study."""
import argparse
import hashlib
import tarfile
from pathlib import Path

import numpy as np
from public_data.prepare_cifar10 import ARCHIVE_SHA256, ARCHIVE_BYTES
from opbench.storage import ROOT

TARGET=ROOT/"public_data"/"finetune.npz"


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def select(rows, quota, start, excluded):
    n=np.zeros(10,dtype=int)
    sel=[]
    for i in range(start,len(rows)):
        y=int(rows[i,0])
        if n[y] >= quota:
            continue
        key=digest(rows[i,1:])
        if key in excluded:
            continue
        excluded.add(key)
        sel.append(i)
        n[y]+=1
        if len(sel)==quota*10:
            break
    if not np.all(n==quota):
        raise ValueError("unfilled class")
    raw=rows[sel]
    return raw[:,1:].reshape(-1,3,32,32).copy(),raw[:,0].astype("<i8"),np.array(sel,dtype="<i8")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--archive",type=Path,default=TARGET.parent/"cifar-10-binary.tar.gz")
    a=p.parse_args()
    h=hashlib.sha256()
    with a.archive.open("rb") as f:
        for chunk in iter(lambda:f.read(1048576),b""):
            h.update(chunk)
    if h.hexdigest()!=ARCHIVE_SHA256 or a.archive.stat().st_size!=ARCHIVE_BYTES:
        raise ValueError("archive")
    with tarfile.open(a.archive,mode="r:gz") as src:
        def matrix(file):
            b=src.extractfile("cifar-10-batches-bin/"+file+".bin").read()
            return np.frombuffer(b,dtype=np.uint8).reshape(10000,3073)
        train=matrix("data_batch_1")
        test=matrix("test_batch")
    exclude={digest(t[1:]) for t in test[:128]}
    x,y,i=select(train,128,0,exclude)
    u,v,j=select(test,200,128,exclude)
    with np.load(TARGET.parent/"train.npz",allow_pickle=False) as z:
        ridge=z["images"].transpose(0,3,1,2).copy()
        assert {digest(t) for t in ridge} <= {digest(t) for t in x}
    with TARGET.open("xb") as f:
        np.savez(f,x=x,y=y,train_ids=i,u=u,v=v,eval_ids=j)
    print(TARGET,len(x),len(u),i.max(),j.min(),j.max(),hashlib.sha256(TARGET.read_bytes()).hexdigest())


if __name__=="__main__":
    main()
