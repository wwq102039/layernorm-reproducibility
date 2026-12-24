"""Exact binary16 rounding verification for the two probes of Table 2."""
from itertools import product
from fractions import Fraction as F
import struct
from geometry import require

CAND = ("wide", "R", "M", "low")

def cell(x, bits=16, inv=False):
    """Use binary64 only to propose a word, then prove strict cell inclusion."""
    fmt, typ = ("e","H") if bits == 16 else ("f","I")
    w, = struct.unpack("<"+typ, struct.pack("<"+fmt,float(x)**(-.5) if inv else float(x)))
    def value(i):
        return F(struct.unpack("<"+fmt, struct.pack("<"+typ,i))[0])
    q = value(w)
    lo,hi = sorted((q+value(k))/2 for k in (w-1,w+1))
    if inv:
        require(lo > 0 and lo*lo*x < 1 < hi*hi*x, "inverse sqrt cell")
        return q,w,None
    require(lo < x < hi, "midpoint or incorrect word")
    return q,w,min(x-lo,hi-x)


def average(seq):
    return sum(seq,F(0))/len(seq)


def witness():
    x = (-6,-5,3)
    m0 = average(x)
    var = average([(t-m0)**2 for t in x])+F(1,10**6)
    m = cell(m0,32)[0]
    r = cell(var,32,True)[0]
    states = list(product((r,cell(r)[0]),(m,cell(m)[0])))
    require(len(set(states)) == 4, "statistics")
    rows = []
    for probe,v in enumerate([(2,-3,1),(2,-3,2)]):
        for label,(rho,mu) in zip(CAND,states):
            h = [(a-mu)*rho for a in x]
            dg = [a*b for a,b in zip(h,v)]
            dx = [rho*(a-average(v)-b*average(dg)) for a,b in zip(v,h)]
            outputs = [cell(t) for t in dx+dg+list(v)]
            require(all(q != 0 for q,_,_ in outputs), "zero gradient")
            fmt = lambda start: " ".join(str(w) for q,w,d in outputs[start:start+3])
            gap = min(d for q,w,d in outputs)
            rows.append(dict(probe=probe,v=" ".join(map(str,v)),state=label,mean=str(mu),rstd=str(rho),
                             dx=fmt(0),dg=fmt(3),db=fmt(6),margin=str(gap),decimal=float(gap)))
    return rows
