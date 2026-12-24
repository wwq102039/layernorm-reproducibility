"""Exact ball comparisons conditional on binary64 dX scores and target-format gains.

Scale all gain words by one common power of two for the format. The gain part
of the score is scale invariant above the 1e-30 denominator floor.
"""
from fractions import Fraction
from math import isfinite
from functools import lru_cache
from typing import NamedTuple


def require(ok, message):
    if not ok:
        raise ValueError(message)


def bits(dtype):
    if dtype=="bfloat16":
        return 7, 8, 133
    if dtype=="float16":
        return 10, 5, 24
    raise ValueError("unsupported format")


@lru_cache(maxsize=131072)
def integer(word, dtype):
    m, e, _ = bits(dtype)
    require(0 <= word < 65536,"word")
    frac = word & ((1<<m)-1)
    exp = (word>>m) & ((1<<e)-1)
    require(exp != (1<<e)-1,"nonfinite gain")
    value = frac if exp==0 else ((1<<m)+frac) << (exp-1)
    return -value if word & 32768 else value


def norm(x):
    return sum(z*z for z in x)


def difference(x,y):
    require(len(x)==len(y)>0,"shape")
    return tuple(t-u for t,u in zip(x,y))


class Edge(NamedTuple):
    # h/l is the input-score gap, c is l times the origin margin, t is l^2 times ||B||^2.
    h: int
    c: int
    t: int

    def strict(self, p, q=1):
        """Test min F>0 for a CLOSED ball with squared radius p/q, including flat and tangent cases."""
        require(p>=0 and q>0,"invalid radius")
        h,c,t = self
        if h>0 and t*q <= h*h*p:
            return h*c>t
        lhs = c*q+h*p
        return lhs>0 and lhs*lhs>4*t*p*q

    def triangle(self,p,q=1):
        """Sufficient lower bound obtained by discarding the positive quadratic."""
        require(p>=0 and q>0,"invalid radius")
        lhs=self.c*q+min(0,self.h)*p
        return lhs>0 and lhs*lhs>4*self.t*p*q


def edge(a,k,j,dk,dj):
    # Compute the difference of the two binary64 scores as an exact rational.
    require(all(isfinite(z) and z>=0 for z in (dk,dj)), "input score")
    delta = Fraction(dj)-Fraction(dk)
    h,l = delta.numerator,delta.denominator
    n = norm(a)
    c = h*n + l*(norm(difference(a,j))-norm(difference(a,k)))
    b = tuple(h*z+l*d for z,d in zip(a,difference(k,j)))
    return Edge(h,c,norm(b))


def exact_label(a, templates, scores):
    require(len(templates)==len(scores)>=2 and norm(a)>0,"templates")
    n = norm(a)
    values = [Fraction(x)+Fraction(norm(difference(a,t)),n) for t,x in zip(templates,scores)]
    best=min(values)
    return values.index(best) if values.count(best)==1 else None


def evaluate(raw, dtype, scores, original, reverse):
    """Results for one order pair. No class label is needed for a stability test."""
    _,_,scale=bits(dtype)
    require(len(raw)==6 and len(scores)==4,"expected four templates and two observations")
    *templates,a,z = [tuple(integer(int(w),dtype) for w in row) for row in raw]
    n=norm(a)
    require(min(n,4*norm(z))*10**30 >= 4*(1<<(2*scale)), "floor may be active")
    require(exact_label(a, templates,scores)==original and
            exact_label(z, templates,scores)==reverse,"binary64 vs rational decision")
    shift=norm(difference(z,a))
    unit = 1 << (bits(dtype)[0]+1)
    within = 4*shift <= n
    stats=dict(within=int(within),shift_rel=(shift/n)**.5)
    edges = [] if original is None else [edge(a,templates[original],g,scores[original],s)
             for i,(g,s) in enumerate(zip(templates,scores)) if i!=original]
    for key,p,q in (("u",n,unit*unit),("4u",16*n,unit*unit),("16u",256*n,unit*unit),
                    ("actual",shift,1)):
        ok = 4*p<=q*n and bool(edges)
        certified = ok and all(e.strict(p,q) for e in edges)
        lower = ok and all(e.triangle(p,q) for e in edges)
        require(not lower or certified,"bound stronger than exact minimum")
        if key=="actual":
            require(not certified or original==reverse,"certified decision changed")
        stats["cert_"+key]=int(certified)
        stats["bound_"+key]=int(lower)
    require(stats["cert_u"]>=stats["cert_4u"]>=stats["cert_16u"],"nested balls")
    return stats
