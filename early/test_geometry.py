"""Independent boundary checks for the v11 proofs, using only NumPy and Python."""
import unittest
from fractions import Fraction as F
import random
import math
import numpy as np
from geometry import Edge, edge, integer, evaluate, exact_label


class Geometry(unittest.TestCase):
    def test_tangent_inside_and_outside(self):
        # (z-2)^2 is zero at the boundary or in the interior.
        self.assertTrue(Edge(1,4,4).strict(399,100))
        self.assertFalse(Edge(1,4,4).strict(4))
        self.assertFalse(Edge(1,4,4).strict(5))
        self.assertFalse(Edge(0,2,1).strict(1))
        self.assertFalse(Edge(-1,4,0).strict(4))
        self.assertTrue(Edge(0,1,0).strict(100))
        self.assertFalse(Edge(0,0,0).strict(0))

    def test_exact_can_beat_lower_bound(self):
        # A=2, correct template 2, rival 3, input score gap = 1/8.
        # F(z)=1.5-1.5z+z^2/8. At r=1 the minimum is 1/8, versus zero for the bound.
        branch=edge([2],[2],[3],0.,.125)
        self.assertFalse(branch.strict(9,4))
        self.assertFalse(branch.triangle(1))
        self.assertTrue(branch.strict(1))

    def test_moving_denominator(self):
        # A=2, k=2, j=3, D_j-D_k=-1/8. At A'=2.2 a frozen denominator says k,
        # but 0.60 / 4.84 - 1/8 is negative.
        e=edge([2],[2],[3],.125,0.)
        self.assertGreater(F(3,5)/4-F(1,8),0)
        self.assertLess(F(3,5)/F(121,25)-F(1,8),0)
        self.assertFalse(e.strict(1,25))
        self.assertTrue(e.strict(1,100))

    def test_direct_1d_minimum(self):
        rng=random.Random(122211)
        for _ in range(1000):
            a,k,j=[rng.randrange(-20,21) for _ in range(3)]
            x,y=[rng.randrange(20)/16 for _ in range(2)]
            alpha=F(y)-F(x)
            r=F(rng.randrange(20),4)
            points=[a-r,a+r]
            if alpha>0 and abs((j-k)/alpha-a)<=r:
                points.append((j-k)/alpha)
            oracle=min(alpha*z*z+(z-j)**2-(z-k)**2 for z in points)>0
            test=edge([a],[k],[j],x,y)
            self.assertEqual(test.strict(r.numerator**2,r.denominator**2),oracle)
            self.assertFalse(test.triangle(r.numerator**2,r.denominator**2) and not oracle)

    def test_all_finite_words(self):
        words=np.arange(65536,dtype=np.uint16)
        for dtype,data,q in (("float16",words.view(np.float16),24),
                             ("bfloat16",(words.astype(np.uint32)<<16).view(np.float32),133)):
            with np.errstate(invalid="ignore"):
                expanded=data.astype(float)
            for i,z in enumerate(expanded):
                if math.isfinite(z):
                    self.assertEqual(integer(i,dtype),int(math.ldexp(z,q)))
                else:
                    with self.assertRaises(ValueError):
                        integer(i,dtype)

    def test_active_floor_invalid(self):
        with self.assertRaisesRegex(ValueError,"floor"):
            evaluate([[0]]*6,"float16",[0.,0.,0.,0.],None,None)
        self.assertIsNone(exact_label([2],[[1],[3]],[0.,0.]))

    def test_finite_identity(self):
        rng=np.random.default_rng(122211)
        for n in (3,17,127):
            for _ in range(8):
                x,u=rng.normal(size=(2,n))
                r=1/math.sqrt(x.var()+1e-5)
                h=r*(x-x.mean())
                mu=x.mean()+rng.normal()*.01
                s=1+rng.normal()*.01
                rho=r*s
                h2=rho*(x-mu)
                g=lambda z:u-u.mean()-z*(z@u)/n
                t=r*(mu-x.mean())
                a,c=u.mean(),(u@h)/n
                rhs=(s-1)*(u-a)-(s**3-1)*h*c+s**3*t*(a*h+c)-s**3*t*t*a
                np.testing.assert_allclose((rho*g(h2)-r*g(h))/r,rhs,atol=4e-15,rtol=2e-13)


if __name__ == "__main__":
    unittest.main()
