"""Enclose E-E_uniform for one wide gap in [1.60,3.20] throughout the L window.

Needs mpmath and the accompanying branch.py (periodic-image
interval kernel) and short_gap_centers.tsv. A separate frozen-field certificate
checks the short-bond endpoint supports used here. Floating optimizers are not
needed to check the certificate.
"""
from pathlib import Path
import sys
from mpmath import iv
from branch import I, ZERO, ONE, N, c, kernel, evaluate

L0=I('34.59893175')
L1=I('34.59893177')
L=I([L0.a,L1.b]); delta=L-N
ZETA3_UP=I('1.203') # justified by 1+...+1/10^3 + int_10^infty x^-3 dx
assert sum((ONE/(j**3) for j in range(1,11)),ZERO)+ONE/200 < ZETA3_UP


def read_centers():
    path=Path(__file__).with_name('short_gap_centers.tsv')
    for row in path.read_text().splitlines():
        if not row or row.startswith('#'):
            continue
        dl,dr,dc,*b=map(I,row.split())
        assert len(b)==15
        short=b+[L0-dc-2*sum(b,ZERO)]+list(reversed(b))
        assert min(z.a for z in short)>0 and max(z.b for z in short)<I('1.6')
        yield dl,dr,dc,short


def gradient_and_energy(b):
    # b_32 = L-sum(b_1,...,b_31), with L fixed in each sample.
    # Same image regularization for the trial and uniform configuration.
    energy=ZERO
    gradient=[ZERO for _ in range(31)]
    for i in range(N):
        raw=ZERO
        for j in range(i+1,N):
            raw+=b[j-1]
            wrap=float(raw.mid)>float(L.mid)/2
            y=L-raw if wrap else raw
            z=y/L
            q=(-1)**(j-i)
            h,p=kernel(z,0)
            hp,pp=kernel(z,1)
            energy+=q*(1/y+h/L)+c*(y**-6+p/L**6)
            partial=q*(-y**-2+hp/L**2)+c*(-6*y**-7+pp/L**7)
            partial=-partial if wrap else partial
            for k in range(i,j):
                gradient[k]+=partial
    return gradient,energy


def certify():
    uniform=evaluate(delta,uniform=True)
    worst=ONE
    print('D left/right     Eref-Euniform lower   |g midpoint| upper   gradient spread upper   E-Euniform lower')
    prev=I('1.6')
    for dl,dr,dc,short in read_centers():
        assert dl.a==prev.a and dl.b==prev.b
        prev=dr
        gs,energy=gradient_and_energy(short)
        lo=min(z.a for z in gs); hi=max(z.b for z in gs)
        gmid=(lo+hi)/2
        spread=(hi-lo).b
        # Reference wide gap shifts by L-L0. Verify the 31 short gaps remain
        # fixed for all L, and allow the full shift in the wide-bond radius.
        dcmax=(dc+L1-L0).b
        rad=max((dcmax-dl).b,(dr-dc).b)
        # The rigorous bound G'' <=24*zeta(3)*Dc^2/d^5 drops the positive
        # repulsion and positive -tanh curvature. It follows from A<=t²Dc²/2
        # and csch²(td/2)coth(td/2)=4*sum_{k>=1} k² exp(-k*t*d).
        inflation=24*ZETA3_UP*dcmax**2/dl**5
        # For any feasible d, sum of the 31 signed deviations is Dc-D, while
        # sum abs(d_i-a_i) <=sum(d_i+a_i)<2L. The support remainder on all
        # short bonds is nonnegative by the accompanying endpoint certificate.
        low=(energy-uniform-abs(gmid).b*rad-L.b*spread-inflation*rad**2/2).a
        assert low>ZERO, (dl,dr,low)
        worst=min(worst,low)
        print("cell", dl, dr, "reference lower", (energy-uniform).a,
              "gradient midpoint magnitude upper", abs(gmid).b,
              "gradient spread upper", spread, "energy lower", low, flush=True)
    assert prev.a==I('3.2').a and prev.b==I('3.2').b
    assert worst>I('0.00017312868')
    print('Universal margin checked greater than 0.00017312868.',worst,flush=True)

if __name__=='__main__':
    certify()
