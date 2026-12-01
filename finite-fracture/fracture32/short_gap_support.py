"""Directed integer quadrature certifying all inner-edge support inequalities.
Run alongside short_gap_centers.tsv. Python 3 with mpmath.
"""
from fractions import Fraction as Q
from pathlib import Path
from mpmath import iv

iv.dps=45
P=10**22
M=Q(8,5)
L0=Q('34.59893175')
L1=Q('34.59893177')
n=32
subdivisions=250 # t step 1/250
stop=30
start=10 # first t = 10/250
c_lo=Q(11355,100000)

def ceil_ratio(p,q):
    return -(-p//q)

def exp_bounds(f):
    t=iv.mpf(f.numerator)/f.denominator
    value=iv.exp(-t)*P
    return int(value.a),int(value.b)+1

def half_sums(qlo,qhi,cell_hi,cell_lo,sense):
    # First exact alternating sum = (1-q0+q0*q1-...)/(1-cell).
    # Use positive paired sums in the numerator for two directed bounds.
    a=b=P
    sumlo=sumhi=0
    start_j=0 if sense==1 else n-1
    j=start_j
    for k in range(n//2):
        sumlo+=a*(P-qhi[j])//P
        sumhi+=ceil_ratio(b*(P-qlo[j]),P)
        j1=(j+sense)%n
        a=(a*qlo[j]//P)*qlo[j1]//P
        b=ceil_ratio(ceil_ratio(b*qhi[j],P)*qhi[j1],P)
        j=(j1+sense)%n
    low=max(0,sumlo*P//(P-cell_lo))
    high=min(P,ceil_ratio(sumhi*P,P-cell_hi))
    ans=[high]
    pos=0
    while len(ans)<n:
        # Recover R[pos-1] from R[pos], or left[pos+1] from left[pos].
        j=(pos-1)%n if sense==1 else pos
        low,high=max(0,P-ceil_ratio(qhi[j]*high,P)),min(P,P-qlo[j]*low//P)
        ans.append(high)
        pos=(pos-sense)%n
    return [ans[-j%n] for j in range(n)] if sense==1 else ans

def check(row):
    left,right,w,*half=map(Q,row.split())
    short=half+[L0-w-2*sum(half)]+half[::-1]
    # Only wide reference gap varies when L varies here.
    low=short+[w,M,L0]
    high=short+[w+L1-L0,M,L1]
    exp_lo=[exp_bounds(v/subdivisions)[0] for v in high]
    exp_hi=[exp_bounds(v/subdivisions)[1] for v in low]
    lo=[P]*len(low)
    hi=[P]*len(low)
    total=[0]*16
    factors=[(M-r)/subdivisions for r in short[:16]]
    for k in range(1,stop*subdivisions):
        # Integer products enclose exp(-k*r/subdivisions), including the image-cell denominator.
        lo=[a*b//P for a,b in zip(lo,exp_lo)]
        hi=[ceil_ratio(a*b,P) for a,b in zip(hi,exp_hi)]
        if k<start:
            continue
        sl=half_sums(lo,hi,hi[-1],lo[-1],-1)
        sr=half_sums(lo,hi,hi[-1],lo[-1],1)
        coth_M=ceil_ratio(P*(P+hi[n]),P-hi[n])
        for j in range(16):
            # w=q_i(v_i-v_j) and A=w^2/8. All scaled by P.
            w_hi=ceil_ratio((P-lo[j])*(sl[j]+sr[j+1]),P)
            Ak=ceil_ratio(w_hi*w_hi,8*P)
            coth_r=P*(P+lo[j])//(P-lo[j])
            f=factors[j]
            term=ceil_ratio(2*f.numerator*k*hi[j]*P**2, f.denominator*(P-hi[j])**2)
            H=coth_M-coth_r+term
            assert H>=0
            # tA'(t)<=4A(t), H(t) decreasing. Full cell ends at t=(k+1)/subdivisions.
            total[j]+=ceil_ratio(Ak*H*(k+1)**4,P*k**4*subdivisions)
    margins=[]
    for j,r in enumerate(short[:16]):
        eps=Q(start,subdivisions)
        small=(M-r)*eps**2/2
        e=Q(exp_bounds(stop*r)[1],P)
        tail=(M-r)*e/(1-e)**2*(stop/r+1/r**2)
        rep=c_lo*(M**-6-r**-6+6*(M-r)*r**-7)
        margins.append(rep-Q(total[j],P)-small-tail)
    lowest=min(margins)
    print(f'{float(left):.5f} .. {float(right):.5f}: min support margin >= {int(lowest*10**8)/10**8:.8f}',flush=True)
    assert lowest>0
    return lowest

if __name__=='__main__':
    assert 945*iv.ln(2)/(6*iv.pi**6)>iv.mpf(c_lo.numerator)/c_lo.denominator
    inputs=Path(__file__).with_name('short_gap_centers.tsv').read_text().splitlines()
    vals=[check(line) for line in inputs if line and not line.startswith('#')]
    assert len(vals)==12
    print('All 12 cells passed.')
