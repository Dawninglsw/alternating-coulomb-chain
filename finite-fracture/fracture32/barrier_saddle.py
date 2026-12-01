"""Interval validation for the transition saddle; dependencies as in barrier_lower."""
from mpmath import iv, mp
from fractions import Fraction as Q
import branch
from barrier_lower import FIRST, R0
I=iv.mpf
Z=I(0); O=I(1)
first=list(map(Q,FIRST.split()))
bb=first+[Q('34.59893175')-Q(R0)-2*sum(first)]+first[::-1]
b0=[I(b.numerator)/b.denominator for b in bb]
L=I(['34.59893175','34.59893177'])
NN=len(bb)
radius=I('0.00000015')
def g_h():
    grad=[Z]*NN
    h=[[Z]*NN for j in range(NN)]
    for i in range(32):
        u=Z
        for j in range(i+1,32):
            u+=b0[j-1]
            wide=I([-1,1])*radius*(j-i)
            wrap=u.mid>L.mid/2
            def gy(r):
                y=L-r if wrap else r
                f,p=branch.kernel(y/L,1)
                v=(-1)**(j-i)*(-y**-2+f/L**2)+branch.c*(-6*y**-7+p/L**7)
                return -v if wrap else v
            v=gy(u)
            y=L-(u+wide) if wrap else u+wide
            f,p=branch.kernel(y/L,2)
            k=(-1)**(j-i)*(2/y**3+f/L**3)+branch.c*(42*y**-8+p/L**8)
            for r in range(i,j):
                grad[r]+=v
                for s in range(i,r+1): h[r][s]+=k
    return iv.matrix(grad),iv.matrix([[h[max(i,j)][min(i,j)] for j in range(NN)] for i in range(NN)])
def saddle():
    g,H=g_h()
    # Midpoint inverse supplies a rational preconditioner; verify it by intervals.
    mp.dps=48
    m=mp.matrix([[mp.mpf(H[i,j].mid) for j in range(NN)] for i in range(NN)])
    a=m**-1
    A=iv.matrix([[I(mp.nstr(a[i,j],27)) for j in range(NN)] for i in range(NN)])
    T=iv.eye(NN)-A*H
    K=max(sum(abs(T[i,j]).b for j in range(NN)).b for i in range(NN))
    residual=max(abs(x).b for x in A*g)
    print('Contraction infinity norm',K,'center displacement bound',residual,flush=True)
    assert K < 1 and residual+K*radius < radius
    err=(residual/(1-K)).b
    assert err < I("0.00000001435")
    # Numerical congruence basis V, rechecked by interval arithmetic:
    # the Gershgorin disks of V^T H V avoid 0, with one negative disk.
    evals,vecs=mp.eigsy(m)
    V=iv.matrix([[I(mp.nstr(vecs[i,j],27)) for j in range(NN)] for i in range(NN)])
    C=V.T*H*V
    upper=[];lower=[]
    for i in range(NN):
        rad=sum(abs(C[i,j]).b for j in range(NN) if j!=i)
        lower.append((C[i,i]-rad).a); upper.append((C[i,i]+rad).b)
    assert upper[0] < 0 and min(lower[1:])>0
    print('Congruence disks: negative upper, positive lower',upper[0],min(lower[1:]))
    print('Distance to true saddle in infinity norm',err)
    D=L-sum(b0,Z)+I([-1,1])*NN*err
    print('True saddle wide gap across J', D)
    # Taylor bound between the rational center and the exact saddle.
    error_energy = (NN*max(abs(x).b for x in g)*err
                    +NN*err**2*max(sum(abs(H[i,j]).b for j in range(NN)).b for i in range(NN))/2).b
    d0=I('2.59893175')
    W=I(['2.59893175','2.59893177'])
    ref0=branch.evaluate(d0,bonds=b0)-branch.evaluate(d0,uniform=True)
    slope=branch.evaluate(W,bonds=b0,what='length')-branch.evaluate(W,uniform=True,what='length')
    for label,x in [('throughout J',W),('at coexistence',I(['2.59893175937','2.59893175940']))]:
        diff=ref0+(x-d0)*slope+I([-1,1])*error_energy
        print('Saddle excess',label,diff)
        if label=='at coexistence':
            assert diff.a > I('0.0346695365219') and diff.b < I('0.0346695365244')
    print('Maximum center-to-saddle energy error',error_energy)
    return err

def moving_cut():
    """For any reference in the stationary-point box, support up to its wide gap."""
    import short_gap_support as quad
    eps_bond = Q('0.000000015')
    Dlo = Q('1.80235504')
    Dhi = Q('1.80235596')
    Llo,Lhi = Q('34.59893175'),Q('34.59893177')
    # The saddle() output proves these parameter boxes, checked together below.
    lo_r=[b-eps_bond for b in bb]
    hi_r=[b+eps_bond for b in bb]
    low=lo_r+[Dlo,Dhi,Llo]
    high=hi_r+[Dhi,Dhi,Lhi]
    P=quad.P; step=quad.subdivisions; up=quad.ceil_ratio
    down_step=[quad.exp_bounds(v/step)[0] for v in high]
    up_step=[quad.exp_bounds(v/step)[1] for v in low]
    lo=hi=[P]*len(low)
    total=[0]*16
    factors=[(Dhi-r)/step for r in lo_r[:16]]
    for k in range(1,quad.stop*step):
        lo=[a*b//P for a,b in zip(lo,down_step)]
        hi=[up(a*b,P) for a,b in zip(hi,up_step)]
        if k<quad.start: continue
        sl=quad.half_sums(lo,hi,hi[-1],lo[-1],-1)
        sr=quad.half_sums(lo,hi,hi[-1],lo[-1],1)
        coth_cap=up(P*(P+hi[32]),P-hi[32])
        for j in range(16):
            w=up((P-lo[j])*(sl[j]+sr[j+1]),P)
            A=up(w*w,8*P)
            coth_r=P*(P+lo[j])//(P-lo[j])
            f=factors[j]
            linear=up(2*f.numerator*k*hi[j]*P**2, f.denominator*(P-hi[j])**2)
            H=coth_cap-coth_r+linear
            assert H>=0
            total[j]+=up(A*H*(k+1)**4,P*k**4*step)
    room=[]
    for j,r in enumerate(lo_r[:16]):
        eps=Q(quad.start,step)
        small=(Dhi-r)*eps**2/2
        e=Q(quad.exp_bounds(quad.stop*r)[1],P)
        tail=(Dhi-r)*e/(1-e)**2*(quad.stop/r+1/r**2)
        R=hi_r[j]
        rep=quad.c_lo*(Dhi**-6-R**-6+6*(Dhi-R)*R**-7)
        room.append(rep-Q(total[j],P)-small-tail)
    print('Smallest moving-cut endpoint margin >', (10**9*min(room)).__floor__()/10**9)
    assert min(room)>Q('0.00032')
    return eps_bond, Dlo, Dhi

if __name__=='__main__':
    err=saddle()
    eps,dl,dh=moving_cut()
    assert err<I(eps.numerator)/eps.denominator
    wide=L-sum(b0,Z)+I([-1,1])*NN*err
    assert wide.a>I(dl.numerator)/dl.denominator and wide.b<I(dh.numerator)/dh.denominator
