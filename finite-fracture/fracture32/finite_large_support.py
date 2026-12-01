"""Certify strict support of every inner-bond tangent for the frozen electrostatic dual.
Python 3 and mpmath only. Endpoints and grid are outward rounded via iv.
"""
from mpmath import iv

iv.dps = 28
I = iv.mpf
zero, one = I(0), I(1)
def sides(low,high,L,left_or_right,start):
    """Outward-rounded upper bound on an alternating half-chain sum.
    S=sum exp(-t p_even) (1-exp(-t bond_at_even))/(1-exp(-tL)).
    """
    n=len(low)
    total=zero
    decay=one
    j=start
    for k in range(n//2):
        total+=decay*(1-low[j])
        nxt=(j+left_or_right)%n
        decay=decay*high[j]*high[nxt]
        j=(nxt+left_or_right)%n
    return min(one,(total/L).b)

def envelope(lo,hi,ref_lo,ref_hi,L_min,target,threshold):
    n=len(ref_lo)
    # exp(-t*g) belongs to [low, high] throughout each cell, for any
    # reference geometry in the box. coth(t*r/2)=(1+s)/(1-s), s=exp(-t*r).
    low=[iv.exp(-hi*z).a for z in ref_hi]
    high=[iv.exp(-lo*z).b for z in ref_lo]
    denom=(1-iv.exp(-lo*L_min)).a
    s_D=iv.exp(-lo*target)
    coth_D=(1+s_D)/(1-s_D)
    result=[]
    curvature=[]
    for j in list(range(n//2))+[n-1]: # interval boxes for the other inner edges are their reflections
        left=sides(low,high,denom,-1,(j-1)%n)
        right=sides(low,high,denom,1,(j+1)%n)
        w=((1-low[j])*(left+right)).b
        eta=high[j]
        curvature.append((w*w*hi**2*eta*(1+eta)/(4*(1-eta)**3)).b)
        if j==n-1:
            z=iv.exp(-lo*threshold)
            curvature.append((w*w*hi**2*z*(1+z)/(4*(1-z)**3)).b)
            continue
        s0=iv.exp(-hi*ref_hi[j])
        coth_ref=(1+s0)/(1-s0)
        s1=high[j]
        cur=(coth_D-coth_ref+(target-ref_lo[j])*hi*2*s1/(1-s1)**2).b
        result.append((w*w*cur/8).b)
    return result,curvature

def certify(ref,target,threshold,c):
    n=len(ref)
    count=n//2
    ref_lo=[v.a for v in ref]
    ref_hi=[v.b for v in ref]
    assert min(ref_lo)>0 and max(ref_hi[:-1])<target and target<threshold<ref_lo[-1]
    assert all(ref[k].a==ref[-k-2].a and ref[k].b==ref[-k-2].b for k in range(n-1))
    L_min=sum(ref_lo,zero).a
    eta=(ref_hi[-1]-threshold)/(n-1)
    start=I('0.01')
    stop=I('30')
    edges=[start]
    # Grid overlap with outward endpoints; accumulate each enclosure at its
    # full length. Nonnegative integrands justify the overlaps.
    while edges[-1].b<stop.a:
        edges.append(min(stop,(edges[-1]*I('1.012')).b))
    energies=[]
    for j in range(n//2):
        r=ref_lo[j];R=ref_hi[j]
        # w<=2tR for t<=start and w<=2 globally. Drop coth(D)-coth(r)<=0.
        small=(R/r)**2*(target-r)*start.b**2/2
        decay=iv.exp(-r*stop.a)
        large=(target-r)/(1-decay)**2*decay*(stop.a/r+1/r**2)
        energies.append((small+large).b)
    curv=[]
    for j in list(range(n//2))+[n-1,n]:
        r=threshold if j==n else ref_lo[j];R=ref_hi[min(j,n-1)]
        small=(R/r)**2*(start.b**3/3+start.b**2/r)
        decay=iv.exp(-r*stop.a)
        large=(1+decay)/(1-decay)**3*decay*(stop.a**2/r+2*stop.a/r**2+2/r**3)
        curv.append((small+large).b)
    for t0,t1 in zip(edges,edges[1:]):
        box,cv=envelope(t0.a,t1.b,ref_lo,ref_hi,L_min,target,threshold)
        for j in range(count+2):
            curv[j]=(curv[j]+(t1.b-t0.a)*cv[j]).b
        for j in range(n//2):
            energies[j]=(energies[j]+(t1.b-t0.a)*box[j]).b
    margins=[]
    for j in range(n//2):
        # Nearest-neighbor repulsion tangent decreases as r increases below D.
        r=ref_hi[j]
        rep=c*(target**-6-r**-6+6*(target-r)*r**-7)
        margins.append((rep-energies[j]).a)
    assert min(margins)>0
    k=min((42*c/ref_hi[j]**8-curv[j]).a for j in range(count))
    stretch_k=min((42*c/(ref_hi[j]+eta)**8-curv[j]).a for j in range(count))
    for j in range(count):
        assert margins[j]>stretch_k*eta*(target-ref_lo[j])
    assert k>(n-1)*curv[count] and stretch_k>(n-1)*curv[count+1]
    print("Large-gap compression and extension curvature margins",
          k/(n-1)-curv[count], stretch_k/(n-1)-curv[count+1], flush=True)
