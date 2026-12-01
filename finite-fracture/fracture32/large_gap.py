"""Certify strict support of every inner-bond tangent for the frozen electrostatic dual.
Python 3 and mpmath only. Endpoints and grid are outward rounded via iv.
"""
from mpmath import iv

iv.dps = 28
I = iv.mpf
zero, one = I(0), I(1)
center_half = """0.975530002004 1.027914461728 1.004235310537 1.015431030161
1.009043418692 1.012928109412 1.010356291535 1.012144026460
1.010833832067 1.011832505862 1.011039370663 1.011692437682
1.011133805618 1.011629744646 1.011171881531 1.011611623189""".split()
center = list(map(I,center_half+center_half[-2::-1]))
radius=I('0.001')
ref = [z+I([-1,1])*radius for z in center]+[I(['3.28','3.31'])]
ref_lo=[z.a for z in ref]
ref_hi=[z.b for z in ref]
# Period equals sum of the 32 reference gaps.
L_min=sum(ref_lo,zero).a
target=I('1.6')
threshold=I('3.04')
eta=(ref_hi[-1]-threshold)/31
c=945*iv.ln(2)/(6*iv.pi**6)

def sides(low,high,L,left_or_right,start):
    """Outward-rounded upper bound on an alternating half-chain sum.
    S=sum exp(-t p_even) (1-exp(-t bond_at_even))/(1-exp(-tL)).
    """
    total=zero
    decay=one
    j=start
    for k in range(16):
        total+=decay*(1-low[j])
        nxt=(j+left_or_right)%32
        decay=decay*high[j]*high[nxt]
        j=(nxt+left_or_right)%32
    return min(one,(total/L).b)

def envelope(lo,hi):
    # exp(-t*g) belongs to [low, high] throughout each cell, for any
    # reference geometry in the box. coth(t*r/2)=(1+s)/(1-s), s=exp(-t*r).
    low=[iv.exp(-hi*z).a for z in ref_hi]
    high=[iv.exp(-lo*z).b for z in ref_lo]
    denom=(1-iv.exp(-lo*L_min)).a
    s_D=iv.exp(-lo*target)
    coth_D=(1+s_D)/(1-s_D)
    result=[]
    curvature=[]
    for j in list(range(16))+[31]: # interval boxes for the other 15 edges are their reflections
        left=sides(low,high,denom,-1,(j-1)%32)
        right=sides(low,high,denom,1,(j+1)%32)
        w=((1-low[j])*(left+right)).b
        eta=high[j]
        curvature.append((w*w*hi**2*eta*(1+eta)/(4*(1-eta)**3)).b)
        if j==31:
            z=iv.exp(-lo*threshold)
            curvature.append((w*w*hi**2*z*(1+z)/(4*(1-z)**3)).b)
            continue
        s0=iv.exp(-hi*ref_hi[j])
        coth_ref=(1+s0)/(1-s0)
        s1=high[j]
        cur=(coth_D-coth_ref+(target-ref_lo[j])*hi*2*s1/(1-s1)**2).b
        result.append((w*w*cur/8).b)
    return result,curvature

def certify():
    start=I('0.01')
    stop=I('30')
    edges=[start]
    # Grid overlap with outward endpoints; accumulate each enclosure at its
    # full length. Nonnegative integrands justify the overlaps.
    while edges[-1].b<stop.a:
        edges.append(min(stop,(edges[-1]*I('1.012')).b))
    energies=[]
    for j in range(16):
        r=ref_lo[j];R=ref_hi[j]
        # w<=2tR for t<=start and w<=2 globally. Drop coth(D)-coth(r)<=0.
        small=(R/r)**2*(target-r)*start.b**2/2
        decay=iv.exp(-r*stop.a)
        large=(target-r)/(1-decay)**2*decay*(stop.a/r+1/r**2)
        energies.append((small+large).b)
    curv=[]
    for j in list(range(16))+[31,32]:
        r=threshold if j==32 else ref_lo[j];R=ref_hi[min(j,31)]
        small=(R/r)**2*(start.b**3/3+start.b**2/r)
        decay=iv.exp(-r*stop.a)
        large=(1+decay)/(1-decay)**3*decay*(stop.a**2/r+2*stop.a/r**2+2/r**3)
        curv.append((small+large).b)
    for t0,t1 in zip(edges,edges[1:]):
        box,cv=envelope(t0.a,t1.b)
        for j in range(18):
            curv[j]=(curv[j]+(t1.b-t0.a)*cv[j]).b
        for j in range(16):
            energies[j]=(energies[j]+(t1.b-t0.a)*box[j]).b
    margins=[]
    for j in range(16):
        # Nearest-neighbor repulsion tangent decreases as r increases below D.
        r=ref_hi[j]
        rep=c*(target**-6-r**-6+6*(target-r)*r**-7)
        margins.append((rep-energies[j]).a)
    print('Reference ranges 31 short bonds center +/-',radius,'and wide gap',ref[-1])
    print('Number of positive-t quadrature cells',len(edges)-1)
    print('Bregman support margins at d=1.6, ordered from the free surface')
    print(*margins, sep='\n')
    assert min(margins)>I('.01')
    k=min((42*c/ref_hi[j]**8-curv[j]).a for j in range(16))
    print('Short-bond curvature lower bound on the compression side',k)
    print('Wide-bond adverse curvature upper bound on the expansion side',curv[16])
    assert k>31*curv[16]
    stretch_k=min((42*c/(ref_hi[j]+eta)**8-curv[j]).a for j in range(16))
    print('Expansion curvature local lower bound',stretch_k)
    print('Adverse wide curvature for d >=',threshold,curv[17])
    print('Long-gap floor curvature comparison',stretch_k/31-curv[17])
    for j in range(16):
        assert margins[j]>stretch_k*eta*(target-ref_lo[j])
    assert stretch_k>31*curv[17]
    print('Certified compressed block dominates wide-gap tensile energy loss')
if __name__=='__main__':
    certify()
