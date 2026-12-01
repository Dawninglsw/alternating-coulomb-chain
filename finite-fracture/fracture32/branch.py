"""Local single-gap branch of the 32-ion periodic alternating chain.
Run with Python 3 and mpmath (tested with 1.3.0). No numerical optimizer is needed.
"""
from math import comb
from mpmath import iv

iv.dps = 35
I = iv.mpf
ZERO, ONE = I(0), I(1)
N = 32
M = 48
radius = I("0.00001")
left, right = "2.59893175", "2.59893177"
half = """0.975530002004 1.027914461728 1.004235310537 1.015431030161
1.009043418692 1.012928109412 1.010356291535 1.012144026460
1.010833832067 1.011832505862 1.011039370663 1.011692437682
1.011133805618 1.011629744646 1.011171881531 1.011611623189""".split()
center = list(map(I, half + half[-2::-1]))
zlimit = I("0.51")
# In either smooth residual series and any of derivatives 0..2, the m>=49
# absolute summands are at most 4*C(2m+5,5)*(2m)^2*.51^(2m-2).
# Their successive majorants have ratio <1/2 for m>=49.
assert (zlimit**2 * (I(2*M+9)/(2*M+5))**5 * (I(M+2)/(M+1))**2).b < I(".5")
tail_cap = 8*comb(2*M+7,5)*(2*M+2)**2*zlimit**(2*M)
tail = I([0,tail_cap.b])

def zeta(s):
    # Integral test for the tail after k terms.
    k = 16384 if s == 3 else (1024 if s == 5 else (256 if s <= 7 else 40))
    first = sum((ONE/(j**s) for j in range(1,k+1)),ZERO)
    return first + I([(ONE/((s-1)*(k+1)**(s-1))).a,
                      (ONE/((s-1)*k**(s-1))).b])
c = iv.ln(2)/(6*zeta(6))
ha = [ZERO]+[2*zeta(2*m+1) for m in range(1,M+1)]
pa = [2*comb(2*m+5,5)*zeta(2*m+6) for m in range(M+1)]

def polynomials(a):
    return (a, [2*m*a[m] for m in range(1,M+1)],
            [(2*m)*(2*m-1)*a[m] for m in range(1,M+1)])
hp, pp = polynomials(ha), polynomials(pa)

def horner(coeff, z2):
    result = coeff[-1]
    for x in reversed(coeff[:-1]):
        result = result*z2 + x
    return result

def kernel(z, order):
    assert z.a > 0 and z.b < zlimit
    z2 = z*z
    factor = z if order == 1 else ONE
    return tuple(factor*horner(poly[order],z2)+tail for poly in (hp,pp))

def evaluate(delta, box=False, uniform=False, what="energy",
             bonds=center, width=radius, direction=None):
    L = N+delta
    E=ZERO
    g=[ZERO]*(N-1)
    H=[[ZERO for _ in g] for _ in g]
    for i in range(N):
        raw = ZERO
        for j in range(i+1,N):
            count=j-i
            raw += bonds[j-1]
            if uniform:
                r=count*L/N
            else:
                r=raw+(I([-count,count])*width if box else ZERO)
            # Both analytic representations agree on (0,L). Select only for
            # series convergence. Either choice is valid across the half-cell.
            wrap = float(r.mid)>float(L.mid)/2
            y=L-r if wrap else r
            z=y/L
            q=(-1)**count
            if what=="energy" or what=="length":
                h,p=kernel(z,0)
                ec=q*(1/y+h/L)
                ep=c*(1/y**6+p/L**6)
                if what=="energy":
                    E+=ec+ep
                    continue
                if uniform:
                    E-=(ec+6*ep)/L
                    continue
            if what in ("length","gradient","tangent"):
                h1,p1=kernel(z,1)
                gy=q*(-1/y**2+h1/L**2)+c*(-6/y**7+p1/L**7)
                if what=="length":
                    E+=(gy if wrap else ZERO)-q*(h+z*h1)/L**2-c*(6*p+z*p1)/L**7
                else:
                    gr=-gy if wrap else gy
                    for k in range(i,j):
                        g[k]+=gr
                continue
            h2,p2=kernel(z,2)
            d2=q*(2/y**3+h2/L**3)+c*(42/y**8+p2/L**8)
            if what=="response":
                move=sum(direction[i:j],ZERO) if direction is not None else count
                for k in range(i,j):
                    g[k]+=move*d2
                continue
            for k in range(i,j):
                for t in range(i,k+1):
                    H[k][t]+=d2
    if what=="response":
        # P is orthogonal projection to sum-zero. P kills every constant
        # vector, hence ||P H v|| <= ||H v - a*1|| for each scalar a.
        offset = I("0.073") if direction is not None else I("2.24")
        g=[x-offset for x in g]
    if what=="tangent":
        a=sum(g,ZERO)/(N-1)
        g=[x-a for x in g]
    if what in ("gradient","tangent","response"):
        return iv.sqrt(sum((abs(x)**2 for x in g),ZERO))
    if what=="hessian":
        return min((H[k][k]-sum((abs(H[max(k,t)][min(k,t)])
                    for t in range(N-1) if t!=k),ZERO)).a for k in range(N-1))
    return E

def run():
    window=I([left,right])
    curvature=evaluate(window,box=True,what="hessian")
    gradient=evaluate(window,what="gradient")
    assert curvature>I("1.3") and gradient.b<curvature*radius
    # The minimizer over the ball is interior: along its boundary the radial
    # gradient is >= curvature*radius^2-gradient*radius > 0.
    # Strong convexity bounds the branch minimum gap below its center value.
    correction = I([0,(gradient**2/(2*curvature)).b])
    print("Gershgorin lower bound",curvature)
    print("Gradient norm",gradient)
    print("Center-to-minimum energy correction",correction)
    gaps = []
    for value,sense in [(left,1),(right,-1)]:
        d=I(value)
        gap=evaluate(d)-evaluate(d,uniform=True)-correction
        print("E_min-E_uniform at",value,gap)
        assert (sense*gap).a>0
        gaps.append(gap)
    slope=evaluate(window,box=True,what="length")-evaluate(window,uniform=True,what="length")
    print("Derivative of gap throughout window",slope)
    assert slope.b<0
    # The mean value theorem from either endpoint gives an outer enclosure.
    # Intersect the two enclosures. No interpolation model is assumed.
    from_left = I(left) - gaps[0]/slope
    from_right = I(right) - gaps[1]/slope
    cross = I([max(from_left.a, from_right.a), min(from_left.b, from_right.b)])
    assert cross.a > I("2.59893175937") and cross.b < I("2.59893175940")
    dist = (gradient/curvature).b
    center_wide = N+cross-sum(center,ZERO)
    wide = center_wide + I([-1,1])*iv.sqrt(I(31))*dist
    assert I("3.2934875") < wide.a and wide.b < I("3.2934879")
    print("Crossing enclosed by mean value theorem:",cross)
    print("Longest bond at crossing:",wide)
    print("All sign checks passed.")
def fixed_gap():
    # Exact check on the slice D=3.29 and L=34.59893, confining the
    # local constrained minimizer. The central bond enforces total length.
    L=I("34.59893")
    D=I("3.29")
    left15=list(map(I, """0.975624718245 1.028037972807 1.004344816603
    1.015545966051 1.009155686578 1.013041678706 1.010469173294
    1.012257269551 1.010946883336 1.011945653205 1.011152475847
    1.011805553232 1.011246929408 1.011742849241 1.011285011353""".split()))
    b=left15+[L-D-2*sum(left15,ZERO)]+left15[::-1]
    d=L-N
    mu=evaluate(d,box=True,what="hessian",bonds=b)
    g=evaluate(d,what="tangent",bonds=b)
    assert g.b<mu*radius and mu>1
    eps=I([0,(g**2/(2*mu)).b])
    gap=evaluate(d,bonds=b)-evaluate(d,uniform=True)-eps
    print("Slice D=3.29, L=34.59893: lower Hessian bound",mu)
    print("Slice projected gradient",g)
    print("Slice E_min-E_uniform",gap)
    assert gap.a>0

def whole_tube():
    # For each D in this window, construct the feasible center b0+u*w with sum(w)=1.
    # Bound its tangent gradient via P H w on the straight feasible shift.
    d=I(["2.59893",right])
    D=I(["3.28","3.31"])
    first=list(map(I,"""0.02716598 0.03543544 0.03141291 0.03297299
        0.03220532 0.03257998 0.03238194 0.03248625 0.03243071
        0.03245865 0.03244628 0.03244945 0.03245167 0.03244628
        0.03245341""".split()))
    w=first+[1-2*sum(first,ZERO)]+first[::-1]
    total=abs(N+d-D-sum(center,ZERO)).b
    r=total*max(x.b for x in w)
    h=evaluate(d,box=True,what="response",width=r,direction=w)
    g=evaluate(d,what="tangent")+total*h
    mu=evaluate(d,box=True,what="hessian",width=I("0.001"))
    # The constrained ball of this radius stays within the larger cube.
    error=(g/mu).b
    assert mu>0 and error+r<I("0.001")
    print("Tube shift bound",r)
    print("Tube norm of P H w bound",h)
    print("Tube lower Hessian bound",mu)
    print("Tube max coordinate error relative to common center",error+r)
    print("Tube lower profile curvature",mu/(N-1))

def narrow_tube():
    # For each D in this window, construct the feasible center b0+u*1.
    # Bound its tangent gradient via P H 1 along a straight line.
    d=I(["2.59893",right])
    D=I(["3.29","3.297"])
    shift=(N+d-D-sum(center,ZERO))/(N-1)
    r=abs(shift).b
    h=evaluate(d,box=True,what="response",width=r)
    g=evaluate(d,what="tangent")+r*h
    mu=evaluate(d,box=True,what="hessian",width=I("0.001"))
    # The constrained ball of this radius stays within the larger cube.
    error=(g/mu).b
    assert mu>0 and error+r<I("0.001")
    print("Tube shift bound",r)
    print("Tube norm of P H 1 bound",h)
    print("Tube lower Hessian bound",mu)
    print("Tube max coordinate error relative to common center",error+r)
    print("Tube lower profile curvature",mu/(N-1))

if __name__=="__main__":
    run()
    fixed_gap()
    narrow_tube()
    whole_tube()
