"""Independent Hurwitz-sum check of the crossing. Python 3, mpmath 1.3."""
from fractions import Fraction as Q
from functools import lru_cache
from math import factorial, prod
from mpmath import iv

iv.dps = 48
I = iv.mpf
ZERO = I(0)
N = 32
K = 22
BERNOULLI = tuple(map(Q, (
    "1/6", "-1/30", "1/42", "-1/30", "5/66", "-691/2730", "7/6",
    "-3617/510", "43867/798", "-174611/330", "854513/138", "-236364091/2730")))
HALF = tuple(map(Q, """0.9755300016608377 1.0279144607207762 1.0042353082260809
1.0154310294376823 1.0090434195155897 1.0129281099019969 1.0103562917579625
1.0121440266370936 1.0108338323470025 1.0118325061605364 1.0110393708110652
1.0116924380704981 1.0111338057207129 1.0116297450511211 1.0111718816295163
1.0116116235936270""".split()))
BONDS = HALF + HALF[-2::-1]
C = 945*iv.ln(2)/(6*iv.pi**6)

def enclose(value):
    return I(value.numerator)/value.denominator

@lru_cache(None)
def coefficients(p):
    return tuple(enclose(b*prod(range(p, p+2*j-1))/factorial(2*j))
                 for j,b in enumerate(BERNOULLI, start=1))

def hurwitz(p, a):
    # p=1 denotes the finite part after subtraction of the harmonic log at infinity.
    # Apply Euler--Maclaurin on [a+K,infinity), including B_24.
    # The periodic-B_24 remainder is <= the magnitude of this last correction
    # by the Fourier bound sup |B_24({t})| <= |B_24|.
    x = a+K
    total = sum((1/(a+j)**p for j in range(K)), ZERO)
    total += -iv.ln(x) if p==1 else 1/((p-1)*x**(p-1))
    total += 1/(2*x**p)
    terms = coefficients(p)
    power = 1/x**(p+1)
    for b in terms:
        last = b*power
        total += last
        power /= x*x
    return total+I([-1,1])*abs(last)

def pair(L, z, q, mode):
    if mode == "energy":
        h = hurwitz(1,z)+hurwitz(1,1-z)
        r = hurwitz(6,z)+hurwitz(6,1-z)
        return q*h/L + C*r/L**6
    if mode == "gradient":
        h = hurwitz(2,1-z)-hurwitz(2,z)
        r = hurwitz(7,1-z)-hurwitz(7,z)
        return q*h/L**2 + 6*C*r/L**7
    if mode == "hessian":
        h = hurwitz(3,z)+hurwitz(3,1-z)
        r = hurwitz(8,z)+hurwitz(8,1-z)
        return 2*q*h/L**3 + 42*C*r/L**8
    raise ValueError(mode)

def intervals(delta, radius=Q(0)):
    # Keys are exact rationals; values returned are directed enclosures.
    L = Q(N)+delta
    Liv = enclose(L)
    memo = {}
    def kernel(r, n, mode):
        # Use reflection, including the orientation of the first derivative.
        flip = 2*r>L
        a = (L-r if flip else r)/L
        span = n*radius/L
        sign = -1 if flip and mode=="gradient" else 1
        key = a, span, n%2, mode
        if key not in memo:
            t = enclose(a) + I([-1,1])*enclose(span)
            assert t.a>0 and t.b<1
            memo[key] = pair(Liv, t, (-1)**n, mode)
        return sign*memo[key]
    return kernel

def certificate_at(delta):
    kernel = intervals(delta)
    L = N+delta
    positions = [Q(0)]
    for b in BONDS:
        positions.append(positions[-1]+b)
    # 31 independent bond coordinates, with the last gap set by L.
    gap = ZERO
    gradient = [ZERO]*(N-1)
    for i in range(N):
        for j in range(i+1,N):
            r = positions[j]-positions[i]
            n = j-i
            gap += kernel(r,n,"energy") - kernel(n*L/N,n,"energy")
            gp = kernel(r,n,"gradient")
            for k in range(i,j):
                gradient[k] += gp
    norm2 = sum((abs(g)**2 for g in gradient),ZERO)
    return gap,norm2

def curvature_at(delta,rad=Q("0.0000001")):
    kernel = intervals(delta,rad)
    hessian = [[ZERO for _ in BONDS] for _ in BONDS]
    for i in range(N-1):
        r = Q(0)
        for j in range(i+1,N):
            r+=BONDS[j-1]
            value = kernel(r,j-i,"hessian")
            for k in range(i,j):
                for l in range(i,k+1):
                    hessian[k][l] += value
    return min((row[i]-sum((abs(hessian[max(i,k)][min(i,k)])
                              for k in range(N-1) if k!=i),ZERO)).a
               for i,row in enumerate(hessian))

def run():
    # Identify the interior stationary points in this certificate with the
    # unique ones in branch.py. Both cubes use the same independent bonds.
    # The Hurwitz kernel itself has no dependency on that Taylor code.
    reference_half = tuple(map(Q, """0.975530002004 1.027914461728 1.004235310537
    1.015431030161 1.009043418692 1.012928109412 1.010356291535 1.012144026460
    1.010833832067 1.011832505862 1.011039370663 1.011692437682
    1.011133805618 1.011629744646 1.011171881531 1.011611623189""".split()))
    assert len(reference_half) == len(HALF) == N // 2
    offset = max(abs(a-b) for a, b in zip(HALF, reference_half))
    assert offset + Q("0.0000001") < Q("0.00001")
    endpoints = (("2.598931759387105339131040", 1),
                 ("2.598931759387105339131042", -1))
    radius = I("0.0000001")
    for label, expected_sign in endpoints:
        delta = Q(label)
        mu = curvature_at(delta)
        gap,norm2 = certificate_at(delta)
        gradient = iv.sqrt(norm2)
        assert mu > I("1.4449") and gradient.b < mu*radius
        true_gap = gap-I([0,(norm2/(2*mu)).b])
        assert (expected_sign*true_gap).a > 0
        print(label, "mu", mu, "gradient", gradient, "gap", true_gap, flush=True)
    print("Independent endpoint signs passed.")

if __name__=="__main__":
    run()
