"""Exact rational checks for the N=32 single-gap tension bounds."""
from fractions import Fraction as Q

DELTA = Q(926, 1000)
CAP = Q(8, 5)
C_LO = Q(11355, 100000)
C_HI = Q(11356, 100000)


def attraction_lower(gap, minimum):
    return gap**-2 - 2 * (gap + minimum)**-2 + (gap + 2 * minimum)**-2


def repulsion_upper(gap, minimum, shifted=True):
    x = gap + minimum / 2 if shifted else gap
    y = gap + minimum if shifted else gap
    return 6 * C_HI * (gap**-7 + x**-6 / (3 * minimum)
                       + y**-5 / (30 * minimum**2))


def side_upper_terms(cap, minimum, pairs):
    # 1 - e^(-cap*t) + e^(-(cap+minimum)*t) - ... + e^(-pairs*(cap+minimum)*t)
    return ([(j * (cap + minimum), 1) for j in range(pairs + 1)]
            + [(j * (cap + minimum) + cap, -1) for j in range(pairs)])


def wide_tension_upper(gap, cap, minimum):
    terms = side_upper_terms(cap, minimum, 15)
    return sum(si * sj / (gap + i + j)**2
               for i, si in terms for j, sj in terms)


def check_constants():
    # log(2)=2*atanh(1/3); bound the rest by its geometric majorant.
    log2_lo = 2 * sum(Q(1, (2*j + 1)*3**(2*j+1)) for j in range(10))
    log2_hi = log2_lo + 2 * Q(1, 21 * 3**21) / (1 - Q(1, 9))
    # Decreasing series, sum beyond n=10 bounded by integral from 10.
    zeta6_lo = sum(Q(1, n**6) for n in range(1, 11))
    zeta6_hi = zeta6_lo + Q(1, 5 * 10**5)
    assert C_LO < log2_lo / (6*zeta6_hi) < log2_hi / (6*zeta6_lo) < C_HI
    assert DELTA**5 < 6 * C_LO


def check_tensions():
    small = Q(9, 10)
    ratio = CAP / small
    relative_repulsion = ratio**-7 + ratio**-6 / 3 + ratio**-5 / 30
    small_margin = 6 * C_LO * (1 - relative_repulsion) - small**5
    assert small_margin > Q(701, 10000)
    positive_margin = attraction_lower(CAP, small) - repulsion_upper(CAP, small, False)
    assert positive_margin > Q(114, 1000)
    lower = min(attraction_lower(Q(i + 1, 1000), DELTA)
                - repulsion_upper(Q(i, 1000), DELTA) for i in range(1080, 1600))
    upper = wide_tension_upper(Q(13, 4), CAP, DELTA)
    assert lower > Q(5892413, 100000000)
    assert upper < Q(5859966, 100000000)
    print("small-gap exchange: > 0.0701 / m^7")
    print("wide-gap force at bootstrap endpoint: > 0.114")
    print("inner tension on [1.08,1.60]: > 0.05892413")
    print("wide tension on [3.25,infinity): < 0.05859966")


def check_integrated_clipping():
    p = Q(589, 10000)
    # Outward-floor the derivative lower bound before each integral increment.
    units = 10**12
    accumulated = 0
    smallest = None
    for i in range(1080, 3550):
        lo = attraction_lower(Q(i+1,1000),DELTA)-repulsion_upper(Q(i,1000),DELTA)-p
        rate = (lo*units).__floor__()
        if i >= 1600:
            bound = accumulated + min(0,rate)
            smallest = bound if smallest is None else min(smallest, bound)
        accumulated += rate
    margin = Q(smallest, 1000*units)
    assert margin > Q(26,1000)
    print("net tilted-energy gain upon clipping every inner gap in [1.60,3.55]: > 0.026")


def check_two_wide_gaps():
    x = CAP
    h = DELTA
    coulomb = 2 * (x**-3 - 2*(x+h)**-3 + (x+2*h)**-3)
    repulsion = 42*C_HI*(x**-8 + 2*x**-7/(7*h) + x**-6/(42*h**2))
    assert coulomb - repulsion > Q(11496, 100000)
    print("stationary point with two gaps >= 1.60: relative translation has negative curvature")
    print("one-interface curvature margin at 1.60: > 0.11496")


def check_curvature():
    B = Q(108, 100)
    coulomb_weighted_norm = 2*B**5 + 4*B**8*((2*B)**-3
                                               + 1/(2*DELTA*(2*B)**2))
    mu_lower = (42*C_LO - coulomb_weighted_norm)/B**8
    assert mu_lower > Q(128, 1000)
    def zeta_upper(n):
        return sum(Q(1, j**n) for j in range(1, 11)) + Q(1, (n-1)*10**(n-1))
    # Absolute row sums after setting the wide-gap variation to zero.
    upper = 42*C_HI*zeta_upper(6)/DELTA**8 + (4*zeta_upper(3)-2)/DELTA**3
    assert upper < 15
    print("inner Hessian: 0.128 I < H < 15 I")


def check_parameter_rectangle():
    mu = Q(128,1000)
    K = 15
    h = DELTA
    x = Q(325,100) + h
    q = 4*(x**-3 + 1/(2*h*x**2)) + 42*C_HI/h**2*(x**-6 + 1/(5*h*x**5))
    assert q < Q(19,100)
    a = Q(195,100)
    assert a*a > K/(31*mu)
    radius_D = Q(1,100)
    radius_L = Q(1,1000)
    inner_displacement = a*(radius_L+radius_D) + q/mu*radius_D
    pressure_displacement = Q(K,31)*(radius_L+radius_D)+a*q*radius_D
    assert inner_displacement + Q(4,1000) < Q(49,1000)
    assert Q(28,1000)-pressure_displacement > 0
    assert Q(48,1000)+pressure_displacement < Q(589,10000)
    assert Q(3459893,100000)+radius_L - (Q(329,100)-radius_D) -30*h < Q(355,100)
    print("global fixed-slice uniqueness throughout |D-3.29|<=0.01, |L-34.59893|<=0.001")


def check_fixed_slice():
    # Integer lengths in units of 10^-8. The mirrored, exactly feasible point is
    # only a trial; the inequalities below do not depend on how it was found.
    scale = 10**8
    left = [97562472, 102803797, 100434482, 101554597, 100915569,
            101304168, 101046917, 101225727, 101094688, 101194565,
            101115248, 101180555, 101124693, 101174285, 101128501]
    inner = left + [101172472] + left[::-1]
    bonds = inner + [329000000]
    assert sum(bonds) == 3459893000
    assert min(inner) > 97500000 and max(inner) < 102900000

    n_terms = 128  # even; indices 0..127 and 0..128 bound both sides
    unit = 10**16
    inv2_numerator = scale**2 * unit
    inv7_numerator = scale**7 * unit
    intervals = []
    for j, gap in enumerate(inner):
        left_dist, right_dist = [0], [0]
        for k in range(1, n_terms + 1):
            left_dist.append(left_dist[-1] + bonds[(j-k) % 32])
            right_dist.append(right_dist[-1] + bonds[(j+k) % 32])
        low2, high2, low7, high7 = 0, 0, 0, 0
        for i, dl in enumerate(left_dist):
            for k, dr in enumerate(right_dist):
                dist = gap + dl + dr
                dist2 = dist * dist
                sign = -1 if (i + k) % 2 else 1
                term = sign * inv2_numerator // dist2
                if max(i, k) < n_terms:
                    low2 += term
                high2 += term + 1
                seven = inv7_numerator // (dist**7)
                low7 += seven
                high7 += seven + 1
        # Omitted positive terms grouped by i+k >= n_terms+1.
        repulsion_tail = 1 / (5 * DELTA**7 * (n_terms+1)**5)
        lo = Q(low2, unit) - 6*C_HI*(Q(high7, unit)+repulsion_tail)
        hi = Q(high2, unit) - 6*C_LO*Q(low7, unit)
        intervals.append((lo,hi))

    low = min(lo for lo,hi in intervals)
    high = max(hi for lo,hi in intervals)
    lower_print, upper_print = Q("0.0376137447"), Q("0.0377401383")
    assert lower_print <= low <= high <= upper_print
    print("Absolute trial tensions enclosed in [0.0376137447, 0.0377401383].")
    p0 = Q(3768,100000)
    eps = Q(8,100000)
    assert p0-eps < low < high < p0+eps
    # r <= sqrt(31)*eps. Use sqrt(31)<6 for distances, cancel it for mean pressure.
    mu = Q(128,1000)
    dist_bound = 6*eps/mu
    assert dist_bound < Q(4,1000)
    assert Q(min(inner), scale)-dist_bound > DELTA
    assert Q(max(inner), scale)+dist_bound < Q(108,100)
    pressure_error = eps + 15*eps/mu
    assert Q(28,1000) < p0-pressure_error < p0+pressure_error < Q(48,1000)
    print("true common tension at fixed L=34.59893, D=3.29: (0.028, 0.048)")
    assert Q(sum(inner),scale) - 30*DELTA < Q(353,100)
    print("fixed-slice minimizer unique among all positive remaining gaps")


if __name__ == "__main__":
    check_constants()
    check_tensions()
    check_curvature()
    check_two_wide_gaps()
    check_integrated_clipping()
    check_fixed_slice()
    check_parameter_rectangle()
