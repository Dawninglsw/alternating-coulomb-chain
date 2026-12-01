"""Exact endpoint checks for the capped-gap inequality and the two-gap exclusion."""
from fractions import Fraction as Q
from functools import lru_cache

M = Q(8, 5)
H = Q(168, 155)
h = 1 + Q(259893177, 3200000000)
c_lo, c_hi = Q(113555, 10**6), Q(113556, 10**6)
ln2_hi = Q(693148, 10**6)
unit = 10**12
r_grid = 100

@lru_cache(None)
def integral_minorant(p):
    """Lower I(p/r_grid) by 13*21 positive beta differences, rounded downward."""
    assert p > r_grid
    scaled_sum = 0
    for j in range(21):
        # beta(j*r+1,1), beta((j+1)*r,1).
        a = Q(j*p + r_grid, r_grid)
        b = Q((j+1)*p, r_grid)
        left, right = 1 / a, 1 / b
        for k in range(13):
            left *= (k+1)/(a+k+1)
            right *= (k+1)/(b+k+1)
            assert left >= right
            term = Q(k+1, 2**(k+2)) * (left-right)
            scaled_sum += (term * unit).__floor__()
    return Q(scaled_sum, unit)

def check_constants_and_short_bonds():
    ln_lo = sum(2*Q(1,3)**(2*j+1)/(2*j+1) for j in range(12))
    ln_hi = ln_lo + 2*Q(1,3)**25/(25*(1-Q(1,9)))
    z6_lo = sum(Q(1,k**6) for k in range(1,21))
    z6_hi = z6_lo + Q(1,5*20**5)
    z3_hi = sum(Q(1,k**3) for k in range(1,11)) + Q(1,200)
    assert ln_hi < ln2_hi and c_lo < ln_lo/(6*z6_hi)
    assert ln_hi/(6*z6_lo) < c_hi
    H = Q(168,155)
    assert h <= H and 42*c_lo/H**8-7*z3_hi/(4*H**3)>0
    shape = M**-6 - H**-6 + 6*(M-H)/H**7
    assert shape > 0
    capped_bound = c_lo*shape-ln2_hi*(M-H)/H**2
    capped_bound += integral_minorant((M/H*r_grid).__floor__())/H
    assert capped_bound > Q(109,10**5)
    print('Capped-bond tangent inequality at H, M: F_H(M) > 0.00109')



def check_two_gaps():
    # Equal tensions rule out a shortest gap m<=0.9 in the presence of a wide gap.
    a = Q(9,10)
    r = M/a
    tension_margin = 6*c_lo*(1-r**-7-r**-6/3-r**-5/30)-a**5
    assert tension_margin > Q(7,100)
    # At each interface the attractive curvature exceeds the repulsive upper bound.
    attraction = 2*(M**-3-2*(M+a)**-3+(M+2*a)**-3)
    repulsion = 42*c_hi*(M**-8+2*M**-7/(7*a)+M**-6/(42*a*a))
    assert attraction - repulsion > Q(1,10)
    print("Two-gap curvature margin at D=1.6 (exact rational):", attraction-repulsion)

if __name__ == '__main__':
    check_constants_and_short_bonds()
    check_two_gaps()
