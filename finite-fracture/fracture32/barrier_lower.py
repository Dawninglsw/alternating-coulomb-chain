"""Certify a lower bound on the fixed-length configuration-space barrier.

Place alongside branch.py and short_gap_support.py and run with
Python 3 + mpmath 1.3.0. The candidate is rational; no optimizer is used.
"""
from fractions import Fraction as Q
import branch
import short_gap_support as support

R0 = '1.8023554866445'
FIRST = ('1.0243352342996 1.0751466083463 1.0529127131666 '
         '1.0630440757466 1.0574831491059 1.0607448301534 '
         '1.0586584451409 1.0600652231217 1.0590624543403 '
         '1.0598085148224 1.0592286030931 1.0596974620317 '
         '1.0593024925952 1.0596490183259 1.0593317103292')
KAPPA = Q(1,1000)

def certify():
    # Length and threshold for the first maximum both increase by L-L0.
    # The short reference bonds are fixed, so R(L)=L-sum(short).
    assert support.L0 == Q('34.59893175') and support.L1 == Q('34.59893177')
    cap = Q(R0)+support.L1-support.L0
    row = ' '.join([R0, R0, R0, FIRST])
    cap_default = support.M
    try:
        support.M = cap
        support_lower = support.check(row)
    finally:
        support.M = cap_default
    first = list(map(Q, FIRST.split()))
    short = first+[support.L0-Q(R0)-2*sum(first)]+first[::-1]
    assert len(short)==31 and all(0 < x < cap for x in short)
    # F_i''(d)-kappa still changes sign at most once from + to -,
    # because d^8 [F_i''(d)-kappa] strictly decreases. It is enough
    # to check positivity at the cap for the quadratic tangent bound.
    quadratic = max(KAPPA*(cap-x)**2/2 for x in short)
    assert support_lower > quadratic
    print("All short-bond quadratic supports have kappa >=",KAPPA)
    print("Smallest verified support margin after quadratic subtraction >",
          (10**9*(support_lower-quadratic)).__floor__()/10**9)
    V = branch.I
    b=[V(x.numerator)/x.denominator for x in short]
    d0 = V('2.59893175')
    d1 = V('2.59893177')
    window = V([d0.a,d1.b])
    assert branch.c.a > V(support.c_lo.numerator)/support.c_lo.denominator
    # The kernel differentiates with the wide bond determined by the length.
    # On the cut the wide bond is fixed, so only the mean-zero short
    # gradient contributes. Complete the square against the kappa supports.
    gradient = branch.evaluate(window,bonds=b,what='tangent')
    residual=(gradient**2 / (2*V('0.001'))).b
    at_left=branch.evaluate(d0,bonds=b)-branch.evaluate(d0,uniform=True)
    slope=branch.evaluate(window,bonds=b,what='length')-branch.evaluate(window,uniform=True,what='length')
    cut=at_left+V([0,(d1-d0).b])*slope-residual
    print("Reference difference at left endpoint:",at_left)
    print("Derivative of reference minus uniform energy across J:",slope)
    print("Projected gradient norm bounded by:",gradient.b)
    print("Worst-case energy loss from gradient:",residual)
    print("Universal cut energy minus uniform, lower bound:",cut.a)
    assert cut.a > V('0.03466953612')
    at_coexistence = at_left + (V(['2.59893175937','2.59893175940'])-d0)*slope-residual
    print("Cut energy minus uniform at certified coexistence, lower bound:", at_coexistence.a)
    assert at_coexistence.a > V('0.03466953651')

if __name__=='__main__':
    certify()
