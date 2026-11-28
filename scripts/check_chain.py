"""Reproduce finite-period energy and curvature checks with the Python standard library.

Run: python scripts/check_chain.py

The gaps have mean one. Energy is in units of B*rho**q, and
lambda=(A/B)*rho**(p-q). A positive shell m counts each pair once.
Integer-exponent energy, threshold and finite-cell Fourier enclosures use only
fractions and integers. The last two checks use floating-point differences.
"""

from collections import Counter
from fractions import Fraction as F
import math


SCALE = 10**18


def enclose_sum(values):
    """Round each exact rational outwards to a fixed grid before accumulating."""
    lo = hi = 0
    for value in values:
        scaled = value * SCALE
        lower = scaled.numerator // scaled.denominator
        lo += lower
        hi += lower + int(scaled.denominator != 1)
    return F(lo, SCALE), F(hi, SCALE)


def endpoints(interval, places=9):
    """Format an outward-rounded decimal enclosure, including negative values."""
    scale = 10**places

    def format_integer(n):
        whole, part = divmod(abs(n), scale)
        return f"{'-' if n < 0 else ''}{whole}.{part:0{places}d}"

    lower, upper = interval
    return f"[{format_integer(math.floor(lower * scale))}, " \
           f"{format_integer(math.ceil(upper * scale))}]"


def odd_sum(s, terms=256):
    """Rational bounds for O(s)=sum_{k>=0}(2k+1)^(-s), integer s>=2.

    The midpoint approximation on [2k,2k+2] underestimates the integral
    average by at most sup|f''|/6. Sum these errors by the integral test.
    """
    assert isinstance(s, int) and s >= 2 and terms >= 1
    lower, upper = enclose_sum(F(1, (2*k + 1)**s) for k in range(terms))
    start = 2*terms
    integral = F(1, 2*(s-1)*start**(s-1))
    second_derivatives = s*(s+1) * (
        F(1, start**(s+2)) + F(1, 2*(s+1)*start**(s+1))
    )
    return lower + integral - second_derivatives/6, upper + integral


def shell_offsets(gaps):
    """Count the exact deviations of every r-bond distance from r."""
    period = len(gaps)
    assert period >= 2 and period % 2 == 0
    assert min(gaps) > 0 and sum(gaps) == period
    prefix = [F(0)]
    for gap in gaps * 2:
        prefix.append(prefix[-1] + gap)
    return [Counter(prefix[i+r] - prefix[i] - r for i in range(period))
            for r in range(period)]


def energy_interval(gaps, p, q, coupling, shells):
    """Enclose the infinite energy difference by direct shell averages.

    For all m and starting sites, write distance m+d with |d|<=D.
    The cyclic mean of d is zero. Taylor's theorem bounds the omitted
    mean excess at exponent s by s(s+1)*D^2/(2*(m-D)^(s+2)).
    Integrating from the last retained m gives (s/2)*D^2/(m-D)^(s+1).
    This applies to the difference even when q<=1.
    """
    assert isinstance(p, int) and isinstance(q, int) and p > q > 0
    assert coupling >= 0
    offsets = shell_offsets(gaps)
    period = len(gaps)
    span = max(abs(d) for counts in offsets for d in counts)
    assert shells > span

    def shells_of_energy():
        for m in range(1, shells+1):
            counts = offsets[m % period]
            if len(counts) == 1:
                continue  # The only deviation must be zero.

            def excess(s):
                average = sum(count * (m + d)**(-s) for d, count in counts.items())
                return average/period - F(1, m**s)

            yield coupling * excess(p) + (-1)**m * excess(q)

    lower, upper = enclose_sum(shells_of_energy())

    def tail(s):
        return F(s, 2) * span**2 / (shells-span)**(s+1)

    # All repulsive excesses are nonnegative by convexity. Alternating
    # excesses have either sign, so their whole absolute tail is retained.
    return lower - tail(q), upper + coupling*tail(p) + tail(q)


def integer_thresholds(p, q):
    rep_lo, rep_hi = odd_sum(p+2)
    att_lo, att_hi = odd_sum(q+2)
    factor = F(q*(q+1), p*(p+1))
    dimer = (factor*att_lo/rep_hi, factor*att_hi/rep_lo)
    dense = tuple(F(q, p)*v for v in odd_sum(q+1))
    normalizer = odd_sum(p+1)
    refined = (dense[0]/normalizer[1], dense[1]/normalizer[0])
    return dimer, dense, refined


def coulomb_void_threshold(p):
    """For q=1 use log(2)=2*atanh(1/3), with a geometric majorant for the tail."""
    terms = 24
    lower = sum(F(2, (2*j+1)*3**(2*j+1)) for j in range(terms))
    upper = lower + F(2, (2*terms+1)*3**(2*terms+1))*F(9, 8)
    odd_lo, odd_hi = odd_sum(p)
    factor = (1 - F(1, 2**p)) / p
    return factor*lower/odd_hi, factor*upper/odd_lo


def independent_void_interval():
    """Use two distances and alternating tails of the original potentials (S4)."""
    n, cutoff = 64, 8192
    a, coupling = F(15, 16), F(2, 25)

    def partial_sums():
        for m in range(1, cutoff+1):
            h, r = divmod(m, n)
            near = h*n + r*a
            far = near + n*(1-a)

            def potential(distance):
                return coupling/distance**6 + F((-1)**m)/distance

            yield ((n-r)*potential(near) + r*potential(far))/n - potential(F(m))

    lower, upper = enclose_sum(partial_sums())
    # For even cutoff each original alternating charge tail lies in [-next, 0].
    rep_tail = coupling/(5*cutoff**5)
    return (lower - 1/(a*(cutoff+1)) - rep_tail,
            upper + F(1, cutoff+1) + rep_tail/a**6)


def cosine_grid(period):
    """Enclose cos(2*pi*j/period) on an integer grid by exact half angles."""
    if period < 2 or period & (period-1):
        raise ValueError("The Fourier check uses a power-of-two period.")
    half = [(SCALE, SCALE), (-SCALE, -SCALE)]  # Angles 0, pi.
    while 2*(len(half)-1) < period:
        quarter = []
        for lo, hi in half:
            # For theta in [0,pi], cos(theta/2)=sqrt((1+cos(theta))/2).
            lower = math.isqrt(SCALE*(SCALE+lo)//2)
            numerator = SCALE*(SCALE+hi)
            upper = math.isqrt(numerator//2)
            upper += int(2*upper**2 < numerator)
            quarter.append((lower, upper))
        half = quarter + [(-hi, -lo) for lo, hi in reversed(quarter[:-1])]
    return half + half[-2:0:-1]


def check_all_modes(period, p, q, coupling, cutoff):
    """Compute full displacement Hessian eigenvalues directly from real-space shells."""
    cosines = cosine_grid(period)

    def weights(r):
        for m in range(r or period, cutoff+1, period):
            yield (coupling*p*(p+1)/m**(p+2)
                   + F((-1)**m*q*(q+1), m**(q+2)))

    residue_weights = [enclose_sum(weights(r)) for r in range(period)]
    tail = 4*(coupling*p/cutoff**(p+1) + F(q, cutoff**(q+1)))
    modes = []
    for j in range(1, period//2+1):  # Conjugate modes have identical eigenvalues.
        lower = upper = F(0)
        for r, weight in enumerate(residue_weights):
            cos_lo, cos_hi = cosines[(j*r) % period]
            phases = (F(SCALE-cos_hi, SCALE), F(SCALE-cos_lo, SCALE))
            products = [w*phase for w in weight for phase in phases]
            lower += 2*min(products)
            upper += 2*max(products)
        modes.append((lower-tail, upper+tail))
    smallest = min(v[0] for v in modes), min(v[1] for v in modes)
    assert smallest[0] > 0
    print(f"  N={period}, {period-1} nontranslation modes, minimum eigenvalue",
          endpoints(smallest))


def finite_difference(p, q, coupling, h, cutoff):
    """Second difference from the two actual distances of each odd shell."""
    def power_difference(m, s):
        return math.fsum(((m-h)**(-s), (m+h)**(-s), -2*m**(-s)))

    return math.fsum(coupling*power_difference(m, p) - power_difference(m, q)
                     for m in range(1, cutoff+1, 2)) / h**2


def check_curvature(p, q, coupling):
    cutoff = 8192
    h = 1/64
    coarse = finite_difference(p, q, coupling, h, cutoff)
    fine = finite_difference(p, q, coupling, h/2, cutoff)
    richardson = (4*fine - coarse)/3

    def hessian_component(s):
        return s*(s+1)*math.fsum(m**(-s-2) for m in range(1, cutoff+1, 2))

    analytic = coupling*hessian_component(p) - hessian_component(q)
    # This absolute series bound is independent of the finite-difference error.
    tail = coupling*p*cutoff**(-p-1) + q*cutoff**(-q-1)
    error = abs(richardson - analytic)
    assert error < 2e-6 and abs(analytic) > tail + 2e-6
    print(f"  p={p:g} q={q:g} lambda={coupling:g}  FD={richardson:+.9f}  "
          f"H(cutoff)={analytic:+.9f}  |FD-H|={error:.2e}  H tail<={tail:.2e}")


def main():
    if not __debug__:
        raise SystemExit("Run without -O or -OO so that every numerical check is active.")
    print("Exact rational enclosures; energies are E(chain)-E(uniform) per particle.")
    dimer, dense, refined = integer_thresholds(2, 1)
    print("p=2 q=1 dimer curvature threshold ", endpoints(dimer))
    print("p=2 q=1 basic dense threshold     ", endpoints(dense))
    print("p=2 q=1 refined dense threshold   ", endpoints(refined))
    print("p=2 q=1 void lower threshold      ", endpoints(coulomb_void_threshold(2)))
    assert float(dense[0]) < math.pi**2/16 < float(dense[1])
    assert dimer[1] < refined[0] < refined[1] < dense[0]

    dimer_gaps = [F(7, 8), F(9, 8)]
    negative = energy_interval(dimer_gaps, 2, 1, F(1, 4), 128)
    assert negative[1] < 0
    print("p=2 q=1 lambda=1/4, period 2, energy", endpoints(negative))

    gaps = [F(3, 4), F(7, 4), F(1, 2), F(5, 4), F(5, 4), F(1, 2)]
    # Test rigidity at the irrational boundary C=O(2)/2. The energy excess
    # increases with lambda, so enclose it at both endpoints for C.
    low = energy_interval(gaps, 2, 1, dense[0], 128)
    high = energy_interval(gaps, 2, 1, dense[1], 128)
    mad = sum(abs(g-1) for g in gaps) / len(gaps)
    rigidity = tuple(v*mad**2/4 for v in dense)  # O(2) * mad^2 / 8.
    assert low[0] > rigidity[1]
    print("p=2 q=1 lambda=C, period 6, energy", endpoints((low[0], high[1])))
    print("  theorem's rigidity lower bound", endpoints(rigidity))
    low = energy_interval(gaps, 2, 1, refined[0], 128)
    high = energy_interval(gaps, 2, 1, refined[1], 128)
    rigidity = tuple(v*mad**2/4 for v in refined)  # T*q*(p-q)*mad^2/8.
    assert low[0] > rigidity[1]
    print("p=2 q=1 lambda=H, period 6, energy", endpoints((low[0], high[1])))
    print("  refined theorem's rigidity lower bound", endpoints(rigidity))

    # One large gap compensates 63 short gaps. At lambda=2/25 the dimer
    # has positive curvature, yet the following finite chain lowers energy.
    period = 64
    short = F(15, 16)
    void = [short]*(period-1) + [period - (period-1)*short]
    coupling = F(2, 25)
    dimer6, _, refined6 = integer_thresholds(6, 1)
    void6 = coulomb_void_threshold(6)
    void_energy = energy_interval(void, 6, 1, coupling, 256)
    independent = independent_void_interval()
    assert dimer6[1] < coupling < void6[0] < void6[1] < refined6[0]
    assert max(independent[0], void_energy[0]) < min(independent[1], void_energy[1]) < 0
    assert independent[1] < 0 and void_energy[1] < 0
    print("p=6 q=1 dimer curvature threshold ", endpoints(dimer6))
    print("p=6 q=1 refined dense threshold   ", endpoints(refined6))
    print("p=6 q=1 void lower threshold      ", endpoints(void6))
    print("p=6 q=1 lambda=2/25, period 64, energy", endpoints(void_energy))
    print("  independent potential-tail enclosure", endpoints(independent, 10))
    check_all_modes(period, 6, 1, coupling, 1024)

    print("Floating-point central differences in the dimer amplitude; 8192 shells.")
    check_curvature(2, 1, 0.25)
    check_curvature(2.4, 0.6, 0.6)
    print("PASS")


if __name__ == "__main__":
    main()
