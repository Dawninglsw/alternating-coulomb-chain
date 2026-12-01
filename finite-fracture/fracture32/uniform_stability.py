"""Uniform-state harmonic threshold, in natural-length and per-cell energy units."""
from mpmath import iv

iv.dps = 35
I = iv.mpf


def zeta_three():
    # Integral-test remainder for the monotone function x^(-3).
    count = 16384
    terms = sum((I(1) / k**3 for k in range(1, count + 1)), I(0))
    return terms + I([(I(1) / (2 * (count + 1)**2)).a,
                      (I(1) / (2 * count**2)).b])


def run():
    c = iv.ln(2) / (6 * iv.pi**6 / 945)
    odd3 = (1 - I(1)/8) * zeta_three()
    odd8 = (1 - I(1)/256) * iv.pi**8 / 9450
    threshold_spacing = (42 * c * odd8 / (2 * odd3)) ** (I(1)/5)
    harmonic_strain = 100 * (threshold_spacing - 1)
    total_at_crossing = I(['2.59893175937', '2.59893175940'])
    mean = 1 + total_at_crossing / 32
    stiffness = 42 * c * odd8 / mean**8 - 2 * odd3 / mean**3
    separation = harmonic_strain - 100 * total_at_crossing / 32
    assert I('17.79099142') < harmonic_strain < I('17.79099145')
    assert I('9.66932') < separation < I('9.66935')
    assert I('0.88973070') < stiffness < I('0.88973073')
    print('Uniform harmonic threshold, strain (%)', harmonic_strain)
    print('Separation from equilibrium switch (percentage points)', separation)
    print('Least uniform stiffness at coexistence, bond coordinates', stiffness)


if __name__ == '__main__':
    run()
