"""Bound the largest excess energy on an explicit fixed-length path, for all Delta in J.

Run beside branch.py. The enclosing length window, periodic kernel, and the
ball of the certified single-crack minimizer are those of that certificate.
"""
import sys
from branch import N, I, ZERO, ONE, center, evaluate, left, right

window = I(["2.59893175937", "2.59893175940"]) if "--coexistence" in sys.argv else I([left, right])
length = N + window
target = I("0.03466953688") if "--coexistence" in sys.argv else I("0.0346700")
from barrier_lower import FIRST, R0
first = list(map(I, FIRST.split()))
seam = I(R0)
turn = first + [(N + I(left)) - seam - 2 * sum(first, ZERO)] + first[::-1]
uniform = [length / N] * (N - 1)
uniform_energy = evaluate(window, uniform=True)


def all_bonds(short):
    return list(short) + [length - sum(short, ZERO)]


def adverse_curvature(start, finish, shells=31):
    """Bound minus the second derivative along the whole affine segment."""
    a, b = all_bonds(start), all_bonds(finish)
    smallest = min(x.a for x in a + b)
    speed = [y - x for x, y in zip(a, b)]
    # The sum of the 32 exact speeds vanishes. Each partial sum therefore
    # has magnitude at most half the 1-norm (including shells spanning images).
    amplitude = sum((abs(v) for v in speed), ZERO).b / 2
    curvature = ZERO
    for i in range(N):
        low_start = low_end = move = ZERO
        for k in range(1, shells + 1):
            j = (i+k-1) % N
            low_start += a[j]
            low_end += b[j]
            move += speed[j]
            if k % 2:
                span = min(low_start.a, low_end.a)
                curvature += 2*abs(move)**2/span**3
    # For k>shells, sum k^-3 <= 1/(2*shells^2) even if all signs are kept.
    return (curvature + N * amplitude**2/(smallest**3 * shells**2)).b


def verify_segment(start, finish, start_at=0, ceiling=None):
    # For every fixed length, f'' >= -C. Subtracting the endpoint chord
    # costs at most C*h^2/8 on an interval of width h.
    from fractions import Fraction
    if ceiling is None:
        ceiling = target
    C = adverse_curvature(start, finish)
    energies = {}
    accepted = []

    def energy(t):
        if t not in energies:
            s = I(t.numerator)/t.denominator
            short = [(ONE - s)*a + s*b for a, b in zip(start, finish)]
            energies[t] = (evaluate(window, bonds=short) - uniform_energy).b
        return energies[t]

    def check(lo, hi, depth):
        span = hi-lo
        h = I(span.numerator)/span.denominator
        upper = (max(energy(lo), energy(hi)) + C*h*h/8).b
        if upper < ceiling:
            accepted.append(upper)
            return
        assert depth < 19, (lo, hi, upper)
        mid = (lo+hi)/2
        check(lo, mid, depth+1)
        check(mid, hi, depth+1)

    check(Fraction(start_at), Fraction(1), 0)
    print("adverse curvature", C, "cells", len(accepted), "peak upper", max(accepted), flush=True)
    return max(accepted)


def run():
    # No coordinate screening is used along the path.
    assert len(turn) == N-1 and all(x.a > 0 for s in (uniform, turn, center) for x in all_bonds(s))
    upper = max(verify_segment(uniform, turn), verify_segment(turn, center))
    # The final connector to the true minimizer lies in the strongly convex
    # ball certified by branch.py. Energy there is at most its center value
    # along this last straight segment, already included above.
    assert upper < target
    if "--coexistence" in sys.argv:
        assert upper < I("0.03466953688")
    print("Fixed-length path: excess below", target, "throughout", window, flush=True)


if __name__ == "__main__":
    run()
