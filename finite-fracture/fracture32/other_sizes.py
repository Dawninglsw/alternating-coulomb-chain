"""Validated single-fracture branch crossings for 16 and 24 periodic ions.

Place this script next to branch.py. Requires Python 3 and mpmath.
All numerical inputs below are decimal rationals. No optimizer is used.
"""
from branch import I, ZERO, c, iv, kernel

CASES = {
    16: (
        "1.79884158", "1.79884159", ("1.79884158536", "1.79884158538"),
        """0.9882213303191 1.0391757057429 1.0166353483012 1.0272827024649
        1.0210790418429 1.0251034562660 1.0220879262107 1.0246770485364""",
    ),
    24: (
        "2.23558210", "2.23558212", ("2.23558210910", "2.23558210912"),
        """0.9798013162514 1.0314866403951 1.0084035049077 1.0192496644077
        1.0130791492744 1.0168499658061 1.0143201824374 1.0161255566404
        1.0147447245733 1.0158679444336 1.0148902831867 1.0158010598521""",
    ),
}


def configuration(n):
    left, right, target, half = CASES[n]
    half = list(map(I, half.split()))
    return I(left), I(right), tuple(map(I, target)), half + half[-2::-1]


def pair_data(gaps, length, which, radius=ZERO, uniform=False):
    """Energy, slope in L, gradient or Hessian of the image-summed pair energy.

    The last (wide) bond enforces total length. Source/neutral-cell additive
    terms cancel in the branch-minus-uniform evaluations.
    """
    n = len(gaps) + 1
    energy = ZERO
    gradient = [ZERO] * (n-1)
    hessian = [[ZERO] * (n-1) for _ in gradient]
    order = {"energy": 0, "length": 1, "gradient": 1, "hessian": 2}[which]
    for i in range(n-1):
        distance = ZERO
        for j in range(i+1, n):
            count = j-i
            distance += gaps[j-1]
            r = (count*length/n if uniform else
                 distance + I([-count, count])*radius)
            wrap = float(r.mid) > float(length.mid)/2
            y = length-r if wrap else r
            z = y/length
            q = (-1)**count
            if which in ("energy", "length"):
                h, p = kernel(z, 0)
                electrostatic = q*(1/y+h/length)
                repulsive = c*(y**-6+p/length**6)
                if which == "energy":
                    energy += electrostatic+repulsive
                    continue
                if uniform:
                    energy -= (electrostatic+6*repulsive)/length
                    continue
            h, p = kernel(z, order)
            if order == 1:
                gy = q*(-y**-2+h/length**2)+c*(-6*y**-7+p/length**7)
                if which == "length":
                    h0, p0 = kernel(z, 0)
                    energy += ((gy if wrap else ZERO) - q*(h0+z*h)/length**2
                               - c*(6*p0+z*p)/length**7)
                else:
                    for k in range(i, j):
                        gradient[k] += -gy if wrap else gy
            else:
                k2 = q*(2*y**-3+h/length**3)+c*(42*y**-8+p/length**8)
                for u in range(i, j):
                    for v in range(i, u+1):
                        hessian[u][v] += k2
    if which == "gradient":
        return gradient
    if which == "hessian":
        return min((row[i] - sum((abs(hessian[max(i,j)][min(i,j)])
                    for j in range(n-1) if i != j), ZERO)).a
                   for i, row in enumerate(hessian))
    return energy


def certify(n):
    left, right, target, gaps = configuration(n)
    window = I([left.a, right.b])+n
    radius = I("0.000002")
    mu = pair_data(gaps, window, "hessian", radius)
    g = pair_data(gaps, window, "gradient")
    gnorm = iv.sqrt(sum((abs(x)**2 for x in g), ZERO))
    assert mu > 1 and gnorm.b < (mu*radius).a
    correction = I([0, (gnorm**2/(2*mu)).b])
    energy_gaps = []
    for delta in (left, right):
        length = n+delta
        energy_gaps.append(pair_data(gaps, length, "energy")
                           - pair_data(gaps, length, "energy", uniform=True)
                           - correction)
    slope = (pair_data(gaps, window, "length", radius)
             - pair_data(gaps, window, "length", uniform=True))
    assert energy_gaps[0].a > 0 and energy_gaps[1].b < 0 and slope.b < 0
    from_l = left - energy_gaps[0]/slope
    from_r = right - energy_gaps[1]/slope
    crossing = I([max(from_l.a, from_r.a), min(from_l.b, from_r.b)])
    assert target[0].b < crossing.a and crossing.b < target[1].a
    error = I([-1,1])*iv.sqrt(I(n-1))*gnorm/mu
    wide = n+crossing-sum(gaps, ZERO)+error
    width_targets = {16: ("2.49499348", "2.49499355"), 24: ("2.93014311", "2.93014326")}
    width_lo, width_hi = map(I, width_targets[n])
    assert width_lo < wide.a and wide.b < width_hi
    print(f"N = {n}\nminimum curvature > {mu}\nresidual norm {gnorm}\n"
          f"energy difference at endpoints {energy_gaps[0]}, {energy_gaps[1]}\n"
          f"slope {slope}\nbranch crossing {crossing}\nwide bond {wide}", flush=True)
    return window-sum(gaps, ZERO)+error


if __name__ == "__main__":
    for n in CASES:
        certify(n)
