"""One-sided ground-state tensions and bond lengths at the 32-ion crossing.

Install next to branch.py. The crossing bracket and global-branch selection
are proved in finite-fracture-32.md. Coordinates, polynomial tails, and all
reported enclosures use the same outward-rounded interval kernel.
"""
from mpmath import iv
from branch import I, N, ZERO, c, center as original, evaluate, kernel, radius


# Fifteen-decimal rational trial coordinates. Their only role is to reduce
# the evaluation error. The interval gradient certifies their accuracy.
trial_half = """
0.975530001660837 1.027914460720776 1.004235308226081 1.015431029437682
1.009043419515589 1.012928109901997 1.010356291757962 1.012144026637093
1.010833832347002 1.011832506160536 1.011039370811065 1.011692438070498
1.011133805720713 1.011629745051121 1.011171881629516 1.011611623593627
""".split()
center = [I(value) for value in trial_half + trial_half[-2::-1]]


def pair_repulsion(length, r):
    # Both directions give the same analytic pair kernel. Choose a direction
    # only to fit the power-series domain, then check that domain in kernel().
    y = length - r if float(r.mid) > float(length.mid) / 2 else r
    _, polynomial = kernel(y / length, 0)
    return c * (y**-6 + polynomial / length**6)


def repulsion_excess(length, distance):
    # Self-copy terms depend only on length. Bound each partial sum error by
    # Cauchy–Schwarz using the certified Euclidean distance from the center.
    delta_rep = ZERO
    for i in range(N):
        r = ZERO
        for j in range(i + 1, N):
            r += center[j - 1]
            count = j - i
            dr = I([-1, 1]) * iv.sqrt(I(count)) * distance
            delta_rep += (pair_repulsion(length, r + dr)
                          - pair_repulsion(length, count * length / N))
    return delta_rep


def run():
    delta = I(["2.59893175937", "2.59893175940"])
    length = N + delta
    spacing = length / N
    mu = evaluate(delta, box=True, what="hessian")
    original_gradient = evaluate(delta, what="gradient")
    assert mu > 0 and original_gradient.b < mu * radius
    # The original proof puts a stationary point inside this convex cube.
    # Strong monotonicity between the new trial point and that stationary
    # point bounds the Euclidean position error by ||grad(trial)|| / mu.
    assert all(abs(new - old).b < radius for new, old in zip(center, original))
    gradient = evaluate(delta, what="gradient", bonds=center)
    distance = (gradient / mu).b
    signed_error = I([-1, 1]) * distance
    wide = length - sum(center, ZERO) + iv.sqrt(I(N - 1)) * signed_error
    neighbors = [b + signed_error for b in center[:3]]

    # At the stationary point all independent short-bond derivatives vanish.
    # The difference cancels derivative contributions of the L-dependent
    # self replicas and of the same neutral regularization as in branch.py.
    reduced_crack = evaluate(delta, box=True, width=distance, what="length", bonds=center)
    reduced_uniform = evaluate(delta, uniform=True, what="length")
    slope_drop = reduced_uniform - reduced_crack
    excess = repulsion_excess(length, distance)
    # Along a ray that scales all bonds together, L*E' = -6R-C.
    # At coexistence the two total energies agree, so the tensile-force
    # discontinuity is exactly 5*(R_crack-R_uniform)/L.
    virial_drop = 5 * excess / length
    lower = max(slope_drop.a, virial_drop.a)
    upper = min(slope_drop.b, virial_drop.b)
    assert lower <= upper
    drop = I([lower, upper])
    # Full uniform energy per cell: N*ln(2)*(h**(-6)/6 - h**(-1)).
    before = iv.ln(2) * (spacing**-2 - spacing**-7)
    after = before - drop
    result = {
        "uniform bond at the transition": spacing,
        "L2 distance upper bound relative to refined trial": distance,
        "crack width": wide,
        "first short bond": neighbors[0],
        "second short bond": neighbors[1],
        "third short bond": neighbors[2],
        "one-sided tension before": before,
        "one-sided tension after": after,
        "excess repulsion per cell": excess,
        "drop by branch derivative": slope_drop,
        "drop by homogeneous scaling": virial_drop,
        "tension drop": drop,
        "relative drop": drop / before,
        "fraction of imposed extension in wide bond": (wide - 1) / delta,
        "jump of the widest bond across transition": wide - spacing,
    }
    for key, value in result.items():
        print(key, value)
    headline_bounds = {
        "one-sided tension before": ("0.19165557317", "0.19165557319"),
        "one-sided tension after": ("0.03732538889", "0.03732538902"),
        "tension drop": ("0.15433018416", "0.15433018428"),
        "relative drop": ("0.8052475678", "0.8052475685"),
        "crack width": ("3.29348768037", "3.29348768062"),
        "first short bond": ("0.97553000164", "0.97553000169"),
        "second short bond": ("1.02791446070", "1.02791446075"),
        "third short bond": ("1.00423530820", "1.00423530825"),
        "fraction of imposed extension in wide bond": ("0.88247322080", "0.88247322092"),
    }
    for key, (low, high) in headline_bounds.items():
        assert I(low) < result[key].a and result[key].b < I(high), key
    assert before.a > after.b and after.a > 0
    print("All reported enclosures passed.")
    return result


if __name__ == "__main__":
    run()
