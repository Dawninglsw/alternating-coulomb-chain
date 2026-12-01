"""Exact path through the validated saddle. Run beside path_upper.py and branch.py."""
from fractions import Fraction
from path_upper import I, N, ZERO, length, turn, center, uniform, window, uniform_energy, verify_segment
from branch import c, evaluate, kernel

uncertainty = I('0.00000001435')
saddle = [x + I([-1, 1])*uncertainty for x in turn]

def curvature_to(endpoint, lo, hi):
    t = I([lo.a, hi.b])
    energy_second = ZERO
    for i in range(N):
        initial_distance = speed = ZERO
        for j in range(i+1, N):
            initial_distance += saddle[j-1]
            speed += endpoint[j-1]-saddle[j-1]
            r = initial_distance + t*speed
            y = length-r if float(r.mid) > float(length.mid)/2 else r
            h2, p2 = kernel(y/length, 2)
            pair_second = ((-1)**(j-i))*(2/y**3 + h2/length**3) + c*(42/y**8 + p2/length**8)
            energy_second += pair_second * (abs(speed)**2)
    return energy_second.b

def run():
    assert window.a <= I('2.59893175').a and window.b >= I('2.59893177').b
    # Independent coarse enclosure for the height at the exact saddle s.
    saddle_lower = (evaluate(window, bonds=saddle) - uniform_energy).a
    height = I('0.03464')
    assert saddle_lower > height
    print('Saddle excess lower bound at fixed length throughout J', saddle_lower, flush=True)
    for label, end in [('uniform', uniform), ('crack center', center)]:
        upper = max(curvature_to(end, I(k)/64, I(k+1)/64) for k in range(8))
        print('Saddle to', label, 'curvature upper for 0 <= t <= 1/8:', upper, flush=True)
        assert upper < 0
        # Since the path starts at a stationary point, the one-sided slope
        # there is zero. Negative curvature proves a strict decrease for t>0.
        later = verify_segment(saddle, end, start_at=Fraction(1,8), ceiling=height)
        assert later < saddle_lower
    print('Path maximum is attained exactly at the saddle, throughout J.', flush=True)

if __name__ == '__main__':
    run()
