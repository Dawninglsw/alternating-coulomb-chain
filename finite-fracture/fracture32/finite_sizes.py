"""Verify the global first-fracture certificates for N=16 and N=24.

Run next to branch.py. mpmath 1.3.x and Python 3 are sufficient.
"""
from fractions import Fraction as Q
from pathlib import Path
from other_sizes import CASES, I, ZERO, c, iv, certify, configuration, pair_data
from finite_short_support import check as short_support
from finite_large_support import certify as large_support

SETTINGS = {
    16: ("1.4", "2.47", "2.4948", "2.4952"),
    24: ("1.5", "2.88", "2.928", "2.932"),
}


def lower_integral(r):
    """Positive expansion in (1-x) and x**r, integrated as beta differences."""
    assert r > 1
    total = Q(0)
    for j in range(21):
        a, b = j*r+1, (j+1)*r
        u, v = 1/a, 1/b
        for k in range(13):
            u *= (k+1)/(a+k+1)
            v *= (k+1)/(b+k+1)
            assert u >= v
            total += Q(k+1, 2**(k+2))*(u-v)
    return total


def classes(n, cap):
    c_low, c_high = Q("0.113555"), Q("0.113556")
    log_high = Q("0.693148")
    zeta3_high = sum(Q(1,j**3) for j in range(1,11))+Q(1,200)
    assert c > I("0.113555") and c < I("0.113556")
    assert iv.ln(2) < I("0.693148")
    # Pick r just below cap/h to enclose all uniform reference lengths by H.
    h = 1 + Q(CASES[n][1])/n
    r = Q((10000*cap/h).__floor__(),10000)
    H = cap/r
    assert h <= H and 42*c_low/H**8 - 7*zeta3_high/(4*H**3) > 0
    margin = (c_low*(cap**-6-H**-6+6*(cap-H)/H**7)
              - log_high*(cap-H)/H**2 + lower_integral(r)/H)
    assert margin > 0

    a = Q("0.9")
    ratio = cap/a
    tension = 6*c_low*(1-ratio**-7-ratio**-6/3-ratio**-5/30)-a**5
    assert tension > 0
    def attraction(d):
        return 2*(d**-3-2*(d+a)**-3+(d+2*a)**-3)
    def repulsion(d, sharpen):
        x = d+a/2 if sharpen else d
        y = d+a if sharpen else d
        return 42*c_high*(d**-8+2*x**-7/(7*a)+y**-6/(42*a**2))

    # d^5 C increases. For d>=1.50 the unshifted d^5 R decreases.
    # Below 1.50 both C and the shifted R decrease individually.
    end = Q("1.50")
    assert attraction(end)>repulsion(end,False)
    for j in range(int(1000*cap),1500):
        lo = Q(j,1000)
        assert attraction(lo+Q(1,1000))>repulsion(lo,True)
    print(f"N={n}: uniform cap margin exceeds {int(margin*10**7)/10**7:.7f}; two-gap exclusion passed.",
          flush=True)


def check_middle(n, cap, threshold):
    left, right = map(Q,CASES[n][:2])
    L0, L1 = n+left, n+right
    length = I([I(CASES[n][0]).a,I(CASES[n][1]).b])+n
    uniform = pair_data([ZERO]*(n-1),length,"energy",uniform=True)
    zeta_hi = I("1.203")
    assert sum((I(1)/(j**3) for j in range(1,11)), ZERO)+I(1)/200 < zeta_hi
    assert c>I("0.11355")
    prev, worst = cap, I(1)
    rows = Path(__file__).with_name(f"centers{n}.tsv").read_text().splitlines()
    for row in rows:
        if not row or row.startswith("#"):
            continue
        dl,dr,dc,*half=map(Q,row.split())
        assert dl==prev and dl<dc<dr
        prev=dr
        def into_interval(q):
            return I(q.numerator)/q.denominator
        support=short_support(row,n,cap,L0,L1)
        short=half+[L0-dc-2*sum(half)]+half[::-1]
        bonds=list(map(into_interval,short))
        assert len(short)==n-1 and sum(short)==L0-dc and min(short)>0 and max(short)<cap
        energy=pair_data(bonds,length,"energy")
        gs=pair_data(bonds,length,"gradient")
        low,high=min(x.a for x in gs),max(x.b for x in gs)
        gmid=(low+high)/2
        rad=into_interval(max(dc+L1-L0-dl,dr-dc))
        wide_high=into_interval(dc+L1-L0)
        wide_loss=12*zeta_hi*wide_high**2*rad**2/into_interval(dl)**5
        lower=(energy-uniform-abs(gmid).b*rad-length.b*(high-low).b-wide_loss).a
        assert lower>0
        worst=min(worst,lower)
        print(f"  [{dl}, {dr}] support > {int(support*10**8)/10**8:.8f}; "
              f"energy excess > {int((lower*10**8).a)/10**8:.8f}",flush=True)
    assert prev==threshold
    print("Middle-gap minimum verified excess",worst,flush=True)


def run(n):
    if not __debug__:
        raise RuntimeError("Enable assertions to verify these certificates.")
    cap,threshold,wide_lo,wide_hi=SETTINGS[n]
    classes(n,Q(cap))
    wide = certify(n)
    assert I(wide_lo).b<wide.a and wide.b<I(wide_hi).a
    check_middle(n,Q(cap),Q(threshold))
    _,_,_,gaps=configuration(n)
    radius=I("0.000002")
    reference=[x+I([-1,1])*radius for x in gaps]+[I([I(wide_lo).a,I(wide_hi).b])]
    large_support(reference,I(cap),I(threshold),c)
    print(f"N={n}: all configuration classes passed.",flush=True)


if __name__=="__main__":
    for n in SETTINGS:
        run(n)
