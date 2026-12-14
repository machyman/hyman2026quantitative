"""s4_e4_certified_cf.py -- certified continued-fraction expansions of log10 r for seven constants.

Paper anchor (hyman2026quantitative v2_5_5)
    Supplement Table S2 (exceptional bases) and the partial-quotient bounds used in Supplement
    Section S7: log10 2 has maximum 42 among a_1..a_100 (Example S7.3, Proposition S7.5), and
    log10 7 has a_7 = 4813 (Proposition S7.6).  Also the bound M_100 = 42 used for Figure S2.

Method
    Interval arithmetic (mpmath.iv) at 400 decimal digits: log10 r is enclosed in an interval
    [lo, hi]; the Gauss map is applied to the interval, and a partial quotient is accepted only when
    floor(lo) = floor(hi).  The expansion stops at the first ambiguous step, so every quotient used is
    certified.

Usage
    python3 -I s4_e4_certified_cf.py [terms]     default terms = 100

Output
    For log10 2, 3, 7, phi, 5, e and pi: the number of certified quotients, the maximum and its index,
    a_1..a_20 and every quotient >= 20.  Saved log: s4_e4_certified_cf_output.txt.

Runtime
    Under 1 s.

Dependencies
    Python 3.8+, mpmath.

Reproducibility
    Deterministic: no random input.  Exact integer or interval arithmetic throughout.

References
    Khinchin (1964). Continued Fractions. University of Chicago Press.

Notes
    Written in session S4 (experiment E4).
"""
import sys
from mpmath import iv, mp
terms = int(sys.argv[1]) if len(sys.argv) > 1 else 100
assert terms >= 1, "terms must be a positive integer"
iv.dps = 400
def cert_cf(x, n):
    """Certified partial quotients of the number enclosed by an interval.

    Parameters
    ----------
    x : mpmath.iv.mpf
        Interval enclosing a positive irrational.
    n : int
        Maximum number of quotients, a_0 included.

    Returns
    -------
    list of int
        [a_0, a_1, ...]: every quotient is the same for all points of the interval.
    """
    out = []
    for _ in range(n):
        # floor of both interval endpoints: accept the quotient only if they agree
        a_lo, a_hi = int(mp.floor(x.a)), int(mp.floor(x.b))
        if a_lo != a_hi:
            break
        out.append(a_lo)
        x = x - a_lo
        if x.a <= 0:
            break
        # Gauss map x -> 1/{x}, applied to the whole interval
        x = 1 / x
    return out
# seven constants; log10 2 enters Proposition S7.5 and log10 7 enters Proposition S7.6
for name, val in (("log10 2", iv.log(2) / iv.log(10)), ("log10 3", iv.log(3) / iv.log(10)),
                  ("log10 7", iv.log(7) / iv.log(10)), ("log10 phi", iv.log((1 + iv.sqrt(5)) / 2) / iv.log(10)),
                  ("log10 5", iv.log(5) / iv.log(10)), ("log10 e", 1 / iv.log(10)), ("log10 pi", iv.log(iv.pi) / iv.log(10))):
    a = cert_cf(val, terms + 1)
    pq = a[1:]
    # maximum of a_1..a_terms: 42 for log10 2 (Example S7.3)
    print(f"{name}: {len(pq)} certified partial quotients; max {max(pq)} at k = {pq.index(max(pq)) + 1}")
    print(f"  a_1..a_20 = {pq[:20]}")
    # every partial quotient >= 20, with its index
    big = [(k + 1, v) for k, v in enumerate(pq) if v >= 20]
    print(f"  partial quotients >= 20 (k, a_k): {big}")
