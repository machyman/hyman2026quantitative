#!/usr/bin/env python3
"""s6_survey_certified_cf.py -- certified continued fractions of log10 n for n = 2, ..., 100.

Paper anchor (hyman2026quantitative v2_5_5)
    Supplement Table S2 (exceptional bases) and the survey of bases 2-100 in Supplement Section S7.3:
    the maximum of a_1..a_100 and its position for every n with log10 n irrational.

Method
    Interval arithmetic (mpmath.iv) at 400 decimal digits: log10 r is enclosed in an interval
    [lo, hi]; the Gauss map is applied to the interval, and a partial quotient is accepted only when
    floor(lo) = floor(hi).  The expansion stops at the first ambiguous step, so every quotient used is
    certified.
    The same routine as s4_e4_certified_cf.py.

Usage
    python3 -I s6_survey_certified_cf.py

Output
    The number of bases surveyed and those with fewer than 100 certified quotients (none), the bases
    with maximum >= 1000 and with 100 <= maximum < 1000, and the rows for n = 2, 3, 5, 6, 7, 49, 89.
    Saved log: s6_survey_certified_cf_output.txt.

Runtime
    Under 1 s.

Dependencies
    Python 3.8+, mpmath.

Reproducibility
    Deterministic: no random input.  Exact integer or interval arithmetic throughout.

References
    Khinchin (1964). Continued Fractions. University of Chicago Press.

Notes
    Written when the table was Table 5; the statement numbers above are those of v2_5_5.
"""
from mpmath import iv, mp

iv.dps = 400
TERMS = 100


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
        x = 1 / x
    return out


def main():
    """Survey n = 2..100 and print the maxima of the first 100 partial quotients."""
    rows = {}
    short = []
    for n in range(2, 101):
        if n in (10, 100):
            continue                       # log10 n rational
        # log10 n enclosed by interval arithmetic; a_0 is dropped below
        a = cert_cf(iv.log(n) / iv.log(10), TERMS + 1)
        pq = a[1:]
        # record bases where interval arithmetic stops early (none at 400 digits)
        if len(pq) < TERMS:
            short.append((n, len(pq)))
        # maximum of a_1..a_100 and its index: the columns of Table S2
        m = max(pq)
        rows[n] = (m, pq.index(m) + 1, len(pq))
    assert len(rows) == 97, "expected 97 bases with log10 n irrational"
    print("bases surveyed:", len(rows), "| with fewer than 100 certified quotients:", short)
    # trapping candidates: maxima >= 1000
    print("max >= 1000:", [(n, r[0], r[1]) for n, r in rows.items() if r[0] >= 1000])
    print("100 <= max < 1000:", [(n, r[0], r[1]) for n, r in rows.items() if 100 <= r[0] < 1000])
    # rows quoted in Supplement Section S7.3 and Table S2
    for n in (2, 3, 5, 6, 7, 49, 89):
        print(f"n = {n}: max {rows[n][0]} at k = {rows[n][1]}")


if __name__ == "__main__":
    main()
