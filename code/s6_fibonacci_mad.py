#!/usr/bin/env python3
"""s6_fibonacci_mad.py -- certified Benford MAD profile of the Fibonacci numbers.

Paper anchor (hyman2026quantitative v2_5_5)
    Supplement Corollary S7.14 (Fibonacci sequence) and its numerical part: sup N MAD(N)/ln N = 0.2301
    at N = 256 over 100 <= N <= 10^6 (Supplement Section S7.5, Linear recurrences).

Method
    For 1 <= n <= 300 the leading digit of F_n is read from the exact integer.  For n > 300,
    F_n = phi^n/sqrt 5 (1 - (-1)^n phi^(-2n)), and the relative correction is below 10^-120, so the
    leading digit of F_n is that of 10^(y_n) with y_n = {n log10 phi - log10 sqrt 5}, provided y_n is not
    within 10^-50 of a digit boundary log10 d.  y_n is computed in exact integer arithmetic at scale
    10^60 (accumulated error below n 10^-60), and the script reports the smallest distance to a
    boundary as the certificate.

Usage
    python3 -I s6_fibonacci_mad.py

Output
    The smallest boundary distance, sup N MAD(N)/ln N and sup N MAD(N)/(log10 N)^2 over
    100 <= N <= 10^6 with their arguments, and MAD at N = 10^2, ..., 10^6.  Saved log:
    s6_fibonacci_mad_output.txt.

Runtime
    About 2 s.

Dependencies
    Python 3.8+, mpmath.

Reproducibility
    Deterministic: no random input.  Exact integer or interval arithmetic throughout.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.

Notes
    Written when the statement was Corollary 4.8; the statement numbers above are those of v2_5_5.
"""
import bisect
import math
from mpmath import mp, log10, sqrt, floor as mpfloor

mp.dps = 90
SC = 10 ** 60
NMAX = 10 ** 6


def main():
    """Compute the certified digit counts of F_1, ..., F_{10^6} and print the MAD profile."""
    phi = (1 + sqrt(5)) / 2
    # log10 phi scaled by 10^60
    A = int(mpfloor(log10(phi) * SC))
    # log10 sqrt 5 scaled by 10^60
    S = int(mpfloor(log10(sqrt(5)) * SC))
    bounds = [int(mpfloor(log10(d) * SC)) for d in range(2, 10)]
    p = [math.log10(1 + 1 / d) for d in range(1, 10)]

    counts = [0] * 9
    f_prev, f_cur = 0, 1                      # F_0, F_1
    min_gap = SC
    sup_ln = (0.0, 0)
    sup_l10 = (0.0, 0)
    report = {}
    for n in range(1, NMAX + 1):
        if n <= 300:
            # small n: leading digit of the exact integer F_n
            d = int(str(f_cur)[0])
            f_prev, f_cur = f_cur, f_prev + f_cur
        else:
            # y_n = {n log10 phi - log10 sqrt 5} in units of 10^-60 (Binet's formula)
            y = (n * A - S) % SC
            # digit interval that contains y_n
            i = bisect.bisect_right(bounds, y)
            d = i + 1
            # certificate: distance from y_n to 0, 1 and every boundary log10 d
            gap = min(y, SC - y, *(abs(y - b) for b in bounds))
            if gap < min_gap:
                min_gap = gap
        counts[d - 1] += 1
        if n >= 100:
            mad = sum(abs(counts[j] / n - p[j]) for j in range(9)) / 9
            # N MAD(N)/ln N: the quantity bounded in Corollary S7.14
            v1 = n * mad / math.log(n)
            # N MAD(N)/(log10 N)^2, the scale of Proposition S7.5, for comparison
            v2 = n * mad / math.log10(n) ** 2
            if v1 > sup_ln[0]:
                sup_ln = (v1, n)
            if v2 > sup_l10[0]:
                sup_l10 = (v2, n)
            if n in (100, 1000, 10 ** 4, 10 ** 5, 10 ** 6):
                report[n] = mad
    assert min_gap > 10 ** 10, "a leading digit is within 10^-50 of a boundary: not certified"
    print("smallest distance to a digit boundary (n > 300):", min_gap / SC)
    print("sup N*MAD/ln N on [100, 1e6]:      %.4f at N = %d" % sup_ln)
    print("sup N*MAD/(log10 N)^2 on [100,1e6]: %.4f at N = %d" % sup_l10)
    for n, m in report.items():
        print("MAD(%d) = %.4e" % (n, m))


if __name__ == "__main__":
    main()
