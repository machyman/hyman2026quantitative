#!/usr/bin/env python3
"""fig_s1_discrepancy.py -- coordinates of the computed curves of Supplement Figure S1.

Paper anchor (hyman2026quantitative v2_5_5)
    Supplement Figure S1 and Proposition S4.1 (quadratic irrationals): log10 D*_N of ({n alpha}),
    n <= N, for alpha = phi, sqrt 2, sqrt 3 at N = round(10^x), x = 2.0, 2.5, ..., 5.0.

Method
    Star discrepancy by sorting: D*_N = max_i max((i+1)/N - x_(i), x_(i) - i/N).  Fractional parts in
    40-digit arithmetic.  The Supplement's LaTeX draws the figure from the printed coordinates.

Usage
    python3 -I fig_s1_discrepancy.py

Output
    Three lines (phi, sqrt2, sqrt3) of pgfplots coordinates '(x, log10 D*)'.  Saved log:
    fig_s1_discrepancy_output.txt.

Runtime
    About 2 s.

Dependencies
    Python 3.8+, mpmath.

Reproducibility
    Deterministic: no random input.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.

Notes
    Written in session S18c after review finding CG-12.
"""
import math
import mpmath as mp

mp.mp.dps = 40
XS = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
for name, a in (("phi", (1 + mp.sqrt(5)) / 2), ("sqrt2", mp.sqrt(2)), ("sqrt3", mp.sqrt(3))):
    pts = []
    for x in XS:
        N = int(round(10 ** x))
        # fractional parts {n a} at 40 digits, sorted
        v = sorted(float(n * a - mp.floor(n * a)) for n in range(1, N + 1))
        # star discrepancy of the sorted points (Kuipers-Niederreiter, Ch. 2)
        d = max(max((i + 1) / N - v[i], v[i] - i / N) for i in range(N))
        assert 0 < d <= 1, "a star discrepancy must lie in (0, 1]"
        # one point (x, log10 D*) of Figure S1
        pts.append("(%.2f, %.2f)" % (x, math.log10(d)))
    print(name, " ".join(pts))
