#!/usr/bin/env python3
"""fig_s4_mad_decay.py -- coordinates and slopes of Supplement Figure S4 (MAD for 2^n, 3^n, 7^n).

Paper anchor (hyman2026quantitative v2_5_5)
    Supplement Figure S4: log10 MAD(N) of the leading digits of r^n, r = 2, 3, 7, at N = round(10^x);
    the caption quotes the least-squares slopes -0.90 and -0.92 for r = 2 and 3, and the plateau for
    r = 7 (Proposition S7.6).

Method
    Exact leading digits: the significand of r^n is tracked as an integer with 60 guard digits
    (truncation error per step below 10^-59, far below any digit-boundary gap that occurs for
    n <= 10^6).  MAD(N) = (1/9) sum_d |count_d/N - log10(1 + 1/d)|.  Slopes are least squares of
    log10 MAD against log10 N.  The Supplement's LaTeX draws the figure from the printed coordinates.

Usage
    python3 -I fig_s4_mad_decay.py > fig_s4_mad_decay_output.txt

Output
    One line per r: the slope and the pgfplots coordinates.  Saved log: fig_s4_mad_decay_output.txt.

Runtime
    About 1 s.

Dependencies
    Python 3.8+ (standard library only).

Reproducibility
    Deterministic: no random input.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.
"""
import math

GRID = [2.00, 2.30, 2.70, 3.00, 3.30, 3.70, 4.00, 4.30, 4.70, 5.00, 5.30, 5.70, 6.00]
P = [math.log10(1 + 1 / d) for d in range(1, 10)]
SCALE = 10 ** 60
targets = {int(round(10 ** x)): x for x in GRID}
for r in (2, 3, 7):
    m, cnt, pts = SCALE, [0] * 10, []
    for n in range(1, max(targets) + 1):
        # significand of r^n times 10^60: multiply by r, then drop digits to stay below 10 SCALE
        m *= r
        while m >= 10 * SCALE:
            m //= 10
        # leading digit = m // SCALE
        cnt[m // SCALE] += 1
        if n in targets:
            mad = sum(abs(cnt[d] / n - P[d - 1]) for d in range(1, 10)) / 9
            pts.append((targets[n], math.log10(mad)))
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    xb, yb = sum(xs) / len(xs), sum(ys) / len(ys)
    # least-squares slope of log10 MAD against log10 N (the slopes in the caption of Figure S4)
    slope = sum((x - xb) * (y - yb) for x, y in zip(xs, ys)) / sum((x - xb) ** 2 for x in xs)
    assert slope < 0, "MAD must decrease across the grid"
    print("r=%d slope=%.2f coords: %s" % (r, slope, " ".join("(%.2f, %.2f)" % p for p in pts)))
