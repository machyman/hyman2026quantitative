"""s5_qn_table.py -- the normalized squared deviation Q_N for r^n (Supplement Table S4).

Paper anchor (hyman2026quantitative v2_5_5)
    Supplement Table S4: Q_N = sum_d Delta_N(d)^2/(N p_d) for r = 2, phi, e, pi, 7 at N = 10^3..10^6.

Method
    Counts are exact floor sums for alpha = floor(2^160 log10 r)/2^160, by the routines of
    s3_temporal_laws.py (read from that file and executed up to its sampling loop).  For integer r the
    first 64 powers are checked against exact integers, and the counts corrected where a power sits on
    a digit boundary.

Usage
    python3 -I s5_qn_table.py     (s3_temporal_laws.py must be in the same folder)

Output
    One line per base: Q_N and MAD(N) at N = 10^3, 10^4, 10^5, 10^6.  Saved log: s5_qn_table_output.txt.

Runtime
    Under 1 s.

Dependencies
    Python 3.8+, mpmath.

Reproducibility
    Deterministic: the sampling part of s3_temporal_laws.py is not executed.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.

Notes
    Written when the table was in Section 8 (Table 6); numbers above are those of v2_5_5.
"""
import math, os, sys, random
from mpmath import mp, mpf, log10, floor as mfloor, sqrt as msqrt, e as E, pi as PI
here = os.path.dirname(os.path.abspath(__file__))
# the exact floor-sum routines of s3_temporal_laws.py, up to its sampling loop
src = open(os.path.join(here, "s3_temporal_laws.py")).read().split("rng = random.Random(seed)")[0]
argv = sys.argv; sys.argv = [argv[0], "1"]; ns = {}; exec(src, ns); sys.argv = argv
Q, digit_dev, P_D = ns["Q"], ns["digit_dev"], ns["P_D"]
assert len(P_D) == 9, "nine Benford probabilities expected from s3_temporal_laws.py"
mp.dps = 70
bases = [("2", mpf(2), 2), ("phi", (1 + msqrt(5)) / 2, None), ("e", +E, None), ("pi", +PI, None), ("7", mpf(7), 7)]
for name, r, ri in bases:
    # alpha = floor(2^160 {log10 r})/2^160, a dyadic rational standing in for log10 r
    p = int(mfloor((log10(r) % 1) * Q))
    row = []
    for N in (10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6):
        dd = digit_dev(p, N)
        # exact correction for r^n = d 10^k with n <= 64 (boundary hits)
        if ri is not None:   # exact check of the boundary powers r^n = d * 10^k (n <= 64)
            exact = [0] * 9
            for n in range(1, 65):
                exact[int(str(ri ** n)[0]) - 1] += 1
            dd64 = digit_dev(p, 64)
            fix = [exact[d] - 64 * P_D[d] - dd64[d] for d in range(9)]
            dd = [dd[d] + fix[d] for d in range(9)]
        # Q_N = sum_d Delta_N(d)^2/(N p_d), the statistic of Table S4
        qn = sum(dd[d] ** 2 / (N * P_D[d]) for d in range(9))
        mad = sum(abs(x) for x in dd) / 9 / N
        row.append(f"Q={qn:.3f} MAD={mad:.2e}")
    print(f"{name:4s}", " | ".join(row))
