#!/usr/bin/env python3
"""reduction_check.py -- sanity check of the reduction to a cotangent sum (scratch, not evidence).

Paper anchor (hyman2026quantitative v2_5_5)
    Section 5.3, the term that centring removes: the mean M_N(alpha, 0) = (1/N) sum_{n <= N} S_n(alpha, 0)
    is compared with -(1/(2 pi)) sum_{j <= N} cot(pi j alpha)/j, the cotangent sum of Theorem 5.12 with
    beta = 0.

Method
    Float64 sums for 40 random alpha and N = 200,000, both sides divided by ln N.

Usage
    python3 -I reduction_check.py

Output
    The median of |M/ln N|, the median and 90th percentile of the difference, and eight rows.

Runtime
    About 2 s.

Dependencies
    Python 3.8+, NumPy.

Reproducibility
    Seed fixed: numpy default_rng(20261120).

References
    Borda, Fruhwirth and Hauke (2025). Limit laws for cotangent and Diophantine
        sums. Selecta Math. (N.S.) 31 (arXiv 2308.12085).
    Dolgopyat and Sarig (2020). Quenched and annealed temporal limit theorems for
        circle rotations. Asterisque 415.

Notes
    Written in session S13 as controls for the proof of the uniform-phase input (finding F1).  Saved log: reduction_check_output.txt (made in session S28); check.sh reruns it with --all.
"""
import numpy as np

rng = np.random.default_rng(20261120)
N = 200_000
ks = np.arange(1, N + 1, dtype=np.float64)
rows = []
for _ in range(40):
    a = rng.random()
    # sawtooth {k alpha} - 1/2
    frac = np.mod(ks * a, 1.0) - 0.5
    # S_n(alpha, 0) for n = 1..N, and their mean M_N
    S = np.cumsum(frac)
    M = S.mean()
    # sum_{j <= N} cot(pi j alpha)/j
    cot = np.sum(1.0 / np.tan(np.pi * np.mod(ks * a, 1.0)) / ks)
    # both sides divided by ln N (Theorem 5.12 with beta = 0)
    rows.append((a, M / np.log(N), -cot / (2 * np.pi) / np.log(N)))
diffs = np.array([r[1] - r[2] for r in rows])
vals = np.array([r[1] for r in rows])
assert len(rows) == 40, "forty random alpha expected"
print("median |M/lnN| =", np.median(np.abs(vals)))
print("median |M/lnN - (-cot/2pi)/lnN| =", np.median(np.abs(diffs)), " 90th pct =", np.quantile(np.abs(diffs), 0.9))
for r in rows[:8]:
    print(f"alpha={r[0]:.6f}  M/lnN={r[1]: .4f}  -cotsum/(2pi lnN)={r[2]: .4f}")
