#!/usr/bin/env python3
"""twisted_check.py -- feasibility evidence for the twisted cotangent law (Theorem 5.12).

Paper anchor (hyman2026quantitative v2_5_5)
    Theorem 5.12: (1/log N) sum_{j <= N} cot(pi j alpha) cos(2 pi j beta)/j converges to the symmetric
    Cauchy law with scale 12 E|Theta(V)| = 2/(3 sqrt 3) for irrational beta, and with scale 1 for
    beta = 0 (Borda, Fruhwirth and Hauke, Thm. 1).

Method
    Median of |C_N(alpha; beta)|/ln N over 600 random alpha at N = 200,000, for beta = 0, log10 2,
    log10 3.  For a symmetric Cauchy law the median of |X| is its scale and the upper quartile is
    2.41 times the median.

Usage
    python3 -I twisted_check.py [seed]     default seed 7

Output
    One line per beta (median and quartile ratio) and the predictions.

Runtime
    A few seconds.

Dependencies
    Python 3.8+, NumPy.

Reproducibility
    Seed fixed: numpy default_rng(7) by default.

References
    Borda, Fruhwirth and Hauke (2025). Limit laws for cotangent and Diophantine
        sums. Selecta Math. (N.S.) 31 (arXiv 2308.12085).
    Dolgopyat and Sarig (2020). Quenched and annealed temporal limit theorems for
        circle rotations. Asterisque 415.

Notes
    Written in session S13 as controls for the proof of the uniform-phase input (finding F1).  Saved log: twisted_check_output.txt (made in session S28); check.sh reruns it with --all.
"""
import sys
import numpy as np

rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
assert len(sys.argv) <= 2, "usage: twisted_check.py [seed]"
N, R = 200_000, 600
ks = np.arange(1, N + 1, dtype=np.float64)
betas = {"0": 0.0, "log10 2": np.log10(2.0), "log10 3": np.log10(3.0)}
# weights cos(2 pi j beta)/j of the twisted sum
tw = {b: np.cos(2 * np.pi * ks * v) / ks for b, v in betas.items()}
out = {b: [] for b in betas}
for _ in range(R):
    a = rng.random()
    # cot(pi j alpha) for one random alpha
    c = 1.0 / np.tan(np.pi * np.mod(ks * a, 1.0))
    for b in betas:
        # C_N(alpha; beta)/ln N
        out[b].append(np.dot(c, tw[b]) / np.log(N))
for b in betas:
    x = np.abs(np.array(out[b]))
    # median |X| estimates the Cauchy scale of Theorem 5.12
    print(f"beta = {b}: median |C_N|/ln N = {np.median(x):.4f}; upper quartile / median = {np.quantile(x, 0.75) / np.median(x):.2f}")
print("predictions: beta = 0 -> 1 (BFH Thm 1); beta irrational -> 2/(3 sqrt 3) =", round(2 / (3 * np.sqrt(3)), 4), "; Cauchy UQ/median = 2.41")
