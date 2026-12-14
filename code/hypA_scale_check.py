"""hypA_scale_check.py -- scale check that ruled out Hypothesis (A) (historical; not used by v2_5_5).

Paper anchor (hyman2026quantitative v2_5_5)
    None in v2_5_5.  Hypothesis (A), a coupling of Delta_N(d) with a Brownian motion, was withdrawn
    (rulings R6 and R11).  The check is consistent with Proposition 5.1 (the deviations are
    logarithmic in size, not diffusive).

Method
    Hypothesis (A) coupled Delta_N(d) = #{n <= N : {n alpha} in I_d} - N p_d to a Brownian motion with
    variance p_d(1 - p_d) per step, up to o(sqrt N).  For Lebesgue-almost every alpha the discrepancy
    bound N D_N = O((log N)^3) (Erdos-Turan plus Borel-Cantelli) forces Delta_N(d)/sqrt N -> 0, which no
    such coupling allows.  The script shows the two scales: Delta_N for random alpha (rotation)
    against Delta_N for i.i.d. uniform points.  {n alpha} is formed in float64 by subtracting the
    integer part, with error below 1e-9 for N <= 1e6.

Usage
    python3 -I hypA_scale_check.py [N] [seed]     defaults 1000000 and 20261112

Output
    A table: for five random alpha and three i.i.d. samples, max |Delta| and |Delta_N|/sqrt N at
    N = 10^2, ..., 10^6; then (log N)^3 and sqrt N.  Saved log: hypA_scale_check_output.txt.

Runtime
    Under 1 s.

Dependencies
    Python 3.8+, NumPy.

Reproducibility
    Seed fixed: numpy default_rng(seed), 20261112 by default.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.
    Dolgopyat and Sarig (2020). Quenched and annealed temporal limit theorems for
        circle rotations. Asterisque 415.

Notes
    Kept as the record of run finding RUN-6, which led to the withdrawal.
"""
import sys
import numpy as np

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20261112
assert N >= 100, "N must be at least 100"
rng = np.random.default_rng(seed)
lo, hi = 0.0, np.log10(2.0)            # Benford digit 1: I_1 = [0, log10 2)
# p_1 = log10 2, the Benford probability of digit 1
p1 = hi - lo
n = np.arange(1, N + 1, dtype=np.float64)
checkpoints = [10**k for k in range(2, int(np.log10(N)) + 1)]

print(f"N = {N}, seed = {seed}, digit d = 1, p_1 = {p1:.6f}, sigma_1 = {np.sqrt(p1 * (1 - p1)):.4f}")
print("source          max_{N'<=N} |Delta|   |Delta_N|/sqrt(N) at checkpoints " + " ".join(f"1e{len(str(c)) - 1}" for c in checkpoints))
for k in range(5):
    alpha = rng.random()
    x = n * alpha
    x -= np.floor(x)
    # Delta_N for the rotation: cumulative count minus N p_1
    delta = np.cumsum(((x >= lo) & (x < hi)).astype(np.float64) - p1)
    ratios = " ".join(f"{abs(delta[c - 1]) / np.sqrt(c):6.4f}" for c in checkpoints)
    print(f"rotation a={alpha:.6f}  {np.max(np.abs(delta)):10.2f}          {ratios}")
for k in range(3):
    u = rng.random(N)
    # Delta_N for i.i.d. uniform points: of order sqrt N
    delta = np.cumsum(((u >= lo) & (u < hi)).astype(np.float64) - p1)
    ratios = " ".join(f"{abs(delta[c - 1]) / np.sqrt(c):6.4f}" for c in checkpoints)
    print(f"i.i.d. sample {k}    {np.max(np.abs(delta)):10.2f}          {ratios}")
# (log N)^3 against sqrt N: the scales that separate Proposition 5.1 from a Brownian coupling
print(f"(log N)^3 at N = {N}: {np.log(N) ** 3:.1f};  sqrt(N) = {np.sqrt(N):.1f}")
