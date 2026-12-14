"""s3_temporal_laws.py -- temporal and annealed laws of the Benford counting deviations.

Paper anchor (hyman2026quantitative v2_5_5)
    Table 1 (Section 5.3): the observed medians of |Delta_N(d)|/log M over 40,000 pairs (r, N) at
    M = 10^12 and 10^18 are part A of this script, and the upper-quartile-to-median ratios 2.24-2.37
    of the paragraph before Table 1 are its 'q75|X|/median' column at M = 10^18.  Part A2 concerns
    Corollary 5.7 (a fixed starting point), part B Theorem 5.4 and Remark 5.3 (a fixed base: no
    temporal limit law; digit 1 of r = 2 bounded by Kesten's theorem), and part C Remark 5.5 (Beck's
    temporal central limit theorem at bounded type with a rational endpoint).

Method
    Exact counts in O(log Q) per (alpha, N): alpha = p/Q and the endpoints beta = b/Q are rationals
    with Q = 2^160, and the floor sums sum_{n <= N} floor((p n - b)/Q) use the Euclid-like floor-sum
    algorithm, so C_N(beta) = #{n <= N : {n alpha} < beta} = sum_n floor(n alpha) -
    sum_n floor(n alpha - beta) is exact for the rational alpha.  The orbit of p/Q has period
    Q/gcd(p, Q) = 2^(160 - v), v the 2-adic valuation of p; for N <= 10^18 the rational stands in for
    an irrational unless v > 100, an event of probability 2^-100.  Counts are exact; medians and
    quantiles are sample estimates.
    Statistics (Delta = digit-d count minus N log10(1 + 1/d); sawtooth T = sum ({n alpha} - 1/2)):
      A.  annealed: alpha uniform on (0, 1) (r = 10^alpha with a smooth density), N uniform on
          {1..M}; quantiles of Delta/ln M and T/ln M;
      A2. annealed sawtooth from the fixed starting point x = {sqrt 2};
      B.  quenched: alpha = log10 2 fixed, N uniform on {1..M}, digits 1, 2, 7;
      C.  control: alpha = 1/phi, beta = 1/2, N uniform; the interquartile range divided by
          sqrt(ln M) should stabilize while divided by ln M it shrinks.

Usage
    python3 -I s3_temporal_laws.py [samples] [seed]     defaults 40000 and 20261112
    The routines above the sampling loop are also executed by s3_quenched_logsampling.py,
    s4_e1_benford_stable_law.py and s5_qn_table.py, which read this file.

Output
    Blocks A, A2, B and C as tables on stdout.  Saved log: s3_temporal_laws_output.txt (defaults).

Runtime
    About 40 s.

Dependencies
    Python 3.8+, mpmath.

Reproducibility
    Seed fixed: random.Random(seed), seed 20261112 by default.

References
    Dolgopyat and Sarig (2020). Quenched and annealed temporal limit theorems for
        circle rotations. Asterisque 415.
    Beck (2014). Probabilistic Diophantine Approximation. Springer.
    Fruhwirth and Hauke (2024). On Birkhoff sums that satisfy no temporal
        distributional limit theorem for almost every irrational. Ann. Henri Lebesgue.
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.

Notes
    The statistic T is the raw sum from x = 0, whose limit is Cauchy with scale 1/(2 pi)
    (Corollary 5.7).  The printed 'reference' line quotes the centred scale 1/(3 pi sqrt 3) of
    Dolgopyat and Sarig (2020, Thm. 2.1) and is kept unchanged so that the transcript still matches
    (session S18c, finding CG-16).  For a symmetric Cauchy law median |X| equals the scale and the
    upper quartile of |X| is tan(3 pi/8) = 2.414 times the median.
"""
import math
import random
import sys
from mpmath import mp, mpf, log10, floor as mfloor, sqrt as msqrt

S = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20261112
assert S >= 1 and seed >= 0, "samples must be a positive integer and the seed nonnegative"
mp.dps = 70
Q = 1 << 160
# digit boundaries log10 d in units of 1/Q, d = 1..10
BETA = [0] + [int(mfloor(log10(mpf(d)) * Q)) for d in range(2, 10)] + [Q]   # log10 d, d = 1..10
P_D = [math.log10(1 + 1 / d) for d in range(1, 10)]


def floor_sum(n, m, a, b):
    """sum_{i=0}^{n-1} floor((a i + b)/m), by the Euclid-like reduction.

    Parameters
    ----------
    n : int
        Number of terms, n >= 0.
    m : int
        Modulus, m >= 1.
    a : int
        Slope, a >= 0.
    b : int
        Offset, b >= 0.

    Returns
    -------
    int
        The exact sum.
    """
    ans = 0
    while True:
        if a >= m:
            # reduction step: (a i + b)/m with a or b at least m splits off an exact part
            ans += (n - 1) * n // 2 * (a // m)
            a %= m
        if b >= m:
            ans += n * (b // m)
            b %= m
        y_max = a * n + b
        if y_max < m:
            return ans
        # swap roles, as in Euclid's algorithm (the floor-sum identity)
        n, b, m, a = y_max // m, y_max % m, a, m


def sum_floor(p, b, N):
    """sum_{n=1}^{N} floor((p n - b)/Q) for 0 <= b < Q.

    Parameters
    ----------
    p : int
        Numerator of alpha = p/Q.
    b : int
        Endpoint beta = b/Q in units of 1/Q.
    N : int
        Number of terms.

    Returns
    -------
    int
        The exact sum.
    """
    # (p n - b)/Q = (p i + p - b)/Q with i = n - 1; add Q to keep the offset nonnegative
    return floor_sum(N, Q, p, p - b + Q) - N


def counts(p, N):
    """C_N(log10 d) = #{n <= N : {n alpha} < log10 d} for d = 1..10.

    Parameters
    ----------
    p : int
        Numerator of alpha = p/Q.
    N : int
        Number of points.

    Returns
    -------
    list of int
        Eleven entries: C(0) = 0, C_N(log10 2), ..., C(1) = N.
    """
    F0 = sum_floor(p, 0, N)
    out = [0]
    for bd in BETA[1:-1]:
        # C_N(beta) = sum floor(n alpha) - sum floor(n alpha - beta)
        out.append(F0 - sum_floor(p, bd, N))
    out.append(N)
    return out


def digit_dev(p, N):
    """The nine deviations Delta_N(d) = count of digit d minus N log10(1 + 1/d).

    Parameters
    ----------
    p : int
        Numerator of alpha = p/Q.
    N : int
        Number of points.

    Returns
    -------
    list of float
        Delta_N(1), ..., Delta_N(9).
    """
    C = counts(p, N)
    return [(Q * (C[d + 1] - C[d]) - N * (BETA[d + 1] - BETA[d])) / Q for d in range(9)]


def sawtooth(p, N):
    """The sawtooth Birkhoff sum sum_{n=1}^{N} ({n alpha} - 1/2), from an exact numerator.

    Parameters
    ----------
    p : int
        Numerator of alpha = p/Q.
    N : int
        Number of terms.

    Returns
    -------
    float
        S_N(alpha, 0).
    """
    F0 = sum_floor(p, 0, N)
    num = p * N * (N + 1) - 2 * Q * F0 - N * Q   # exact: 2Q * sum({n alpha} - 1/2)
    return num / (2 * Q)


def sawtooth_x(p, x, N):
    """sum_{n=1}^{N} ({x + n alpha} - 1/2) for a starting point x = xq/Q.

    Parameters
    ----------
    p : int
        Numerator of alpha = p/Q.
    x : int
        Starting point in units of 1/Q, 0 <= x < Q.
    N : int
        Number of terms.

    Returns
    -------
    float
        S_N(alpha, x).
    """
    F = sum_floor(p, Q - x, N) + N          # sum floor((p n + x)/Q) = sum floor((p n - (Q - x))/Q) + N
    num = p * N * (N + 1) + 2 * N * x - 2 * Q * F - N * Q
    return num / (2 * Q)


def q(vals, t):
    """Empirical quantile of a list (lower order statistic).

    Parameters
    ----------
    vals : list of float
        Sample.
    t : float
        Level in [0, 1].

    Returns
    -------
    float
        The value at position floor(t len) of the sorted sample.
    """
    v = sorted(vals)
    return v[min(len(v) - 1, int(t * len(v)))]


rng = random.Random(seed)
print(f"samples {S}, seed {seed}")
print("\nA. annealed: alpha uniform, N uniform on {1..M}")
print("   M        stat        median|X|   q75|X|/median   median(X)")
for M in (10 ** 4, 10 ** 6, 10 ** 9, 10 ** 12, 10 ** 15, 10 ** 18):
    L = math.log(M)
    saw, dig = [], [[] for _ in range(9)]
    for _ in range(S):
        # part A: alpha uniform on the 2^160 grid, N uniform on {1..M} (the setting of Theorem 5.6)
        p = rng.randrange(1, Q)
        N = rng.randrange(1, M + 1)
        # normalization by ln M, as in Theorem 5.6 and Table 1
        saw.append(sawtooth(p, N) / L)
        dd = digit_dev(p, N)
        for d in range(9):
            dig[d].append(dd[d] / L)
    # median of |X| estimates the Cauchy scale; q75/median is 2.414 for a Cauchy law (Table 1)
    a = [abs(x) for x in saw]
    print(f"   1e{round(math.log10(M)):<3d}  sawtooth    {q(a, .5):.4f}      {q(a, .75) / q(a, .5):.3f}          {q(saw, .5):+.4f}")
    for d in range(9):
        a = [abs(x) for x in dig[d]]
        print(f"   1e{round(math.log10(M)):<3d}  digit {d + 1}     {q(a, .5):.4f}      {q(a, .75) / q(a, .5):.3f}          {q(dig[d], .5):+.4f}")
print(f"   reference: Cauchy scale for the sawtooth 1/(3 pi sqrt 3) = {1 / (3 * math.pi * math.sqrt(3)):.4f}; Cauchy q75/median of |X| = {math.tan(3 * math.pi / 8):.3f}")

print("\nA2. annealed sawtooth with a fixed generic starting point x = {sqrt 2} (Dolgopyat-Sarig setting)")
# starting point x = {sqrt 2} in units of 1/Q (Corollary 5.7)
xs = int(mfloor((msqrt(2) - 1) * Q))
for M in (10 ** 6, 10 ** 12, 10 ** 18):
    L = math.log(M)
    v = []
    for _ in range(S):
        p = rng.randrange(1, Q)
        N = rng.randrange(1, M + 1)
        v.append(sawtooth_x(p, xs, N) / L)
    a = [abs(t) for t in v]
    print(f"   1e{round(math.log10(M)):<3d}  median|X| {q(a, .5):.4f}  q75/median {q(a, .75) / q(a, .5):.3f}  median {q(v, .5):+.4f}")
print(f"   x = 0 heuristic (resonance amplitude (theta^2 - theta)/2): scale 1/(2 pi) = {1 / (2 * math.pi):.4f}")

print("\nB. quenched: alpha = log10 2, N uniform on {1..M}; digit 1 (bounded by Kesten) and digits 2, 7")
# alpha = log10 2 on the 2^160 grid
p2 = int(mfloor(log10(mpf(2)) * Q))
for M in (10 ** 4, 10 ** 6, 10 ** 8, 10 ** 10, 10 ** 12):
    L = math.log(M)
    dig = [[] for _ in range(9)]
    # part B: one fixed base, only N random (Theorem 5.4: no temporal limit law)
    for _ in range(S // 4):
        N = rng.randrange(1, M + 1)
        dd = digit_dev(p2, N)
        for d in range(9):
            dig[d].append(dd[d])
    row = []
    for d in (0, 1, 6):
        row.append(f"d={d + 1}: med {q(dig[d], .5) / L:+.3f} IQR/lnM {(q(dig[d], .75) - q(dig[d], .25)) / L:.3f} max|.| {max(abs(x) for x in dig[d]):.2f}")
    print(f"   1e{round(math.log10(M)):<3d} " + " | ".join(row))

print("\nC. control (Beck): alpha = 1/phi, beta = 1/2, N uniform on {1..M}")
# alpha = 1/phi on the 2^160 grid
pg = int(mfloor((msqrt(5) - 1) / 2 * Q))
for M in (10 ** 4, 10 ** 6, 10 ** 9, 10 ** 12):
    L = math.log(M)
    vals = []
    for _ in range(S // 4):
        N = rng.randrange(1, M + 1)
        # part C: count of {n/phi} in [0, 1/2), Beck's setting (Remark 5.5)
        c = sum_floor(pg, 0, N) - sum_floor(pg, Q // 2, N)
        vals.append(c - N / 2)
    # interquartile range: growth like sqrt(ln M) under Beck's theorem (Remark 5.5)
    iqr = q(vals, .75) - q(vals, .25)
    print(f"   1e{round(math.log10(M)):<3d} IQR/sqrt(lnM) {iqr / math.sqrt(L):.3f}  IQR/lnM {iqr / L:.3f}  median/lnM {q(vals, .5) / L:+.3f}")
