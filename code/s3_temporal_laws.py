"""s3_temporal_laws.py -- temporal and annealed laws of the Benford counting deviations.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Table 1 [tab:annealed] (Section 5.3 [sec:annealed]): the observed medians of |Delta_N(d)|/log M over
    40,000 pairs (r, N) at M = 10^12 and 10^18 are part A of this script (table1_m100.py gives the row
    10^100), and the upper-quartile-to-median ratios 2.24-2.37 of the evidence paragraph are its
    'q75|X|/median' column at M = 10^18.  Part A2 concerns Corollary 5.7 [cor:onestart] (a fixed
    starting point), part B Theorem 5.4 [thm:no-tdlt] and Remark 5.3 [rem:fluct-typical] (a fixed base:
    no temporal limit law; digit 1 of r = 2 bounded by Kesten's theorem), and part C
    Remark 5.5 [rem:no-clt-bounded-type] (Beck's temporal central limit theorem at bounded type with a
    rational endpoint).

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

Output
    Blocks A, A2, B and C as tables on stdout.  Saved log: s3_temporal_laws_output.txt (defaults).

Runtime
    About 40 s.

Dependencies
    Python 3.10+, mpmath; the package benford_rotations in code/.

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
    (Corollary 5.7 [cor:onestart]).  For a symmetric Cauchy law the median of |X| equals the scale, and
    the upper quartile of |X| is tan(3 pi/8) = 2.414 times the median.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

from mpmath import mp, sqrt

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.amplitude import CAUCHY_QUARTILE_RATIO
from benford_rotations.cli import at_least, parser
from benford_rotations.floorsum import RotationCounter, order_quantile

__all__ = ["annealed_sample", "half_interval_deviations", "main", "quenched_sample"]

ANNEALED_EXPONENTS = (4, 6, 9, 12, 15, 18)  # Table 1 [tab:annealed] prints 12 and 18
FIXED_START_EXPONENTS = (6, 12, 18)
QUENCHED_EXPONENTS = (4, 6, 8, 10, 12)
CONTROL_EXPONENTS = (4, 6, 9, 12)
QUENCHED_DIGITS = (1, 2, 7)
SEED = 20261112


def annealed_sample(
    counter: RotationCounter, exponent: int, samples: int, rng: random.Random
) -> tuple[list[float], list[list[float]]]:
    """Sample T/ln M and Delta(d)/ln M for alpha uniform and N uniform on {1..M}.

    Parameters
    ----------
    counter : RotationCounter
        Exact counter on the grid 1/Q.
    exponent : int
        log10 M.
    samples : int
        Number of pairs (alpha, N).
    rng : random.Random
        Seeded generator.

    Returns
    -------
    (list of float, list of list of float)
        The sawtooth sums and, for each digit, the deviations, all divided by ln M.

    Raises
    ------
    ValueError
        If ``samples`` is less than 1.

    Examples
    --------
    >>> saw, digits = annealed_sample(RotationCounter(), 6, 20, random.Random(3))
    >>> len(saw), len(digits), len(digits[8])
    (20, 9, 20)
    >>> annealed_sample(RotationCounter(), 6, 0, random.Random(3))
    Traceback (most recent call last):
        ...
    ValueError: samples must be at least 1, got 0
    """
    if samples < 1:
        raise ValueError(f"samples must be at least 1, got {samples}")
    log_m = math.log(10**exponent)
    saw: list[float] = []
    digits: list[list[float]] = [[] for _ in range(9)]
    for _ in range(samples):
        # the setting of Theorem 5.6 [thm:annealed]: r = 10^alpha with a smooth density, N uniform on {1..M}
        p = rng.randrange(1, counter.Q)
        n = rng.randrange(1, 10**exponent + 1)
        saw.append(counter.sawtooth(p, n) / log_m)
        for column, delta in zip(digits, counter.digit_deviations(p, n), strict=True):
            column.append(delta / log_m)
    return saw, digits


def quenched_sample(
    counter: RotationCounter, p: int, exponent: int, samples: int, rng: random.Random
) -> list[list[float]]:
    """Sample Delta_N(d) for one fixed base, N uniform on {1..M}.

    Parameters
    ----------
    counter : RotationCounter
        Exact counter.
    p : int
        Grid point of alpha = log10 r.
    exponent : int
        log10 M.
    samples : int
        Number of values of N.
    rng : random.Random
        Seeded generator.

    Returns
    -------
    list of list of float
        The deviations for the digits 1..9, not normalized.

    Examples
    --------
    >>> rc = RotationCounter()
    >>> d = quenched_sample(rc, rc.grid_log10(2), 6, 200, random.Random(3))
    >>> max(abs(x) for x in d[0]) < 3        # digit 1 of base 2 is bounded (Kesten)
    True
    >>> len(d)
    9
    """
    digits: list[list[float]] = [[] for _ in range(9)]
    for _ in range(samples):
        n = rng.randrange(1, 10**exponent + 1)
        for column, delta in zip(digits, counter.digit_deviations(p, n), strict=True):
            column.append(delta)
    return digits


def half_interval_deviations(
    counter: RotationCounter, p: int, exponent: int, samples: int, rng: random.Random
) -> list[float]:
    """Sample #{n <= N : {n alpha} < 1/2} - N/2, Beck's setting (Remark 5.5 [rem:no-clt-bounded-type]).

    Parameters
    ----------
    counter, p, exponent, samples, rng
        As in ``quenched_sample``.

    Returns
    -------
    list of float
        The deviations.

    Examples
    --------
    >>> rc = RotationCounter()
    >>> from mpmath import sqrt
    >>> v = half_interval_deviations(rc, rc.grid((sqrt(5) - 1) / 2), 6, 100, random.Random(3))
    >>> max(abs(x) for x in v) < 6
    True
    >>> all(2 * x == int(2 * x) for x in v)
    True
    """
    out = []
    for _ in range(samples):
        n = rng.randrange(1, 10**exponent + 1)
        out.append(counter.count_below(p, counter.Q // 2, n) - n / 2)
    return out


def _spread(values: list[float]) -> tuple[float, float, float]:
    # median of |X| (the scale of a Cauchy law), upper quartile over median, and median of X
    size = [abs(x) for x in values]
    median = order_quantile(size, 0.5)
    return median, order_quantile(size, 0.75) / median, order_quantile(values, 0.5)


def _iqr(values: list[float]) -> float:
    return order_quantile(values, 0.75) - order_quantile(values, 0.25)


def main(argv: list[str] | None = None) -> int:
    """Run blocks A, A2, B and C and print their tables; see the header."""
    p = parser(__doc__)
    p.add_argument("samples", nargs="?", type=at_least(1), default=40000)
    p.add_argument("seed", nargs="?", type=at_least(0), default=SEED)
    args = p.parse_args(argv)
    mp.dps = 70
    counter, rng = RotationCounter(), random.Random(args.seed)
    print(f"samples {args.samples}, seed {args.seed}")

    print("\nA. annealed: alpha uniform, N uniform on {1..M}")
    print("   M        stat        median|X|   q75|X|/median   median(X)")
    for e in ANNEALED_EXPONENTS:
        saw, digits = annealed_sample(counter, e, args.samples, rng)
        rows = [("sawtooth ", saw)] + [(f"digit {d + 1}  ", digits[d]) for d in range(9)]
        for name, values in rows:
            scale, ratio, centre = _spread(values)
            print(f"   1e{e:<3d}  {name}   {scale:.4f}      {ratio:.3f}          {centre:+.4f}")
    # the statistic is the raw sum from x = 0, so its scale is that of Corollary 5.7 [cor:onestart]
    print(f"   reference: this raw sum from x = 0 has Cauchy scale 1/(2 pi) = {1 / (2 * math.pi):.4f} "
          f"(centred sums: 1/(3 pi sqrt 3) = {1 / (3 * math.pi * math.sqrt(3)):.4f}); "
          f"Cauchy q75/median of |X| = {CAUCHY_QUARTILE_RATIO:.3f}")

    print("\nA2. annealed sawtooth with a fixed generic starting point x = {sqrt 2} (Dolgopyat-Sarig setting)")
    start = counter.grid(sqrt(2))
    for e in FIXED_START_EXPONENTS:
        values = []
        for _ in range(args.samples):
            alpha = rng.randrange(1, counter.Q)
            n = rng.randrange(1, 10**e + 1)
            values.append(counter.sawtooth(alpha, n, start) / math.log(10**e))
        scale, ratio, centre = _spread(values)
        print(f"   1e{e:<3d}  median|X| {scale:.4f}  q75/median {ratio:.3f}  median {centre:+.4f}")
    print("   x = 0 heuristic (resonance amplitude (theta^2 - theta)/2): "
          f"scale 1/(2 pi) = {1 / (2 * math.pi):.4f}")

    print("\nB. quenched: alpha = log10 2, N uniform on {1..M}; digit 1 (bounded by Kesten) and digits 2, 7")
    for e in QUENCHED_EXPONENTS:
        log_m = math.log(10**e)
        digits = quenched_sample(counter, counter.grid_log10(2), e, args.samples // 4, rng)
        row = []
        for d in QUENCHED_DIGITS:
            v = digits[d - 1]
            row.append(f"d={d}: med {order_quantile(v, 0.5) / log_m:+.3f} IQR/lnM {_iqr(v) / log_m:.3f} "
                       f"max|.| {max(abs(x) for x in v):.2f}")
        print(f"   1e{e:<3d} " + " | ".join(row))

    print("\nC. control (Beck): alpha = 1/phi, beta = 1/2, N uniform on {1..M}")
    golden = counter.grid((sqrt(5) - 1) / 2)
    for e in CONTROL_EXPONENTS:
        log_m = math.log(10**e)
        v = half_interval_deviations(counter, golden, e, args.samples // 4, rng)
        # the spread grows like sqrt(ln M) under Beck's theorem (Remark 5.5 [rem:no-clt-bounded-type]),
        # not like ln M
        print(f"   1e{e:<3d} IQR/sqrt(lnM) {_iqr(v) / math.sqrt(log_m):.3f}  IQR/lnM {_iqr(v) / log_m:.3f}  "
              f"median/lnM {order_quantile(v, 0.5) / log_m:+.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
