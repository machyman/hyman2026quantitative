#!/usr/bin/env python3
"""table1_m100.py -- the annealed medians of Table 1 [tab:annealed] at M = 10^100, by exact counts.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v1_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7

Paper anchor
    Table 1 [tab:annealed] (Section 5.3 [sec:annealed]), the row 'Observed, M = 10^100', and the
    sentences on it in the evidence paragraph after Theorem 5.6 [thm:annealed]; the quartiles of N
    MAD(N)/log M belong to Corollary 5.9 [cor:dependence].

Method
    The computation of s3_temporal_laws.py, part A, at a range that no enumeration could reach.
    alpha = p/Q is uniform on a grid with Q = 2^786 and N is uniform on {1, ..., 10^100}.  Each digit
    count is exact for p/Q: it is a difference of floor sums, computed in O(log N) steps on integers.
    The orbit of p/Q stands in for that of an irrational: Q exceeds N^2 by a factor of about 2^120.
    For every pair the program records |Delta_N(d)|/log M for the nine digits, and their mean, which
    is N MAD(N)/log M.  A median of |X| estimates the scale of a Cauchy law; its relative standard
    error for n samples is pi/(2 sqrt n), 0.8 percent for the default 40,000.

Usage
    python3 -I table1_m100.py [samples] [seed]     defaults 40000 and 20261222
    A quick look: python3 -I table1_m100.py 2000

Output
    One line per digit: the median, the predicted scale rho_d, the deviation in percent, and the ratio
    of the upper quartile to the median (2.41 for a Cauchy law).  Then the largest deviation, the
    mean of the ratios, and the quartiles of N MAD(N)/log M.  Saved log: table1_m100_output.txt.

Runtime
    About 4 minutes with the defaults.

Dependencies
    Python 3.10+, mpmath; the package benford_rotations beside this file.

Reproducibility
    Seed fixed: random.Random(20261222) by default.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.amplitude import CAUCHY_QUARTILE_RATIO, DIGIT_SCALES
from benford_rotations.cli import at_least, parser
from benford_rotations.floorsum import RotationCounter, order_quantile

__all__ = ["annealed_sample", "main"]

EXPONENT = 100  # M = 10^100
SEED = 20261222


def annealed_sample(exponent: int, samples: int, rng: random.Random) -> list[list[float]]:
    """Draw |Delta_N(d)|/log M for random pairs (alpha, N), N <= M = 10^exponent.

    Parameters
    ----------
    exponent : int
        log10 M, at least 1.
    samples : int
        Number of pairs, at least 1.
    rng : random.Random
        Seeded generator.

    Returns
    -------
    list of list of float
        Entry d - 1 holds the sample for digit d; entry 9 holds N MAD(N)/log M.

    Raises
    ------
    ValueError
        If ``exponent`` or ``samples`` is less than 1.

    Examples
    --------
    >>> out = annealed_sample(6, 50, random.Random(1))
    >>> len(out), len(out[0])
    (10, 50)
    >>> annealed_sample(0, 50, random.Random(1))
    Traceback (most recent call last):
        ...
    ValueError: need exponent >= 1 and samples >= 1, got 0 and 50
    """
    if exponent < 1 or samples < 1:
        raise ValueError(f"need exponent >= 1 and samples >= 1, got {exponent} and {samples}")
    m = 10**exponent
    log_m = exponent * math.log(10)
    counter = RotationCounter.for_range(m)
    columns: list[list[float]] = [[] for _ in range(10)]
    for _ in range(samples):
        p = rng.randrange(1, counter.Q)  # alpha uniform on the grid
        n = rng.randrange(1, m + 1)  # N uniform on {1..M}: the setting of Theorem 5.6 [thm:annealed]
        scaled = [abs(x) / log_m for x in counter.digit_deviations(p, n)]
        for column, value in zip(columns, scaled, strict=False):
            column.append(value)
        columns[9].append(sum(scaled) / 9)  # N MAD(N) = (1/9) sum_d |Delta_N(d)|
    return columns


def main(argv: list[str] | None = None) -> int:
    """Run the experiment and print the row of Table 1 [tab:annealed]; see the header for the output."""
    p = parser(__doc__)
    p.add_argument("samples", nargs="?", type=at_least(1), default=40000)
    p.add_argument("seed", nargs="?", type=at_least(0), default=SEED)
    args = p.parse_args(argv)
    columns = annealed_sample(EXPONENT, args.samples, random.Random(args.seed))
    print(f"M = 1e{EXPONENT}, samples {args.samples}, seed {args.seed}")
    print("digit   median|X|   rho_d    deviation   q75/median")
    deviations, ratios = [], []
    for i, rho in enumerate(DIGIT_SCALES):
        median = order_quantile(columns[i], 0.5)
        ratios.append(order_quantile(columns[i], 0.75) / median)
        deviations.append(100 * (median / rho - 1))
        print(f"  {i + 1}      {median:.4f}     {rho:.4f}    {deviations[-1]:+5.1f}%      {ratios[-1]:.3f}")
    worst = max(range(9), key=lambda i: abs(deviations[i]))
    print(f"largest deviation {abs(deviations[worst]):.1f}% (digit {worst + 1}); "
          f"relative s.e. of a median {100 * math.pi / (2 * math.sqrt(args.samples)):.1f}%")
    print(f"q75/median: {min(ratios):.3f} to {max(ratios):.3f}, mean {sum(ratios) / 9:.3f}; "
          f"Cauchy {CAUCHY_QUARTILE_RATIO:.3f}")
    quartiles = ", ".join(f"{order_quantile(columns[9], t):.4f}" for t in (0.25, 0.5, 0.75))
    print(f"N MAD(N)/ln M: quartiles {quartiles}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
