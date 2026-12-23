#!/usr/bin/env python3
"""twisted_check.py -- numerical evidence for the twisted cotangent law (Theorem 5.12 [thm:twisted-cot]).

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Theorem 5.12 [thm:twisted-cot]: (1/log N) sum_{j <= N} cot(pi j alpha) cos(2 pi j beta)/j converges
    to the symmetric Cauchy law with scale 12 E|Theta(V)| = 2/(3 sqrt 3) for irrational beta, and with
    scale 1 for beta = 0 (Borda, Fruhwirth and Hauke).

Method
    1. Median of |C_N(alpha; beta)|/ln N over 600 random alpha at N = 200,000, for beta = 0, log10 2,
       log10 3, by summation in float64.
    2. The averaged sum M_N of the sawtooth from beta: by the reduction in the proof, -2 pi M_N/ln N has
       the same limit law.  M_N is exact, from sums of floor and k floor in O(log N) steps, for
       alpha = p/Q with Q above N^2 2^120, at N = 10^18, 10^60 and 10^150.
    For a symmetric Cauchy law the median of |X| is its scale and the upper quartile is
    2.41 times the median.

Usage
    python3 -I twisted_check.py [seed] [samples]     defaults 7 and 10000 (samples for part 2)

Output
    Part 1: one line per beta (median and quartile ratio) and the limits.  Part 2: the same for each
    beta and N, with the standard error of the median.  Saved log: twisted_check_output.txt.

Runtime
    About 90 s.

Dependencies
    Python 3.10+, NumPy, mpmath; the package benford_rotations in code/.

Reproducibility
    Seed fixed, 7 by default: numpy default_rng for part 1, random.Random for part 2.

References
    Borda, Fruhwirth and Hauke (2025). Limit laws for cotangent and Diophantine
        sums. Selecta Math. (N.S.) 31 (arXiv 2308.12085).
    Dolgopyat and Sarig (2020). Quenched and annealed temporal limit theorems for
        circle rotations. Asterisque 415.

Notes
    At N = 200,000 the medians for irrational beta (0.50) are far from the limit 0.385: ln N is only
    12.2.  Part 2 reaches N = 10^150, where they agree with it.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the folder that holds benford_rotations

from benford_rotations.cli import at_least, parser
from benford_rotations.floorsum import RotationCounter, order_quantile

__all__ = ["averaged_sample", "main", "twisted_sample"]

SEED = 7
N, ALPHAS = 200_000, 600  # part 1, direct summation
EXPONENTS, SAMPLES = (18, 60, 150), 10_000  # part 2, exact floor sums at N = 10^e
ENDPOINTS = ((None, "0"), (2, "log10 2"), (7, "log10 7"))
IRRATIONAL_SCALE = 2 / (3 * math.sqrt(3))  # Theorem 5.12 [thm:twisted-cot]


def twisted_sample(beta: float, n: int, alphas: np.ndarray) -> np.ndarray:
    """|C_n(alpha; beta)|/ln n, C_n = sum_{j <= n} cos(2 pi j beta) cot(pi j alpha)/j, by summation.

    Parameters
    ----------
    beta : float
        Endpoint.
    n : int
        Number of terms, at least 2.
    alphas : numpy.ndarray
        Values of alpha.

    Returns
    -------
    numpy.ndarray
        One value per alpha.

    Raises
    ------
    ValueError
        If ``n`` is less than 2.

    Examples
    --------
    >>> round(float(twisted_sample(0.0, 2, np.array([0.3]))[0] * math.log(2)), 6)
    0.564083
    >>> twisted_sample(0.0, 1, np.array([0.3]))
    Traceback (most recent call last):
        ...
    ValueError: n must be at least 2, got 1
    """
    if n < 2:
        raise ValueError(f"n must be at least 2, got {n}")
    j = np.arange(1, n + 1, dtype=np.float64)
    weight = np.cos(2 * np.pi * j * beta) / j
    return np.array([abs(np.dot(1.0 / np.tan(np.pi * np.mod(j * a, 1.0)), weight)) for a in alphas]) / np.log(n)


def averaged_sample(digit: int | None, exponent: int, samples: int, rng: random.Random) -> list[float]:
    """2 pi |M_N|/ln N at N = 10^exponent, M_N the mean Birkhoff sum of the sawtooth from beta.

    By the reduction in the proof of Theorem 5.12 [thm:twisted-cot], -2 pi M_N/ln N and C_N/ln N have
    the same limit law.  M_N is exact, so N can be far beyond the reach of summation.

    Parameters
    ----------
    digit : int or None
        beta = log10 digit, or beta = 0 for None.
    exponent : int
        log10 N, at least 1.
    samples : int
        Number of alpha.
    rng : random.Random
        Seeded generator.

    Returns
    -------
    list of float
        The sample.

    Raises
    ------
    ValueError
        If ``exponent`` is less than 1.

    Examples
    --------
    >>> v = averaged_sample(2, 20, 30, random.Random(1))
    >>> len(v), min(v) >= 0
    (30, True)
    >>> averaged_sample(2, 0, 30, random.Random(1))
    Traceback (most recent call last):
        ...
    ValueError: exponent must be at least 1, got 0
    """
    if exponent < 1:
        raise ValueError(f"exponent must be at least 1, got {exponent}")
    n = 10**exponent
    counter = RotationCounter.for_range(n)
    x = 0 if digit is None else counter.grid_log10(digit)
    log_n = exponent * math.log(10)
    return [2 * math.pi * abs(counter.mean_sawtooth(rng.randrange(1, counter.Q), x, n)) / log_n
            for _ in range(samples)]


def main(argv: list[str] | None = None) -> int:
    """Print the medians by summation and at very large N; see the header."""
    p = parser(__doc__)
    p.add_argument("seed", nargs="?", type=at_least(0), default=SEED)
    p.add_argument("samples", nargs="?", type=at_least(1), default=SAMPLES)
    args = p.parse_args(argv)
    print(f"1. C_N by direct summation, N = {N}, {ALPHAS} random alpha")
    alphas = np.random.default_rng(args.seed).random(ALPHAS)
    for name, beta in (("0", 0.0), ("log10 2", np.log10(2.0)), ("log10 3", np.log10(3.0))):
        x = twisted_sample(beta, N, alphas)
        print(f"beta = {name}: median |C_N|/ln N = {np.median(x):.4f}; "
              f"upper quartile / median = {np.quantile(x, 0.75) / np.median(x):.2f}")
    print(f"limits: 1 for beta = 0 and 2/(3 sqrt 3) = {IRRATIONAL_SCALE:.4f} for beta irrational; "
          "ln N = 12.2 is too small to see them")
    print(f"2. the exact averaged sum at N = 10^e, {args.samples} random alpha")
    rng = random.Random(args.seed)
    for digit, name in ENDPOINTS:
        scale = 1.0 if digit is None else IRRATIONAL_SCALE
        error = math.pi * scale / (2 * math.sqrt(args.samples))
        for e in EXPONENTS:
            v = averaged_sample(digit, e, args.samples, rng)
            median = order_quantile(v, 0.5)
            print(f"beta = {name}, N = 1e{e}: median {median:.4f} +/- {error:.4f} (limit {scale:.4f}); "
                  f"upper quartile / median = {order_quantile(v, 0.75) / median:.2f} (limit 2.41)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
