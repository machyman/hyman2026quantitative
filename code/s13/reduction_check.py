#!/usr/bin/env python3
"""reduction_check.py -- sanity check of the reduction to a cotangent sum (scratch, not evidence).

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Section 5.3 [sec:annealed], the term that centring removes: the mean M_N(alpha, 0) = (1/N) sum_{n <=
    N} S_n(alpha, 0) is compared with -(1/(2 pi)) sum_{j <= N} cot(pi j alpha)/j, the cotangent sum of
    Theorem 5.12 [thm:twisted-cot] with beta = 0.

Method
    Float64 sums for 40 random alpha and N = 200,000, both sides divided by ln N.

Usage
    python3 -I reduction_check.py

Output
    The median of |M/ln N|, the median and 90th percentile of the difference, and eight rows.  Saved
    log: reduction_check_output.txt.

Runtime
    About 2 s.

Dependencies
    Python 3.10+, NumPy; the package benford_rotations in code/.

Reproducibility
    Seed fixed: numpy default_rng(20261120).

References
    Borda, Fruhwirth and Hauke (2025). Limit laws for cotangent and Diophantine
        sums. Selecta Math. (N.S.) 31 (arXiv 2308.12085).
    Dolgopyat and Sarig (2020). Quenched and annealed temporal limit theorems for
        circle rotations. Asterisque 415.

Notes
    A control, not a proof: the statements are proved in Supplement
    Section S1 [SI:sec:S-uniform-phases].
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the folder that holds benford_rotations

from benford_rotations.cli import parser

__all__ = ["cotangent_side", "main", "mean_birkhoff_sum"]

SEED = 20261120
N, ALPHAS, SHOWN = 200_000, 40, 8


def mean_birkhoff_sum(alpha: float, n: int) -> float:
    """Average over m <= n of the sums S_m = sum_{k <= m} ({k alpha} - 1/2).

    Parameters
    ----------
    alpha : float
        Rotation number.
    n : int
        Number of terms, at least 1.

    Returns
    -------
    float
        The mean M_n.

    Raises
    ------
    ValueError
        If ``n`` is less than 1.

    Examples
    --------
    >>> mean_birkhoff_sum(0.25, 2)            # S_1 = -1/4, S_2 = -1/4
    -0.25
    >>> mean_birkhoff_sum(0.25, 0)
    Traceback (most recent call last):
        ...
    ValueError: n must be at least 1, got 0
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    k = np.arange(1, n + 1, dtype=np.float64)
    return float(np.cumsum(np.mod(k * alpha, 1.0) - 0.5).mean())


def cotangent_side(alpha: float, n: int) -> float:
    """The sum -(1/(2 pi)) sum_{j <= n} cot(pi j alpha)/j.

    Parameters
    ----------
    alpha : float
        Rotation number, not a fraction with denominator at most n.
    n : int
        Number of terms, at least 1.

    Returns
    -------
    float
        The sum.

    Raises
    ------
    ValueError
        If ``n`` is less than 1.

    Examples
    --------
    >>> round(cotangent_side(0.25, 1), 6)     # -1/(2 pi)
    -0.159155
    >>> cotangent_side(0.25, 0)
    Traceback (most recent call last):
        ...
    ValueError: n must be at least 1, got 0
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    j = np.arange(1, n + 1, dtype=np.float64)
    return float(-np.sum(1.0 / np.tan(np.pi * np.mod(j * alpha, 1.0)) / j) / (2 * np.pi))


def main(argv: list[str] | None = None) -> int:
    """Compare both sides, divided by ln N, for forty random alpha; see the header."""
    parser(__doc__).parse_args(argv)
    rng = np.random.default_rng(SEED)
    log_n = np.log(N)
    rows = []
    for _ in range(ALPHAS):
        alpha = rng.random()
        rows.append((alpha, mean_birkhoff_sum(alpha, N) / log_n, cotangent_side(alpha, N) / log_n))
    left = np.array([r[1] for r in rows])
    gap = np.abs(left - np.array([r[2] for r in rows]))
    print(f"median |M/lnN| = {np.median(np.abs(left)):.6f}")
    print(f"median |M/lnN - (-cot/2pi)/lnN| = {np.median(gap):.6f}  90th pct = {np.quantile(gap, 0.9):.6f}")
    for alpha, mean, cotangent in rows[:SHOWN]:
        print(f"alpha={alpha:.6f}  M/lnN={mean: .4f}  -cotsum/(2pi lnN)={cotangent: .4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
