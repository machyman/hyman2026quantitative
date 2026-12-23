"""Star discrepancy and Niederreiter's bound.

Author:         James M. Hyman, Department of Mathematics, Tulane University Version:        v1_0_0
(2026-12-22) Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations
(manuscript) BibTeX key:     hyman2026quantitative Source version: v2_5_7 Implements:
Theorem S7.4 [SI:thm:main]; the dashed curves of Figure S1 [SI:fig:S-quadratic-discrepancy] """

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

__all__ = ["GOLDEN", "niederreiter_bound", "niederreiter_coefficient", "star_discrepancy"]

GOLDEN = (1 + math.sqrt(5)) / 2


def star_discrepancy(points: ArrayLike) -> float:
    """Star discrepancy D*_N of a finite set of points in [0, 1).

    Parameters
    ----------
    points : array_like
        The N points, in any order.

    Returns
    -------
    float
        D*_N = 1/(2N) + max_i |y_(i) - (2i - 1)/(2N)| over the sorted points.

    Raises
    ------
    ValueError
        If there is no point, or a point is outside [0, 1].

    Examples
    --------
    >>> star_discrepancy([0.5])
    0.5
    >>> round(star_discrepancy([0.125, 0.375, 0.625, 0.875]), 6)
    0.125
    """
    y = np.sort(np.asarray(points, dtype=float))
    n = len(y)
    if n == 0 or y[0] < 0 or y[-1] > 1:
        raise ValueError(f"need at least one point, all in [0, 1]; got {n} points")
    i = np.arange(1, n + 1, dtype=float)
    return float(1.0 / (2.0 * n) + np.max(np.abs(y - (2.0 * i - 1.0) / (2.0 * n))))


def niederreiter_coefficient(m: float) -> float:
    """Coefficient 1/log phi + M/log(M + 1) of log N in Niederreiter's bound.

    Parameters
    ----------
    m : float
        Bound M >= 1 on the partial quotients.

    Returns
    -------
    float
        The coefficient (13.2447 for M = 42).

    Raises
    ------
    ValueError
        If M is less than 1.

    Examples
    --------
    >>> round(niederreiter_coefficient(42), 4)
    13.2447
    >>> niederreiter_coefficient(0)
    Traceback (most recent call last):
        ...
    ValueError: M must be at least 1, got 0
    """
    if m < 1:
        raise ValueError(f"M must be at least 1, got {m}")
    return 1 / math.log(GOLDEN) + m / math.log(m + 1)


def niederreiter_bound(n: int, m: float) -> float:
    """Niederreiter's bound (3 + C(M) log N)/N for the discrepancy of ({n alpha}).

    Parameters
    ----------
    n : int
        Number of points N >= 1.
    m : float
        Bound M on the partial quotients that enter up to N.

    Returns
    -------
    float
        The upper bound for D_N.

    Raises
    ------
    ValueError
        If N is less than 1.

    Examples
    --------
    >>> round(niederreiter_bound(10**6, 42), 7)
    0.000186
    >>> niederreiter_bound(1, 1)
    3.0
    """
    if n < 1:
        raise ValueError(f"N must be at least 1, got {n}")
    return (3 + niederreiter_coefficient(m) * math.log(n)) / n
