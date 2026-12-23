"""Certified leading digits of r^n, and the statistics of their counts.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v1_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7

The leading digit of r^n is d exactly when {n alpha} lies in [log10 d, log10(d+1)), alpha = log10 r.
Index convention: the paper numbers digits d = 1..9; lists here are indexed d - 1 = 0..8.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence

from mpmath import mpf

from .continued import log10_scaled

__all__ = ["BENFORD", "DigitStream", "mad", "q_statistic", "significand_digits"]

BENFORD = tuple(math.log10(1 + 1 / d) for d in range(1, 10))  # p_d = log10(1 + 1/d)
DIGITS = 60  # decimals of the scaled integers: the error n 10^-60 stays far below any gap met
EXACT_POWERS = 64  # small powers of an integer base can sit on a boundary (2, 4, 8), so read them exactly


class DigitStream:
    """Leading digits of r^n for n = 1, 2, ..., with a certificate.

    {n alpha} is kept as an integer in units of 10^-60 and updated by one addition, so its error
    after n steps is below n + 2 units.  ``min_gap`` records the smallest distance from any point
    to a digit boundary.  Every digit is certified when ``min_gap`` exceeds the error.

    Parameters
    ----------
    base : int or mpmath.mpf
        The base r > 1.
    exact_powers : int, optional
        For an integer base, read the first ``exact_powers`` digits from the exact integers r^n.
        Powers such as 2, 4 and 8 sit exactly on a digit boundary, where rounded logarithms fail.

    Raises
    ------
    ValueError
        If ``base`` is not greater than 1.

    Examples
    --------
    >>> stream = DigitStream(2)
    >>> [d for _, d in stream.run(10)]
    [2, 4, 8, 1, 3, 6, 1, 2, 5, 1]
    >>> _ = [None for _ in stream.run(1000)]
    >>> stream.certified
    True
    """

    def __init__(self, base: int | mpf, exact_powers: int = EXACT_POWERS) -> None:
        if not base > 1:
            raise ValueError(f"base must exceed 1, got {base}")
        self.base = base
        self.scale = 10**DIGITS
        self.step = log10_scaled(base, self.scale) % self.scale  # {alpha} in units of 10^-60
        self.bounds = [log10_scaled(d, self.scale) for d in range(1, 11)]
        self.exact_powers = exact_powers if isinstance(base, int) else 0
        self.counts = [0] * 9
        self.min_gap = self.scale
        self.n = 0

    def run(self, nmax: int, gap_from: int = 1) -> Iterator[tuple[int, int]]:
        """Yield (n, digit) for n = 1..nmax and update ``counts`` and ``min_gap``.

        Parameters
        ----------
        nmax : int
            Last exponent.
        gap_from : int, optional
            First n whose distance to a boundary enters ``min_gap`` (2 for base 7, where
            {alpha} itself is a boundary and the integer comparison is exact).

        Yields
        ------
        (int, int)
            The exponent n and the leading digit of r^n, in 1..9.
        """
        scale, step, bounds = self.scale, self.step, self.bounds
        counts = self.counts = [0] * 9
        self.min_gap = scale
        x = 0
        for n in range(1, nmax + 1):
            x += step  # {n alpha} = {(n - 1) alpha} + {alpha} mod 1, in units of 10^-60
            if x >= scale:
                x -= scale
            if n <= self.exact_powers:
                i = int(str(self.base**n)[0]) - 1
            else:
                i, high = 0, 9
                while high - i > 1:  # bisection for bounds[i] <= x < bounds[i + 1]
                    mid = (i + high) // 2
                    if x >= bounds[mid]:
                        i = mid
                    else:
                        high = mid
                if n >= gap_from:
                    gap = min(x - bounds[i], bounds[i + 1] - x)
                    if gap < self.min_gap:
                        self.min_gap = gap
            counts[i] += 1
            self.n = n
            yield n, i + 1

    @property
    def error(self) -> int:
        """Bound on the accumulated rounding error of {n alpha}, in units of 10^-60."""
        return self.n + 2

    @property
    def certified(self) -> bool:
        """True when no point came within the error bound of a digit boundary."""
        return self.min_gap > self.error


def mad(counts: Sequence[int], n: int) -> float:
    """Mean absolute deviation of digit frequencies from Benford's law.

    Parameters
    ----------
    counts : sequence of int
        Counts of the digits 1..9.
    n : int
        Number of terms, n >= 1.

    Returns
    -------
    float
        MAD(n) = (1/9) sum_d |counts_d/n - log10(1 + 1/d)|.

    Raises
    ------
    ValueError
        If there are not nine counts or n < 1.

    Examples
    --------
    >>> round(mad([301, 176, 125, 97, 79, 67, 58, 51, 46], 1000), 6)
    0.000101
    >>> mad([1, 2], 3)
    Traceback (most recent call last):
        ...
    ValueError: need nine counts and n >= 1, got 2 counts and n = 3
    """
    if len(counts) != 9 or n < 1:
        raise ValueError(f"need nine counts and n >= 1, got {len(counts)} counts and n = {n}")
    return sum(abs(counts[i] / n - BENFORD[i]) for i in range(9)) / 9


def q_statistic(deviations: Sequence[float], n: int) -> float:
    """Normalized squared deviation Q_N = sum_d Delta_N(d)^2/(N p_d).

    Parameters
    ----------
    deviations : sequence of float
        The nine deviations Delta_N(d) = count_d - N p_d.
    n : int
        Number of terms N, at least 1.

    Returns
    -------
    float
        Q_N.  It is deterministic; it is not a test statistic.

    Raises
    ------
    ValueError
        If there are not nine deviations or n < 1.

    Examples
    --------
    >>> q_statistic([0.0] * 9, 100)
    0
    >>> round(q_statistic([1.0] + [0.0] * 8, 100), 6)
    0.033219
    """
    if len(deviations) != 9 or n < 1:
        raise ValueError(f"need nine deviations and n >= 1, got {len(deviations)} and n = {n}")
    total = sum(deviations[i] ** 2 / (n * BENFORD[i]) for i in range(9))
    return total or 0


def significand_digits(base: int, nmax: int) -> Iterator[tuple[int, int]]:
    """Leading digits of base^n from the integer significand, without logarithms.

    The significand is kept as an integer with 60 guard digits; one step truncates by less than
    10^-59, far below any digit-boundary gap that occurs for n <= 10^6.

    Parameters
    ----------
    base : int
        Integer base, 2 <= base <= 9.
    nmax : int
        Last exponent.

    Yields
    ------
    (int, int)
        The exponent n and the leading digit of base^n.

    Raises
    ------
    ValueError
        If ``base`` is outside 2..9.

    Examples
    --------
    >>> [d for _, d in significand_digits(7, 6)]
    [7, 4, 3, 2, 1, 1]
    >>> next(significand_digits(10, 3))
    Traceback (most recent call last):
        ...
    ValueError: base must lie in 2..9, got 10
    """
    if not 2 <= base <= 9:
        raise ValueError(f"base must lie in 2..9, got {base}")
    scale = 10**DIGITS
    m = scale
    for n in range(1, nmax + 1):
        m *= base  # the significand of base^n lies in [1, 10): divide by 10 at most once
        if m >= 10 * scale:
            m //= 10
        yield n, m // scale
