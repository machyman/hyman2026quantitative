"""Exact counts of {n alpha} in O(log N) steps by floor sums.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v1_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7

alpha = p/Q and the endpoints beta = b/Q are rationals with Q = 2^bits.  Then
#{n <= N : {n alpha} < beta} = sum floor(n alpha) - sum floor(n alpha - beta) is exact for p/Q.
The orbit of p/Q stands in for that of an irrational while N is far below 2^bits.
"""

from __future__ import annotations

from collections.abc import Sequence

from mpmath import floor, mp, mpf, workdps

from .continued import log10_scaled

__all__ = ["RotationCounter", "floor_sum", "order_quantile", "weighted_floor_sums"]


def floor_sum(n: int, m: int, a: int, b: int) -> int:
    """Return sum_{i=0}^{n-1} floor((a i + b)/m), exactly.

    Parameters
    ----------
    n : int
        Number of terms, n >= 0.
    m : int
        Modulus, m >= 1.
    a, b : int
        Slope and offset, both nonnegative.

    Returns
    -------
    int
        The sum, in O(log m) steps.

    Raises
    ------
    ValueError
        If an argument is out of range.

    Examples
    --------
    >>> floor_sum(5, 3, 2, 1)
    7
    >>> floor_sum(5, 0, 2, 1)
    Traceback (most recent call last):
        ...
    ValueError: need n >= 0, m >= 1, a >= 0, b >= 0; got (5, 0, 2, 1)
    """
    if n < 0 or m < 1 or a < 0 or b < 0:
        raise ValueError(f"need n >= 0, m >= 1, a >= 0, b >= 0; got {(n, m, a, b)}")
    total = 0
    while True:
        if a >= m:  # split off the integer part of the slope
            total += (n - 1) * n // 2 * (a // m)
            a %= m
        if b >= m:  # and of the offset
            total += n * (b // m)
            b %= m
        top = a * n + b
        if top < m:
            return total
        # count lattice points by columns instead of rows: the roles of a and m swap, as in Euclid
        n, b, m, a = top // m, top % m, a, m


def weighted_floor_sums(n: int, m: int, a: int, b: int) -> tuple[int, int, int]:
    """Sums of f, i f and f^2 over i = 0..n, with f(i) = floor((a i + b)/m).

    Parameters
    ----------
    n : int
        Last index (inclusive), n >= 0.
    m : int
        Modulus, m >= 1.
    a, b : int
        Slope and offset, both nonnegative.

    Returns
    -------
    (int, int, int)
        (sum f, sum i f, sum f^2).

    Raises
    ------
    ValueError
        If an argument is out of range.

    Examples
    --------
    >>> weighted_floor_sums(4, 3, 2, 1)
    (7, 21, 15)
    >>> weighted_floor_sums(10**30, 7, 3, 2)[0] == floor_sum(10**30 + 1, 7, 3, 2)
    True
    """
    if n < 0 or m < 1 or a < 0 or b < 0:
        raise ValueError(f"need n >= 0, m >= 1, a >= 0, b >= 0; got {(n, m, a, b)}")
    stack = []
    while True:  # descend: (reduce, then swap) until the reduced sum vanishes
        slope, offset = a // m, b // m
        a, b = a % m, b % m
        stack.append((slope, offset, n))
        top = (a * n + b) // m
        if top == 0:
            break
        stack.append((top, None, n))
        a, b, m, n = m, m - b - 1, a, top - 1
    f = g = h = 0
    while stack:  # ascend, undoing each step
        u, v, n = stack.pop()
        if v is None:  # undo a swap
            f, g, h = (
                n * u - f,
                (u * n * (n + 1) - h - f) // 2,
                n * u * (u + 1) - 2 * g - 2 * f - (n * u - f),
            )
        else:  # undo a reduction
            s1, s2 = n * (n + 1) // 2, n * (n + 1) * (2 * n + 1) // 6
            h += u * u * s2 + v * v * (n + 1) + 2 * u * v * s1 + 2 * v * f + 2 * u * g
            g += u * s2 + v * s1
            f += u * s1 + v * (n + 1)
    return f, g, h


class RotationCounter:
    """Exact statistics of the orbit {n p/Q}, Q = 2^bits, for the nine digit intervals.

    Parameters
    ----------
    bits : int, optional
        log2 Q.  For counts up to N take bits well above 2 log2 N (160 serves N <= 10^18).

    Raises
    ------
    ValueError
        If ``bits`` is less than 8.

    Examples
    --------
    >>> rc = RotationCounter()
    >>> p = rc.grid_log10(2)
    >>> [round(x, 3) for x in rc.digit_deviations(p, 1000)[:3]]
    [-0.03, -0.091, 1.061]
    >>> rc.digit_counts(p, 10**18)[0]
    301029995663981195
    """

    def __init__(self, bits: int = 160) -> None:
        if bits < 8:
            raise ValueError(f"bits must be at least 8, got {bits}")
        self.bits = bits
        self.Q = 1 << bits
        self.bounds = [log10_scaled(d, self.Q) for d in range(1, 11)]  # log10 d in units of 1/Q

    @classmethod
    def for_range(cls, nmax: int, margin: int = 120) -> RotationCounter:
        """Counter whose grid is fine enough for all N <= nmax.

        Parameters
        ----------
        nmax : int
            Largest N that will be used.
        margin : int, optional
            Bits beyond 2 log2 nmax.

        Returns
        -------
        RotationCounter
            A counter with bits = 2 log2(nmax) + margin.

        Examples
        --------
        >>> RotationCounter.for_range(10**100).bits
        786
        """
        return cls(2 * nmax.bit_length() + margin)

    def grid(self, x: mpf) -> int:
        """Grid point below {x}: floor(Q {x}) for an mpmath number x."""
        with workdps(max(mp.dps, self.bits // 3 + 20)):
            return int(floor((x - floor(x)) * self.Q))

    def grid_log10(self, r: int) -> int:
        """Grid point below {log10 r} for an integer r >= 1."""
        return log10_scaled(r, self.Q) % self.Q

    def _floor_total(self, p: int, b: int, n: int) -> int:
        # sum_{k=1}^{n} floor((p k - b)/Q) for 0 <= b < Q: put k = i + 1 and add Q to the offset
        return floor_sum(n, self.Q, p, p - b + self.Q) - n

    def count_below(self, p: int, b: int, n: int) -> int:
        """Return #{k <= n : {k p/Q} < b/Q} for 0 <= b < Q."""
        return self._floor_total(p, 0, n) - self._floor_total(p, b, n)

    def digit_counts(self, p: int, n: int) -> list[int]:
        """Number of k <= n with {k p/Q} in [log10 d, log10(d+1)), d = 1..9."""
        base = self._floor_total(p, 0, n)
        below = [0, *(base - self._floor_total(p, b, n) for b in self.bounds[1:-1]), n]
        return [below[i + 1] - below[i] for i in range(9)]

    def digit_deviations(self, p: int, n: int) -> list[float]:
        """The nine deviations Delta_N(d) = count_d - N p_d, exact numerators over Q."""
        width = [self.bounds[i + 1] - self.bounds[i] for i in range(9)]
        return [(self.Q * c - n * w) / self.Q for c, w in zip(self.digit_counts(p, n), width, strict=True)]

    def sawtooth(self, p: int, n: int, x: int = 0) -> float:
        """Birkhoff sum of the sawtooth, sum_{k<=n} ({x/Q + k p/Q} - 1/2), 0 <= x < Q."""
        if x:
            floors = self._floor_total(p, self.Q - x, n) + n
        else:
            floors = self._floor_total(p, 0, n)
        return (p * n * (n + 1) + 2 * n * x - 2 * self.Q * floors - n * self.Q) / (2 * self.Q)

    def mean_sawtooth(self, p: int, x: int, n: int) -> float:
        """Average over m <= n of the Birkhoff sums of the sawtooth from x/Q.

        This is M_n = (1/n) sum_{k<=n} (n + 1 - k) ({x/Q + k p/Q} - 1/2).  By the Fourier series of
        the sawtooth it equals -C_n/(2 pi) up to a bounded term, C_n the twisted cotangent sum of
        Theorem 5.12 [thm:twisted-cot] with beta = x/Q.
        """
        f, g, _ = weighted_floor_sums(n, self.Q, p, x)
        s1, s2 = n * (n + 1) // 2, n * (n + 1) * (2 * n + 1) // 6
        linear = p * ((n + 1) * s1 - s2) + x * ((n + 1) * n - s1)
        floors = (n + 1) * f - g  # the k = 0 term is floor(x/Q) = 0
        return (2 * linear - 2 * self.Q * floors - self.Q * s1) / (2 * self.Q * n)


def order_quantile(values: Sequence[float], level: float) -> float:
    """Empirical quantile: the order statistic at position floor(level * len).

    Parameters
    ----------
    values : sequence of float
        Nonempty sample.
    level : float
        Level in [0, 1].

    Returns
    -------
    float
        The chosen order statistic.

    Raises
    ------
    ValueError
        If the sample is empty or the level is outside [0, 1].

    Examples
    --------
    >>> order_quantile([3.0, 1.0, 2.0, 4.0], 0.5)
    3.0
    >>> order_quantile([], 0.5)
    Traceback (most recent call last):
        ...
    ValueError: need a nonempty sample and a level in [0, 1], got 0 values and level 0.5
    """
    if not len(values) or not 0 <= level <= 1:
        raise ValueError(
            f"need a nonempty sample and a level in [0, 1], got {len(values)} values and level {level}"
        )
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(level * len(ordered)))]
