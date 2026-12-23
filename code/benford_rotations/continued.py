"""Continued fractions: certified quotients, convergents and random quotients.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v1_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7

Notation of the paper: alpha = [0; a_1, a_2, ...] with convergents p_k/q_k and
||x|| the distance from x to the nearest integer.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from fractions import Fraction
from typing import TypeVar

from mpmath import floor, iv, log10, mp, mpf, workdps
from mpmath.ctx_iv import ivmpf

__all__ = [
    "certified_quotients",
    "convergents",
    "distance_to_integer",
    "fractional_part",
    "gauss_quotients",
    "log10_fraction",
    "log10_interval",
    "log10_scaled",
    "sample_quotient",
]

Real = TypeVar("Real", Fraction, float)

INTERVAL_DIGITS = 400  # certifies 100 quotients of log10 n: each costs about 1.03 digits on average


def certified_quotients(x: ivmpf, terms: int) -> list[int]:
    """Partial quotients shared by every point of an interval.

    Parameters
    ----------
    x : mpmath.iv.mpf
        Interval that encloses a positive real number.
    terms : int
        Largest number of quotients wanted, a_0 included.

    Returns
    -------
    list of int
        [a_0, a_1, ...].  The list stops at the first quotient the interval cannot decide.

    Raises
    ------
    ValueError
        If ``terms`` is less than 1.

    Examples
    --------
    >>> certified_quotients(log10_interval(2), 8)
    [0, 3, 3, 9, 2, 2, 4, 6]
    >>> certified_quotients(log10_interval(7), 8)[7]
    4813
    """
    if terms < 1:
        raise ValueError(f"terms must be at least 1, got {terms}")
    out = []
    for _ in range(terms):
        # certificate: both ends of the interval have the same integer part
        low, high = int(mp.floor(x.a)), int(mp.floor(x.b))
        if low != high:
            break
        out.append(low)
        x = x - low
        if x.a <= 0:
            break
        x = 1 / x  # Gauss map x -> 1/{x}, applied to the whole interval
    return out


def log10_interval(n: int, digits: int = INTERVAL_DIGITS) -> ivmpf:
    """Interval that encloses log10 n.

    Parameters
    ----------
    n : int
        Integer n >= 2.
    digits : int, optional
        Working precision of the interval arithmetic.

    Returns
    -------
    mpmath.iv.mpf
        An enclosure of log10 n.

    Raises
    ------
    ValueError
        If ``n`` is less than 2.

    Examples
    --------
    >>> x = log10_interval(2)
    >>> bool(x.a < 0.30103 < x.b + 1e-5)
    True
    >>> log10_interval(1)
    Traceback (most recent call last):
        ...
    ValueError: n must be at least 2, got 1
    """
    if n < 2:
        raise ValueError(f"n must be at least 2, got {n}")
    iv.dps = digits
    return iv.log(n) / iv.log(10)


def gauss_quotients(x: mpf, terms: int = 40) -> list[int]:
    """Partial quotients of a high-precision number by the Gauss map (not certified).

    Parameters
    ----------
    x : mpmath.mpf
        Positive number, known to the working precision.
    terms : int, optional
        Number of quotients wanted.

    Returns
    -------
    list of int
        [a_0, a_1, ...]; shorter if x is rational at the working precision.

    Examples
    --------
    >>> from mpmath import mpf, pi, workdps
    >>> with workdps(50):
    ...     gauss_quotients(+pi, 5)
    [3, 7, 15, 1, 292]
    >>> gauss_quotients(mpf("0.25"), 5)
    [0, 4]
    """
    out = []
    for _ in range(terms):
        a = int(floor(x))
        out.append(a)
        x = x - a
        if x == 0:
            break
        x = 1 / x
    return out


def convergents(quotients: Sequence[int], a0: int = 0) -> list[tuple[int, int]]:
    """Convergents of [a0; a_1, a_2, ...].

    Parameters
    ----------
    quotients : sequence of int
        The partial quotients a_1, a_2, ... (a_0 is given separately).
    a0 : int, optional
        The integer part.

    Returns
    -------
    list of (int, int)
        Entry k is (p_k, q_k), starting with (a0, 1).

    Raises
    ------
    ValueError
        If a quotient is less than 1.

    Examples
    --------
    >>> convergents([1, 5, 2, 5, 6, 1])[-1]
    (431, 510)
    >>> [q for _, q in convergents([1, 1, 1, 1, 1])]
    [1, 1, 2, 3, 5, 8]
    """
    p0, q0, p1, q1 = 1, 0, a0, 1  # (p_{-1}, q_{-1}) and (p_0, q_0)
    out = [(p1, q1)]
    for a in quotients:
        if a < 1:
            raise ValueError(f"partial quotients must be at least 1, got {a}")
        # p_k = a_k p_{k-1} + p_{k-2}, and the same for q_k
        p0, q0, p1, q1 = p1, q1, a * p1 + p0, a * q1 + q0
        out.append((p1, q1))
    return out


def fractional_part(x: Real) -> Real:
    """Fractional part {x} = x - floor(x) of a Fraction or a float.

    Parameters
    ----------
    x : fractions.Fraction or float
        Real number.

    Returns
    -------
    same type as x
        {x} in [0, 1).

    Examples
    --------
    >>> fractional_part(Fraction(-1, 4))
    Fraction(3, 4)
    >>> fractional_part(2.5)
    0.5
    """
    return x - x.__floor__()


def distance_to_integer(x: Real) -> Real:
    """Distance ||x|| to the nearest integer, exact for a Fraction.

    Parameters
    ----------
    x : fractions.Fraction or float
        Real number.

    Returns
    -------
    same type as x
        min({x}, 1 - {x}).

    Examples
    --------
    >>> distance_to_integer(Fraction(7, 10))
    Fraction(3, 10)
    >>> distance_to_integer(2.25)
    0.25
    """
    f = fractional_part(x)
    return min(f, 1 - f)


def log10_scaled(x: int | mpf, scale: int) -> int:
    """floor(scale log10 x): a digit boundary in units of 1/scale.

    Parameters
    ----------
    x : int or mpmath.mpf
        Number whose logarithm is wanted, x >= 1.
    scale : int
        Number of units per interval of length 1, such as 10**60 or 2**160.

    Returns
    -------
    int
        The largest integer m with m/scale <= log10 x.

    Raises
    ------
    ValueError
        If ``x`` is less than 1 or ``scale`` is not positive.

    Examples
    --------
    >>> log10_scaled(2, 10**10)
    3010299956
    >>> log10_scaled(10, 1 << 160) == 1 << 160
    True
    """
    if x < 1 or scale < 1:
        raise ValueError(f"need x >= 1 and scale >= 1, got x = {x}, scale = {scale}")
    guard = 20  # decimal digits beyond those of scale
    with workdps(max(mp.dps, len(str(scale)) + guard)):
        return int(floor(log10(x) * scale))


def log10_fraction(d: int, digits: int = 60) -> Fraction:
    """log10 d rounded down to a given number of decimals, as an exact Fraction.

    Parameters
    ----------
    d : int
        Integer d >= 1.
    digits : int, optional
        Number of decimals kept.

    Returns
    -------
    fractions.Fraction
        floor(10**digits log10 d) / 10**digits.

    Examples
    --------
    >>> log10_fraction(2, 5)
    Fraction(15051, 50000)
    >>> log10_fraction(10)
    Fraction(1, 1)
    """
    return Fraction(log10_scaled(d, 10**digits), 10**digits)


def sample_quotient(s: float, rng: random.Random) -> int:
    """Draw the next partial quotient under Lebesgue measure on a cylinder.

    On the cylinder with q_{k-1}/q_k = s the next quotient has the law
    P(a_{k+1} >= m) = (1 + s)/(m + s); the draw inverts this tail.

    Parameters
    ----------
    s : float
        Ratio q_{k-1}/q_k, 0 <= s <= 1.
    rng : random.Random
        Seeded generator.

    Returns
    -------
    int
        A partial quotient, at least 1.

    Raises
    ------
    ValueError
        If ``s`` is outside [0, 1].

    Examples
    --------
    >>> rng = random.Random(1)
    >>> [sample_quotient(0.0, rng) for _ in range(5)]
    [7, 1, 1, 3, 2]
    >>> sample_quotient(2.0, rng)
    Traceback (most recent call last):
        ...
    ValueError: s must lie in [0, 1], got 2.0
    """
    if not 0 <= s <= 1:
        raise ValueError(f"s must lie in [0, 1], got {s}")
    u = rng.random() or 1e-300  # random() can return 0, where the tail has no inverse
    return max(1, int((1 + s) / u - s))
