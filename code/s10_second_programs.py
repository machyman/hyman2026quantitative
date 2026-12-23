#!/usr/bin/env python3
"""s10_second_programs.py -- second programs, by different methods, for the central computed claims.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    A. Continued fractions: Supplement Table S2 [SI:tab:exceptional] (maxima of a_1..a_100 for bases 2,
       3, 5, 6, 7, 49, 89, pi, e, phi), the survey of bases 2-100, and
       Corollary S7.14 [SI:cor:fibonacci] (phi: a_36 = 106).
    B. Leading digits and MAD: Proposition S7.6 [SI:thm:powers7] (base 7: MAD(510), the minimum 2.918e-4
       at N = 1487, MAD(q_7)), Proposition S7.5 [SI:thm:powers2] (base 2: 0.31),
       Corollary S7.14 [SI:cor:fibonacci] (Fibonacci: 0.2301 at N = 256) and Supplement
       Table S4 [SI:tab:chi-sq-evidence] (Q_N for 2, phi, e, pi, 7).
    C. E|A_4| and rho_4 (Supplement Section S3.9 [SI:ab-sec:const], Theorem 5.6 [thm:annealed]), with
       the three values of Lemma 5.8 [lem:amplitude] as positive controls.

Method
    Written without reading the first programs.  Each section uses a different library or algorithm
    from the original and compares with the value the manuscript states.
      A. Python's decimal module (correctly rounded log10, exp, sqrt) at 450 digits, an enclosing
         rational interval [x - w, x + w], and Euclid's algorithm on both exact endpoints; only the
         common prefix, minus its last term, is used.  (Original: mpmath interval arithmetic.)
      B. No logarithms.  The significand of r^n (or F_n) is carried as an integer interval [lo, hi] of
         about 45 digits, multiplied exactly and rounded outward; a leading digit is accepted only if
         lo and hi agree.  9 N MAD(N) 10^30 is computed in integers from p_d rounded to 30 digits, so
         the relative error of MAD is below 1e-25.  (Original: logarithms.)
      C. Monte Carlo (seeded) and a 4000 x 4000 midpoint grid.  (Original: one quadrature.)

Usage
    python3 -I s10_second_programs.py           normal run: every comparison must agree
    python3 -I s10_second_programs.py --plant   planted faults: every section must report MISMATCH

Output
    One line per comparison ('agree' or 'MISMATCH', computed and stated values), the number that
    agree and, under --plant, 'planted faults caught by section: ... -> PASS'.  Saved logs:
    s10_second_programs_output.txt and s10_second_programs_planted_output.txt.

Runtime
    About 15 s to 3 minutes, depending on the machine.

Dependencies
    Python 3.10+, NumPy.

Reproducibility
    Seed fixed: numpy default_rng(20261119) in section C; sections A and B are exact.

References
    Khinchin (1964). Continued Fractions. University of Chicago Press.
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.

Notes
    Independent by design: it imports nothing from benford_rotations.  Every stated value is printed in
    the manuscript except a_62 = 1084 of log10 7.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Iterator, Sequence
from decimal import ROUND_FLOOR, Decimal, getcontext
from fractions import Fraction

import numpy as np

__all__ = [
    "Report",
    "certified_prefix",
    "decimal_pi",
    "fibonacci_digits",
    "mad_from_counts",
    "main",
    "power_digits",
    "q_statistic",
]

LOG_DIGITS = 450  # precision of the decimal logarithms
ENCLOSURE = Decimal(10) ** -430  # half-width of each enclosure, far above the rounding error
TERMS = 100
SIGNIFICAND_DIGITS = 45
UNIT = 10**30  # p_d is stored in units of 10^-30
RATE = 10**6  # an integer base r is passed as r RATE/RATE, so that a fault can be planted
Q6, Q7 = 510, 2_455_069
QN_AT = (10**3, 10**4, 10**5, 10**6)
MC_SEED, MC_SAMPLES, MC_SIGMAS = 20261119, 20_000_000, 5
GRID, GRID_BLOCK = 4000, 500
# largest of a_1..a_100 of log10 r and its index: the certified values of the first programs
# (Table S2 [SI:tab:exceptional])
LARGEST = {2: (42, 22), 3: (89, 50), 5: (42, 23), 89: (81, 40), 6: (278, 8), 7: (4813, 7), 49: (9628, 9),
           "pi": (141, 66), "e": (716, 31), "phi": (106, 36)}
# Q_N of Table S4 [SI:tab:chi-sq-evidence] at N = 10^3, ..., 10^6
QN_TABLE = {"2": (0.159, 0.005, 0.002, 0.000), "phi": (0.018, 0.027, 0.001, 0.001),
            "e": (0.061, 0.010, 0.001, 0.000), "pi": (2.901, 0.005, 0.008, 0.007),
            "7": (0.083, 0.438, 4.338, 46.44)}


class Report:
    """Collect comparisons between a value computed here and the value stated elsewhere.

    Examples
    --------
    >>> report = Report()
    >>> report.record("A", "one plus one", 2, 2, True)
    [A] agree    one plus one: computed 2; stated 2
    >>> report.failed("A"), len(report.rows)
    (False, 1)
    """

    def __init__(self) -> None:
        self.rows: list[tuple[str, bool]] = []

    def record(self, section: str, label: str, computed: object, stated: object, agrees: bool) -> None:
        """Print one comparison and store its outcome."""
        self.rows.append((section, bool(agrees)))
        print(f"[{section}] {'agree   ' if agrees else 'MISMATCH'} {label}: computed {computed}; stated {stated}")

    def failed(self, section: str) -> bool:
        """Return True if some comparison of the section disagrees."""
        return any(name == section and not agrees for name, agrees in self.rows)


# ── A. Continued fractions by decimal logarithms and Euclid's algorithm ─────────────────────────


def decimal_pi(precision: int) -> Decimal:
    """Pi by Machin's formula 16 arctan(1/5) - 4 arctan(1/239).

    Parameters
    ----------
    precision : int
        Correct decimals wanted, at least 1.

    Returns
    -------
    decimal.Decimal
        Pi with about 15 guard digits.

    Raises
    ------
    ValueError
        If ``precision`` is less than 1.

    Examples
    --------
    >>> str(decimal_pi(20))[:22]
    '3.14159265358979323846'
    >>> decimal_pi(0)
    Traceback (most recent call last):
        ...
    ValueError: precision must be at least 1, got 0
    """
    if precision < 1:
        raise ValueError(f"precision must be at least 1, got {precision}")
    getcontext().prec = precision + 20

    def arctan_inverse(x: int) -> Decimal:
        term = 1 / Decimal(x)
        total, k = term, 1
        while True:  # alternating series: each term is at most 1/x^2 of the one before
            term /= -(x * x)
            step = term / (2 * k + 1)
            if abs(step) < Decimal(10) ** (-(precision + 15)):
                return total
            total += step
            k += 1

    return 4 * (4 * arctan_inverse(5) - arctan_inverse(239))


def _euclid(f: Fraction, terms: int) -> list[int]:
    out = []
    for _ in range(terms):
        a = f.numerator // f.denominator
        out.append(a)
        f -= a
        if f == 0:
            break
        f = 1 / f
    return out


def certified_prefix(centre: Decimal, half_width: Decimal, terms: int) -> list[int]:
    """Partial quotients common to every point of [centre - half_width, centre + half_width].

    Parameters
    ----------
    centre, half_width : decimal.Decimal
        The enclosure.
    terms : int
        Number of quotients wanted.

    Returns
    -------
    list of int
        [a_0, a_1, ...]; the last common quotient is dropped, since it may sit on a boundary.

    Raises
    ------
    ValueError
        If ``half_width`` is not positive.

    Examples
    --------
    >>> certified_prefix(Decimal("0.4142135623"), Decimal("1e-9"), 6)
    [0, 2, 2, 2, 2, 2]
    >>> certified_prefix(Decimal("0.41"), Decimal(0), 6)
    Traceback (most recent call last):
        ...
    ValueError: half_width must be positive
    """
    if half_width <= 0:
        raise ValueError("half_width must be positive")
    low = _euclid(Fraction(centre - half_width), terms + 3)
    high = _euclid(Fraction(centre + half_width), terms + 3)
    j = 0
    while j < min(len(low), len(high)) and low[j] == high[j]:
        j += 1
    return low[: min(terms, max(0, j - 1))]


def _log10_quotients(value: Decimal | int, shift: Decimal = Decimal(0)) -> list[int]:
    # a_0 = 0, a_1, ..., a_100 of {log10 value}; a shorter certified prefix is an error
    getcontext().prec = LOG_DIGITS
    x = Decimal(value).log10()
    quotients = certified_prefix(x - int(x) + shift, ENCLOSURE, TERMS + 1)
    if len(quotients) < TERMS + 1:
        raise ArithmeticError(f"only {len(quotients)} quotients certified for log10 {value}")
    return quotients


def _section_a(report: Report, plant: bool) -> None:
    getcontext().prec = LOG_DIGITS + 20
    constants = {"phi": (1 + Decimal(5).sqrt()) / 2, "e": Decimal(1).exp(), "pi": decimal_pi(LOG_DIGITS + 20)}
    for key, stated in LARGEST.items():
        fault = Decimal(10) ** -20 if plant and key == 2 else Decimal(0)  # planted: a wrong input
        quotients = _log10_quotients(constants.get(key, key), fault)
        top = max(quotients[1 : TERMS + 1])
        found = (top, quotients.index(top))
        report.record("A", f"log10 {key}: max of a_1..a_100 and its index", found, stated, found == stated)
    a62 = _log10_quotients(7)[62]
    report.record("A", "log10 7: a_62", a62, 1084, a62 == 1084)
    # the survey of n = 2..100: quotients a_{k+1} >= 1000 with q_k below or above 10^9
    early, late = set(), {}
    for n in range(2, 101):
        if n in (10, 100):
            continue
        q0, q1 = 0, 1
        for a in _log10_quotients(n)[1 : TERMS + 1]:
            if a >= 1000 and q1 <= 10**9:
                early.add(n)
            elif a >= 1000:
                late[n] = min(late.get(n, q1), q1)
            q0, q1 = q1, a * q1 + q0
    late = {n: q for n, q in sorted(late.items()) if n not in early}
    report.record("A", "bases with a_{k+1} >= 1000 at q_k <= 1e9", sorted(early), [7, 49, 70], early == {7, 49, 70})
    stated_late = [37, 47, 48, 91, 97]
    report.record("A", "other bases with a_{k+1} >= 1000, all at q_k > 1e11 (smallest such q_k)",
                  {n: f"{q:.2e}" for n, q in late.items()}, stated_late,
                  list(late) == stated_late and all(q > 10**11 for q in late.values()))


# ── B. Leading digits by outward-rounded significands ──────────────────────────────────────────


def _benford_units() -> list[int]:
    getcontext().prec = 60
    return [int((1 + Decimal(1) / d).log10().scaleb(30).to_integral_value(rounding=ROUND_FLOOR))
            for d in range(1, 10)]


BENFORD_UNITS = _benford_units()  # floor(10^30 log10(1 + 1/d))


def mad_from_counts(counts: Sequence[int], n: int) -> float:
    """MAD(n) from digit counts, summed in integers before one division.

    Parameters
    ----------
    counts : sequence of int
        Counts of the digits 1..9.
    n : int
        Number of terms, at least 1.

    Returns
    -------
    float
        The mean absolute deviation from Benford's law.

    Raises
    ------
    ValueError
        If ``n`` is less than 1.

    Examples
    --------
    >>> round(mad_from_counts([301, 176, 125, 97, 79, 67, 58, 51, 46], 1000), 6)
    0.000101
    >>> mad_from_counts([0] * 9, 0)
    Traceback (most recent call last):
        ...
    ValueError: n must be at least 1, got 0
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    return sum(abs(c * UNIT - n * p) for c, p in zip(counts, BENFORD_UNITS, strict=True)) / (9 * n * UNIT)


def q_statistic(counts: Sequence[int], n: int) -> float:
    """Q_n = n sum_d (counts_d/n - p_d)^2/p_d in 40-digit decimal arithmetic.

    Parameters
    ----------
    counts : sequence of int
        Counts of the digits 1..9.
    n : int
        Number of terms, at least 1.

    Returns
    -------
    float
        The statistic of Table S4 [SI:tab:chi-sq-evidence].

    Raises
    ------
    ValueError
        If ``n`` is less than 1.

    Examples
    --------
    >>> round(q_statistic([301, 176, 125, 97, 79, 67, 58, 51, 46], 1000), 4)
    0.0024
    >>> q_statistic([0] * 9, 0)
    Traceback (most recent call last):
        ...
    ValueError: n must be at least 1, got 0
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    getcontext().prec = 40
    total = Decimal(0)
    for d, count in enumerate(counts, start=1):
        p = (1 + Decimal(1) / d).log10()
        total += (Decimal(count) / n - p) ** 2 / p
    return float(n * total)


def _leading_digit(low: int, high: int, n: int) -> int:
    # the digit is accepted only if both ends of the interval show it
    a, b = str(low), str(high)
    if len(a) != len(b) or a[0] != b[0]:
        raise ArithmeticError(f"leading digit not certified at n = {n}")
    return int(a[0])


def power_digits(low_rate: int, high_rate: int, denominator: int, nmax: int) -> Iterator[tuple[int, int]]:
    """Leading digits of r^n for every r in [low_rate, high_rate]/denominator.

    Parameters
    ----------
    low_rate, high_rate, denominator : int
        Rational enclosure of the base r > 1.
    nmax : int
        Last exponent.

    Yields
    ------
    (int, int)
        The exponent and the certified leading digit.

    Raises
    ------
    ValueError
        If the enclosure is not above 1.
    ArithmeticError
        If the enclosure cannot decide a digit.

    Examples
    --------
    >>> [d for _, d in power_digits(7, 7, 1, 6)]
    [7, 4, 3, 2, 1, 1]
    >>> list(power_digits(1, 1, 1, 3))
    Traceback (most recent call last):
        ...
    ValueError: need denominator < low_rate <= high_rate
    """
    if not 0 < denominator < low_rate <= high_rate:
        raise ValueError("need denominator < low_rate <= high_rate")
    low = high = 10 ** (SIGNIFICAND_DIGITS - 1)
    limit = 10 ** (SIGNIFICAND_DIGITS + 1)
    for n in range(1, nmax + 1):
        low = low * low_rate // denominator  # rounded down
        high = -(-high * high_rate // denominator)  # rounded up
        while low >= limit:
            low //= 10
            high = -(-high // 10)
        yield n, _leading_digit(low, high, n)


def fibonacci_digits(nmax: int, seed: tuple[int, int] = (1, 1)) -> Iterator[tuple[int, int]]:
    """Leading digits of a sequence x_n = x_{n-1} + x_{n-2}.

    Parameters
    ----------
    nmax : int
        Last index, at least 2.
    seed : (int, int), optional
        x_1 and x_2.

    Yields
    ------
    (int, int)
        The index and the certified leading digit.

    Raises
    ------
    ValueError
        If ``nmax`` is less than 2.

    Examples
    --------
    >>> [d for _, d in fibonacci_digits(12)]
    [1, 1, 2, 3, 5, 8, 1, 2, 3, 5, 8, 1]
    >>> list(fibonacci_digits(1))
    Traceback (most recent call last):
        ...
    ValueError: nmax must be at least 2, got 1
    """
    if nmax < 2:
        raise ValueError(f"nmax must be at least 2, got {nmax}")
    a_low = a_high = seed[0]
    b_low = b_high = seed[1]
    yield 1, int(str(a_low)[0])
    yield 2, int(str(b_low)[0])
    limit = 10 ** (SIGNIFICAND_DIGITS + 1)
    for n in range(3, nmax + 1):
        a_low, a_high, b_low, b_high = b_low, b_high, a_low + b_low, a_high + b_high
        if b_low >= limit:
            a_low, b_low = a_low // 10, b_low // 10
            a_high, b_high = -(-a_high // 10), -(-b_high // 10)
        yield n, _leading_digit(b_low, b_high, n)


def _supremum(digits: Iterator[tuple[int, int]], log_power, qn_at: Sequence[int] = ()):
    # largest n MAD(n)/log_power(n) over n >= 100, its argument, and Q_n at the chosen n
    counts, best, qn = [0] * 9, (0.0, 0), {}
    for n, d in digits:
        counts[d - 1] += 1
        if n >= 100:
            value = mad_from_counts(counts, n) * n / log_power(n)
            if value > best[0]:
                best = (value, n)
        if n in qn_at:
            qn[n] = q_statistic(counts, n)
    return best, qn


def _base_seven(report: Report, plant: bool) -> dict[int, float]:
    # Proposition S7.6 [SI:thm:powers7]; the planted base is 7.000001
    rate = 7 * RATE + (1 if plant else 0)
    counts, least, at_q6, qn = [0] * 9, (1.0, 0), 0.0, {}
    for n, d in power_digits(rate, rate, RATE, Q7):
        counts[d - 1] += 1
        if 100 <= n <= Q7 // 2:
            value = mad_from_counts(counts, n)
            if value < least[0]:
                least = (value, n)
            if n == Q6:
                at_q6 = value
        if n in QN_AT:
            qn[n] = q_statistic(counts, n)
    at_q7 = mad_from_counts(counts, Q7)
    report.record("B", "base 7: MAD(510)", f"{at_q6:.4e}", "5.985e-4", abs(at_q6 - 5.985e-4) < 5e-8)
    report.record("B", "base 7: min MAD on [100, 1227534] and argmin", (f"{least[0]:.4e}", least[1]),
                  ("2.918e-4", 1487), abs(least[0] - 2.918e-4) < 5e-8 and least[1] == 1487)
    report.record("B", "base 7: MAD(q_7)", f"{at_q7:.2e}", "1.6e-7", abs(at_q7 - 1.6e-7) < 5e-9)
    return qn


def _section_b(report: Report, plant: bool) -> None:
    qn = {"7": _base_seven(report, plant)}
    rate = 2 * RATE + (3 if plant else 0)
    top, qn["2"] = _supremum(power_digits(rate, rate, RATE, 10**6), lambda n: math.log10(n) ** 2, QN_AT)
    report.record("B", "base 2: sup N MAD/(log10 N)^2 on [100, 1e6] (argmax)", (round(top[0], 4), top[1]),
                  "<= 0.31", top[0] <= 0.31)  # Proposition S7.5 [SI:thm:powers2]
    top, _ = _supremum(fibonacci_digits(10**6, (1, 2) if plant else (1, 1)), math.log)
    report.record("B", "Fibonacci: sup N MAD/ln N on [100, 1e6] (argmax)", (round(top[0], 4), top[1]),
                  # Corollary S7.14 [SI:cor:fibonacci]
                  (0.2301, 256), abs(top[0] - 0.2301) < 5e-5 and top[1] == 256)
    getcontext().prec = 80
    constants = {"phi": (1 + Decimal(5).sqrt()) / 2, "e": Decimal(1).exp(), "pi": decimal_pi(70)}
    scale = 10**60
    for name, value in constants.items():
        rate = int((value * scale).to_integral_value(rounding=ROUND_FLOOR))
        counts, qn[name] = [0] * 9, {}
        for n, d in power_digits(rate, rate + 2, scale, 10**6):
            counts[d - 1] += 1
            if n in QN_AT:
                qn[name][n] = q_statistic(counts, n)
    for name, stated in QN_TABLE.items():
        found = tuple(qn[name][n] for n in QN_AT)
        # half a unit in the last printed digit
        agrees = all(abs(f - s) <= (0.0051 if s >= 10 else 0.00051) for f, s in zip(found, stated, strict=True))
        report.record("B", f"Q_N for base {name} at N = 1e3..1e6", tuple(round(f, 3) for f in found), stated, agrees)


# ── C. The amplitude constants by Monte Carlo and by a grid ─────────────────────────────────────


def _g(th: np.ndarray, v: np.ndarray | float) -> np.ndarray:
    # G_theta(v) = Theta(theta + v) - Theta(v), Theta(y) = ({y}^2 - {y})/2 + 1/12 (Lemma 5.8 [lem:amplitude])
    def big_theta(y):
        f = y - np.floor(y)
        return (f * f - f) / 2 + 1 / 12

    return big_theta(th + v) - big_theta(v)


def _section_c(report: Report, plant: bool) -> None:
    rng = np.random.default_rng(MC_SEED)
    th, s, u, u2 = (rng.random(MC_SAMPLES) for _ in range(4))

    def monte_carlo(values: np.ndarray) -> tuple[float, float]:
        return values.mean(), values.std() / math.sqrt(MC_SAMPLES)

    for label, values, exact in (("E|G(v)|", np.abs(_g(th, u)), 1 / 24),
                                 ("E|G(v)-G(v')|", np.abs(_g(th, u) - _g(th, u2)), 1 / 18),
                                 ("E|G(v)-G(0)|", np.abs(_g(th, u) - _g(th, 0.0)), 1 / 12)):
        mean, error = monte_carlo(values)
        report.record("C", f"control {label} (Monte Carlo, n = 2e7)", f"{mean:.6f} +/- {error:.6f}", f"{exact:.6f}",
                      abs(mean - exact) < MC_SIGMAS * error)
    sign = 1.0 if plant else -1.0  # planted: the wrong sign between the two endpoint terms

    def amplitude4(th: np.ndarray, s: np.ndarray) -> np.ndarray:
        # digit 4 has the endpoint phases s and -2s (Supplement Section S3.9 [SI:ab-sec:const])
        return np.abs(_g(th, s) + sign * _g(th, np.mod(-2 * s, 1.0)))

    stated = 0.0513442356  # 2 ln 2/27, also from the quadrature of s4_e1_benford_stable_law.py
    mean, error = monte_carlo(amplitude4(th, s))
    report.record("C", "E|A_4| (Monte Carlo)", f"{mean:.6f} +/- {error:.6f}", stated,
                  abs(mean - stated) < MC_SIGMAS * error)
    midpoints = (np.arange(GRID) + 0.5) / GRID
    total = 0.0
    for start in range(0, GRID, GRID_BLOCK):  # in blocks, to limit memory
        total += amplitude4(midpoints[start : start + GRID_BLOCK, None], midpoints[None, :]).sum()
    grid = total / GRID**2
    report.record("C", f"E|A_4| (midpoint grid {GRID}^2)", f"{grid:.7f}", stated, abs(grid - stated) < 2e-6)
    rho4 = 6 / math.pi * grid
    report.record("C", "rho_4 = (6/pi) E|A_4|", f"{rho4:.7f}", 0.0980600, abs(rho4 - 0.0980600) < 5e-6)


def main(argv: list[str] | None = None) -> int:
    """Run the three sections; exit 1 on a mismatch (with --plant: unless every section has one)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plant", action="store_true", help="plant one fault per section, which must be caught")
    plant = p.parse_args(argv).plant
    report = Report()
    print("PLANTED-FAULT RUN" if plant else "NORMAL RUN")
    for section in (_section_a, _section_b, _section_c):
        section(report, plant)
    agree = sum(agrees for _, agrees in report.rows)
    print(f"\n{agree} of {len(report.rows)} comparisons agree")
    if not plant:
        return 0 if agree == len(report.rows) else 1
    caught = {name: report.failed(name) for name in "ABC"}
    print("planted faults caught by section:", caught, "->", "PASS" if all(caught.values()) else "FAIL")
    return 0 if all(caught.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
