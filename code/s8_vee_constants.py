#!/usr/bin/env python3
"""s8_vee_constants.py -- verification of the numerical constants in the proofs of Sections 3 [sec:zero-one] and 4.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Proof of Lemma 3.2 [lem:mismatch]: sum_a 2/(a sqrt(a+1)) < 4.5 and 4.5/2^(5/2) < 0.8 (eq.
    (denominator-tail)), n 0.8^n <= 2 and the count 120 c (Step 3), the step from E[G] >= W/2 to P(G >=
    W/4) >= 1/3 (Step 4), 1/3 - e^-3 > 1/4 and (1 - pi) e^pi <= 1 (Step 5).  Proof of
    Theorem 3.1 [thm:zero-one]: q_{k+1} < 2^(5(k+1)) gives log q_{k+1} <= 5k for k >= 3, and floor(x) >=
    x/2 for x >= 1. Corollary 4.2 [cor:spectrum]: 2/(1 + 1/kappa) = 2 kappa/(1 + kappa).

Method
    Each inequality is evaluated in mpmath at 30 digits (nsum by Euler-Maclaurin summation for the
    infinite sum, whose terms decay like a^(-3/2)).

Usage
    python3 -I s8_vee_constants.py

Output
    One line per check: PASS or FAIL, the quantity, its value and the inequality needed; then
    'n of n checks pass'.  Saved log: s8_vee_constants_output.txt.

Runtime
    Under 1 s.

Dependencies
    Python 3.10+, mpmath; the package benford_rotations in code/.

Reproducibility
    Deterministic: no random input.

References
    Khinchin (1964). Continued Fractions. University of Chicago Press.

Notes
    The check '120 c <= 0.24' is slightly stronger than Step 3 needs, which is n/4 (eq. (bad-count)).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import NamedTuple

from mpmath import exp, inf, log, mp, mpf, nsum, sqrt

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.cli import exit_status, parser

__all__ = ["Check", "constant_checks", "half_moment_sum", "main"]

DIGITS = 30
IDENTITY_TOLERANCE = mpf(10) ** -25  # five digits above the working precision


class Check(NamedTuple):
    """One inequality or identity used in a proof."""

    name: str
    value: str
    passed: bool
    needs: str


def half_moment_sum() -> mpf:
    """The sum over a >= 1 of 2/(a sqrt(a+1)), the constant of eq. (denominator-tail).

    Returns
    -------
    mpf
        4.36802 to five decimals; the proof bounds it by 4.42 < 4.5.

    Notes
    -----
    The terms decay like a^(-3/2).  The default extrapolation of ``nsum`` assumes integer powers and
    returned 4.3416 in earlier versions of this program; the Euler-Maclaurin method is accurate here.

    Examples
    --------
    >>> mp.nstr(half_moment_sum(), 6)
    '4.36802'
    >>> half_moment_sum() < 4.5
    True
    """
    return nsum(lambda a: 2 / (a * sqrt(a + 1)), [1, inf], method="euler-maclaurin")


def constant_checks() -> list[Check]:
    """Evaluate every numerical inequality in the proofs of Lemma 3.2 [lem:mismatch] and Theorem 3.1 [thm:zero-one].

    Returns
    -------
    list of Check
        Thirteen checks, in the order of the proofs.

    Examples
    --------
    >>> checks = constant_checks()
    >>> len(checks), all(c.passed for c in checks)
    (13, True)
    >>> checks[5].needs
    '<= 0.24'
    """
    c = mpf(1) / 500
    total = half_moment_sum()
    head = sum(1 / (mpf(a) * sqrt(a + 1)) for a in range(1, 11))
    tail = 2 / sqrt(mpf(10))  # integral of x^(-3/2) over [10, inf)
    ratio = mpf("4.5") / mpf(2) ** mpf("2.5")
    peak = max(n * mpf("0.8") ** n for n in range(1, 200))
    third = mpf(1) / 3
    margin = third - exp(-3)
    top = max((1 - mpf(t) / 1000) * exp(mpf(t) / 1000) for t in range(1001))
    growth = all(5 * (k + 1) * log(2) <= 5 * k for k in range(3, 1000))
    floors = all(int(mpf(x) / 100) >= mpf(x) / 200 for x in range(100, 100000))
    kappas = [mpf(k) / 10 for k in range(1, 11)]
    dimension = all(abs(2 / (1 + 1 / t) - 2 * t / (1 + t)) < IDENTITY_TOLERANCE for t in kappas)
    return [
        # eq. (denominator-tail): E_C[Q_n^(1/2)] is at most the n-th power of this sum
        Check("sum_a 2/(a sqrt(a+1))", mp.nstr(total, 8), total < 4.5, "< 4.5"),
        # the bound by hand: 2 (1.577 + 0.633) = 4.42
        Check("sum_{a<=10} 1/(a sqrt(a+1))", mp.nstr(head, 8), head < mpf("1.577"), "< 1.577"),
        Check("int_10^inf x^(-3/2) dx", mp.nstr(tail, 8), tail < mpf("0.633"), "< 0.633"),
        # Markov's inequality: P(Q_n >= 2^(5n)) <= (4.5/2^(5/2))^n
        Check("4.5 / 2^(5/2)", mp.nstr(ratio, 8), ratio < mpf("0.8"), "< 0.8"),
        # Step 3 of the proof of Lemma 3.2 [lem:mismatch]
        Check("max_n n (0.8)^n", mp.nstr(peak, 8), peak <= 2, "<= 2"),
        Check("120 c", mp.nstr(120 * c, 6), 120 * c <= mpf("0.24"), "<= 0.24"),
        # Step 3, dyadic sum: (4/R^2) R 3c 2R = 24 c per block, over 5n blocks
        Check("24 c * 5", mp.nstr(24 * 5 * c, 6), 24 * 5 * c == 120 * c, "= 120 c"),
        # Step 4: E[G] >= W/2 and 0 <= G <= W give P(G >= W/4) >= 1/3
        Check("W p + (W/4)(1-p) at p = 1/3 (W = 1)", mp.nstr(third + (1 - third) / 4, 6),
              third + (1 - third) / 4 >= mpf(1) / 2, ">= 1/2"),
        # Step 5
        Check("1/3 - e^-3", mp.nstr(margin, 8), margin > mpf(1) / 4, "> 1/4"),
        Check("max_{0<=pi<=1} (1-pi) e^pi", mp.nstr(top, 8), top <= 1, "<= 1"),
        # proof of Theorem 3.1 [thm:zero-one]: denominators below 2^(5(k+1)) give log q_{k+1} <= 5k
        Check("5(k+1) log 2 <= 5k for 3 <= k < 1000", str(growth), growth, "true"),
        Check("floor(x) >= x/2 on [1, 1000)", str(floors), floors, "true"),
        # Corollary 4.2 [cor:spectrum]: 2/tau with tau = 1 + 1/kappa equals 2 kappa/(1 + kappa)
        Check("2/(1+1/kappa) = 2 kappa/(1+kappa), kappa = 0.1..1", str(dimension), dimension, "identity"),
    ]


def main(argv: list[str] | None = None) -> int:
    """Print one line per check; exit 1 if any fails."""
    parser(__doc__).parse_args(argv)
    mp.dps = DIGITS
    checks = constant_checks()
    for check in checks:
        print(f"{'PASS' if check.passed else 'FAIL'}  {check.name} = {check.value}   (needs {check.needs})")
    passed = sum(check.passed for check in checks)
    print(f"{passed} of {len(checks)} checks pass")
    return exit_status(passed == len(checks))


if __name__ == "__main__":
    sys.exit(main())
