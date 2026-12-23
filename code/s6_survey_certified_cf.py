#!/usr/bin/env python3
"""s6_survey_certified_cf.py -- certified continued fractions of log10 n for n = 2, ..., 100.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Supplement Table S2 [SI:tab:exceptional] (exceptional bases) and the survey of bases 2-100 in the
    Supplement's survey of integer bases: the maximum of a_1..a_100 and its position for every n with
    log10 n irrational.

Method
    Interval arithmetic (mpmath.iv) at 400 decimal digits: log10 r is enclosed in an interval
    [lo, hi]; the Gauss map is applied to the interval, and a partial quotient is accepted only when
    floor(lo) = floor(hi).  The expansion stops at the first ambiguous step, so every quotient used is
    certified.
    The same routine as s4_e4_certified_cf.py.

Usage
    python3 -I s6_survey_certified_cf.py

Output
    The number of bases surveyed and those with fewer than 100 certified quotients (none), the bases
    with maximum >= 1000 and with 100 <= maximum < 1000, and the rows for n = 2, 3, 5, 6, 7, 49, 89.
    Saved log: s6_survey_certified_cf_output.txt.

Runtime
    Under 1 s.

Dependencies
    Python 3.10+, mpmath; the package benford_rotations in code/.

Reproducibility
    Deterministic: no random input.  Exact integer or interval arithmetic throughout.

References
    Khinchin (1964). Continued Fractions. University of Chicago Press.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.cli import exit_status, parser
from benford_rotations.continued import certified_quotients, log10_interval

__all__ = ["largest_quotient", "main", "survey_bases"]

TERMS = 100
LAST_BASE = 100


def survey_bases(last: int = LAST_BASE) -> list[int]:
    """Bases 2, ..., last with log10 n irrational: the powers of ten are left out.

    Parameters
    ----------
    last : int, optional
        Largest base, at least 2.

    Returns
    -------
    list of int
        The bases.

    Raises
    ------
    ValueError
        If ``last`` is less than 2.

    Examples
    --------
    >>> survey_bases(12)
    [2, 3, 4, 5, 6, 7, 8, 9, 11, 12]
    >>> len(survey_bases())
    97
    """
    if last < 2:
        raise ValueError(f"last must be at least 2, got {last}")
    # log10 n is rational only for a power of ten: 10^(a/b) = n forces n = 10^c
    return [n for n in range(2, last + 1) if n != 10 ** (len(str(n)) - 1)]


def largest_quotient(n: int, terms: int = TERMS) -> tuple[int, int, int]:
    """Largest of a_1..a_terms of log10 n, certified by interval arithmetic.

    Parameters
    ----------
    n : int
        Base with log10 n irrational.
    terms : int, optional
        Number of quotients.

    Returns
    -------
    (int, int, int)
        The maximum, its first index k, and the number of certified quotients: the columns of
        Table S2 [SI:tab:exceptional].

    Examples
    --------
    >>> largest_quotient(7)
    (4813, 7, 100)
    >>> largest_quotient(2)
    (42, 22, 100)
    """
    quotients = certified_quotients(log10_interval(n), terms + 1)[1:]
    top = max(quotients)
    return top, quotients.index(top) + 1, len(quotients)


def main(argv: list[str] | None = None) -> int:
    """Print the survey; exit 1 if an expansion was not certified to 100 terms."""
    parser(__doc__).parse_args(argv)
    rows = {n: largest_quotient(n) for n in survey_bases()}
    short = [(n, row[2]) for n, row in rows.items() if row[2] < TERMS]
    print("bases surveyed:", len(rows), "| with fewer than 100 certified quotients:", short)
    print("max >= 1000:", [(n, r[0], r[1]) for n, r in rows.items() if r[0] >= 1000])
    print("100 <= max < 1000:", [(n, r[0], r[1]) for n, r in rows.items() if 100 <= r[0] < 1000])
    # the rows quoted in the Supplement and in Table S2 [SI:tab:exceptional]
    for n in (2, 3, 5, 6, 7, 49, 89):
        print(f"n = {n}: max {rows[n][0]} at k = {rows[n][1]}")
    return exit_status(not short)


if __name__ == "__main__":
    sys.exit(main())
