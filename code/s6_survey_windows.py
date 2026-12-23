#!/usr/bin/env python3
"""s6_survey_windows.py -- trapping windows of the integer bases 2 to 100.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    the Supplement's survey of integer bases (which integer bases are exceptional) and
    Table S2 [SI:tab:exceptional]: among bases 2-100 only 7 and 49 (and 70, with the digits of 7) have a
    partial quotient a_{k+1} >= 1000 at a denominator q_k <= 10^9.  A partial quotient a_{k+1} traps the
    orbit for q_k <= N <= q_{k+1}/2 (Lemma 2.5 [lem:lattice-lower](a)), so what matters is the pair
    (q_k, a_{k+1}), not the size of a_{k+1} alone.  Criterion (B) is the informal 'trapping base'
    criterion a_k > sqrt(q_k) of Definition S7.1 [SI:def:classification].

Method
    The certified expansions of s6_survey_certified_cf.py.  For each n the script lists
      (A) the pairs with a_{k+1} >= 1000 and q_k <= 10^9 (the window starts below 10^9);
      (B) the pairs with q_k >= 100 and a_{k+1} > sqrt(q_k);
      (C) the pairs with a_{k+1} >= 1000 and q_k > 10^9 (late windows), as they are found.
    Bases n and 10n have the same fractional part of log10, hence the same data.

Usage
    python3 -I s6_survey_windows.py

Output
    The (C) lines, then the lists (A) and (B) as [n: (k, q_k, a_{k+1})].  Saved log:
    s6_survey_windows_output.txt.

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

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.cli import exit_status, parser
from benford_rotations.continued import certified_quotients, convergents, log10_interval

__all__ = ["main", "trapping_indices"]

TERMS = 100
LARGE_QUOTIENT = 1000  # a_{k+1} >= 1000 holds the points near the lattice up to q_{k+1}/2
EARLY = 10**9  # windows that start beyond 10^9 lie outside any practical N
STATED_EARLY_BASES = {7, 49, 70}  # Table S2 [SI:tab:exceptional]


def trapping_indices(n: int, terms: int = TERMS) -> list[tuple[int, int, int]]:
    """Triples (k, q_k, a_{k+1}) of log10 n for 0 <= k < terms.

    The window of index k is [q_k, q_{k+1}/2]: there Lemma 2.5 [lem:lattice-lower](a) keeps the
    discrepancy above 1/(2 q_k).

    Parameters
    ----------
    n : int
        Base with log10 n irrational.
    terms : int, optional
        Number of partial quotients used.

    Returns
    -------
    list of (int, int, int)
        One triple per index.

    Raises
    ------
    ValueError
        If ``terms`` is less than 1.

    Examples
    --------
    >>> max(trapping_indices(7, 10), key=lambda t: t[2])
    (6, 510, 4813)
    >>> trapping_indices(2, 3)
    [(0, 1, 3), (1, 3, 3), (2, 10, 9)]
    """
    if terms < 1:
        raise ValueError(f"terms must be at least 1, got {terms}")
    quotients = certified_quotients(log10_interval(n), terms + 1)[1:]
    # the last convergent has no next quotient, hence strict=False
    return [(k, q, a) for k, ((_, q), a) in enumerate(zip(convergents(quotients), quotients, strict=False))]


def main(argv: list[str] | None = None) -> int:
    """Print the windows under the criteria (A), (B) and (C); exit 1 if (A) is not {7, 49, 70}."""
    parser(__doc__).parse_args(argv)
    early: dict[int, list[tuple[int, int, int]]] = {}
    relative: dict[int, list[tuple[int, int, int]]] = {}
    for n in range(2, 101):
        if n in (10, 100):  # log10 n rational
            continue
        for k, q, a in trapping_indices(n):
            if a >= LARGE_QUOTIENT and q <= EARLY:
                early.setdefault(n, []).append((k, q, a))
            if q >= 100 and a > math.isqrt(q):  # a_{k+1} > sqrt(q_k), Definition S7.1 [SI:def:classification]
                relative.setdefault(n, []).append((k, q, a))
            if a >= LARGE_QUOTIENT and q > EARLY:
                print(f"(C) late window: n = {n}, k = {k}, a_(k+1) = {a}, log10 q_k = {math.log10(q):.1f}")
    print("(A) a_{k+1} >= 1000 with q_k <= 1e9  [n: (k, q_k, a_{k+1})]:")
    for n, windows in early.items():
        print("  ", n, windows)
    print("(B) q_k >= 100 and a_{k+1} > sqrt(q_k):")
    for n, windows in relative.items():
        print("  ", n, windows)
    return exit_status(set(early) == STATED_EARLY_BASES)


if __name__ == "__main__":
    sys.exit(main())
