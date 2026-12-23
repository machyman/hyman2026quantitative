#!/usr/bin/env python3
"""s6_cluster_lemma_check.py -- exact check of the cluster identity, Lemma 2.5 [lem:lattice-lower](c).

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Lemma 2.5 [lem:lattice-lower](c): let p_k/q_k be a convergent of alpha, delta_k = q_k alpha - p_k, 0
    < b < 1, and m >= 1 an integer with m <= ||q_k b|| q_{k+1}/q_k.  Then at N = m q_k
        #{1 <= n <= N : {n alpha} in [0, b)} - N b = m (1 - {q_k b} - 1[delta_k < 0]).
    The count 451 of Remark 3.4 [rem:zero-one-scope] is the number of identities this script checks.

Method
    alpha is a rational number with a long random continued fraction (its convergents of index below
    the length are those of any irrational extending it), and b is a 60-digit rational approximation
    of log10 d, d = 2, 3, 7.  For each case the identity is checked at m = 1, 2, m_max/2 and m_max.
    All counts are exact integer arithmetic, so there is no rounding.

Usage
    python3 -I s6_cluster_lemma_check.py

Output
    'cases (alpha, k, b): 116; identities checked: 451; failures: 0', preceded by one FAIL line per
    failure if any.  Saved log: s6_cluster_lemma_check_output.txt.

Runtime
    About 10 s.

Dependencies
    Python 3.10+, mpmath (only to produce 60 digits of log10 d); the package benford_rotations in code/.

Reproducibility
    Seed fixed: random.seed(20261115) inside main().

References
    Khinchin (1964). Continued Fractions. University of Chicago Press.
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.
"""

from __future__ import annotations

import random
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.cli import exit_status, parser
from benford_rotations.continued import convergents, distance_to_integer, fractional_part, log10_fraction

__all__ = ["cluster_identity", "count_exact", "main"]

SEED = 20261115
TRIALS = 40
DIGITS = (2, 3, 7)
MAX_COUNT = 400_000  # a case needs m_max q_k steps; longer ones are skipped


def count_exact(alpha: Fraction, b: Fraction, n: int) -> int:
    """Number of k <= n with {k alpha} < b, in integer arithmetic.

    Parameters
    ----------
    alpha, b : fractions.Fraction
        Rotation number in (0, 1) and endpoint in [0, 1].
    n : int
        Number of points.

    Returns
    -------
    int
        The count.

    Raises
    ------
    ValueError
        If ``n`` is negative.

    Examples
    --------
    >>> count_exact(Fraction(2, 5), Fraction(1, 2), 5)
    3
    >>> count_exact(Fraction(2, 5), Fraction(1, 2), -1)
    Traceback (most recent call last):
        ...
    ValueError: n must be nonnegative, got -1
    """
    if n < 0:
        raise ValueError(f"n must be nonnegative, got {n}")
    p, q = alpha.numerator, alpha.denominator
    count = r = 0  # {k alpha} = r/q
    for _ in range(n):
        r += p
        if r >= q:
            r -= q
        if r * b.denominator < b.numerator * q:
            count += 1
    return count


def cluster_identity(alpha: Fraction, pk: int, qk: int, b: Fraction, m: int) -> tuple[Fraction, Fraction]:
    """Both sides of Lemma 2.5 [lem:lattice-lower](c): count minus m q_k b, and m (1 - {q_k b} - 1[delta_k < 0]).

    Parameters
    ----------
    alpha : fractions.Fraction
        Rotation number.
    pk, qk : int
        A convergent of alpha.
    b : fractions.Fraction
        Endpoint of the interval [0, b).
    m : int
        Multiple, at most ||q_k b|| q_{k+1}/q_k for the lemma to apply.

    Returns
    -------
    (Fraction, Fraction)
        The two sides, equal when the lemma applies.

    Examples
    --------
    >>> from benford_rotations.continued import convergents
    >>> c = convergents([2, 1, 3, 50, 1, 2])
    >>> left, right = cluster_identity(Fraction(*c[-1]), *c[3], Fraction(3, 10), 5)
    >>> left == right
    True
    >>> left
    Fraction(-3, 2)
    """
    left = count_exact(alpha, b, m * qk) - m * qk * b
    below = qk * alpha - pk < 0  # sign of delta_k = q_k alpha - p_k
    return left, m * (1 - fractional_part(qk * b) - (1 if below else 0))


def main(argv: list[str] | None = None) -> int:
    """Check the identity on random continued fractions; exit 1 on any failure."""
    parser(__doc__).parse_args(argv)
    rng = random.Random(SEED)
    cases = checked = failures = 0
    for _ in range(TRIALS):
        k = rng.choice([3, 4, 5, 6])
        # small head, one large quotient a_{k+1}, random tail, so that q_{k+1}/q_k is large
        head = [rng.choice([1, 1, 2, 3, 5]) for _ in range(k)]
        big = rng.choice([40, 150, 600, 2500])
        tail = [rng.choice([1, 2, 3, 4, 7]) for _ in range(25)]
        chain = convergents([*head, big, *tail])
        alpha = Fraction(*chain[-1])
        (pk, qk), (_, qk1) = chain[k], chain[k + 1]
        for d in DIGITS:
            b = log10_fraction(d)
            # the largest m that Lemma 2.5 [lem:lattice-lower](c) allows
            m_max = int(distance_to_integer(qk * b) * qk1 / qk)
            if m_max < 1 or m_max * qk > MAX_COUNT:
                continue
            cases += 1
            for m in sorted({1, 2, max(1, m_max // 2), m_max}):
                left, right = cluster_identity(alpha, pk, qk, b, m)
                checked += 1
                if left != right:
                    failures += 1
                    print("FAIL", [*head, big], d, m, float(left), float(right))
    print(f"cases (alpha, k, b): {cases}; identities checked: {checked}; failures: {failures}")
    return exit_status(failures == 0)


if __name__ == "__main__":
    sys.exit(main())
