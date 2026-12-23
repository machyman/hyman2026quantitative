#!/usr/bin/env python3
"""check_cg.py -- exact checks of three findings from an independent review round (CG-4, CG-19, CG-12).

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    CG-4: the block identity Delta_{m q_k + r} = m Delta_{q_k} + Delta_r on N <= X = m0 q_k, with
          |Delta_{q_k}| >= ||q_k (b - a)||, used in the proof of Theorem 3.1 [thm:zero-one](ii) (the
          numbers m B + Delta_r form an arithmetic progression with step at least c) and
          Lemma 2.5 [lem:lattice-lower].
    CG-19: S_N = sum_{n <= N} 1/(n ||n alpha||) against (ln N)^2 for alpha = log10 2, the sum bounded
          in Lemma S8.4 [SI:lem:dioph] (Supplement Section S8.2 [SI:sec:diophantine]).
    CG-12: the star discrepancy D*_N at N = 31622 for alpha = phi, sqrt 2, sqrt 3: values of
          Supplement Figure S1 [SI:fig:S-quadratic-discrepancy]
          (Proposition S4.1 [SI:prop:S-quadratic]).

Method
    CG-4: 120 random continued fractions with k = 2..5 small quotients, one quotient in [300, 1500]
          and a small tail; alpha is evaluated at 50 digits.  For a random interval [0, b) or
          [log10 d, log10(d+1)), every N = m q_k + r <= m0 q_k is checked against the identity, and
          Delta_{q_k} against its lower bound.
    CG-19: float64 running sum for n <= 10^6; reports the last N with S_N/(ln N)^2 > 1.5.
    CG-12: D*_N of the sorted fractional parts, with {n alpha} in 50-digit arithmetic.

Usage
    python3 -I check_cg.py

Output
    Three blocks: 'CG-4 identity: N checked ..., failures 0'; the CG-19 ratio at N = 2 and the last
    N with ratio > 1.5; log10 D*_N for the three quadratic irrationals.  Saved log: check_cg_output.txt.

Runtime
    About 20 s to 1 minute (CG-4 dominates).

Dependencies
    Python 3.10+, mpmath; the package benford_rotations in code/.

Reproducibility
    Seed fixed: random.Random(7) in main.  The CG-4 cases depend only on this seed.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.
    Khinchin (1964). Continued Fractions. University of Chicago Press.

Notes
    The CG-n labels name the review findings that the checks answered.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

from mpmath import floor, log10, mp, mpf, sqrt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the folder that holds benford_rotations

from benford_rotations.cli import exit_status, parser
from benford_rotations.continued import convergents
from benford_rotations.discrepancy import star_discrepancy

__all__ = ["block_failures", "last_large_ratio", "main"]

SEED = 7
TRIALS = 120
TOLERANCE = mpf(10) ** -25  # the deviations carry 50 digits; the identity is exact
SUM_LIMIT = 10**6
RATIO = 1.5
POINTS = 31622  # 10^4.5, the abscissa 4.50 of Supplement Figure S1 [SI:fig:S-quadratic-discrepancy]


def _norm(x: mpf) -> mpf:
    f = x - floor(x)
    return min(f, 1 - f)


def block_failures(quotients: list[int], k: int, a: mpf, b: mpf) -> tuple[int, int]:
    """Check Delta_{m q + r} = m Delta_q + Delta_r on the no-crossing range of [a, b).

    Parameters
    ----------
    quotients : list of int
        a_1, a_2, ... of alpha.
    k : int
        Index with q = q_k; the identity needs a large a_{k+1}.
    a, b : mpf
        Endpoints, 0 <= a < b <= 1; the clearance is taken from a unless a = 0.

    Returns
    -------
    (int, int)
        Number of N checked and number of failures, the test |Delta_q| >= ||q (b - a)|| included.

    Raises
    ------
    ValueError
        If the endpoints are out of order.

    Examples
    --------
    >>> with mp.workdps(50):
    ...     block_failures([1, 2, 1, 400, 1, 2, 1, 3, 1, 2], 3, mpf(0), log10(mpf(2)))
    (324, 0)
    >>> block_failures([1, 2], 1, mpf(1), mpf(0))
    Traceback (most recent call last):
        ...
    ValueError: need 0 <= a < b <= 1
    """
    if not 0 <= a < b <= 1:
        raise ValueError("need 0 <= a < b <= 1")
    alpha = mpf(0)
    for quotient in reversed(quotients):
        alpha = 1 / (quotient + alpha)
    chain = convergents(quotients)
    q, q_next = chain[k][1], chain[k + 1][1]
    clearance = _norm(q * b) if a == 0 else min(_norm(q * a), _norm(q * b))
    m0 = int(floor(clearance * q_next / q))  # the no-crossing range of Lemma 2.5 [lem:lattice-lower](c)
    if m0 < 2:
        return 0, 0
    count, delta = 0, [mpf(0)]
    for n in range(1, m0 * q + 1):
        if a <= n * alpha - floor(n * alpha) < b:
            count += 1
        delta.append(count - n * (b - a))
    bad = sum(abs(delta[m * q + r] - (m * delta[q] + delta[r])) > TOLERANCE
              for m in range(m0) for r in range(1, q + 1))
    # the step in the proof of Theorem 3.1 [thm:zero-one](ii)
    bad += abs(delta[q]) < _norm(q * (b - a)) - TOLERANCE
    return m0 * q, bad


def last_large_ratio(alpha: float, limit: int, ratio: float) -> int | None:
    """Last n <= limit with S_n > ratio (ln n)^2, S_n = sum_{k <= n} 1/(k ||k alpha||).

    Parameters
    ----------
    alpha : float
        Irrational number in double precision.
    limit : int
        Range of n, at least 2.
    ratio : float
        Threshold.

    Returns
    -------
    int or None
        The last such n >= 2.

    Raises
    ------
    ValueError
        If ``limit`` is less than 2.

    Examples
    --------
    >>> last_large_ratio(math.log10(2), 10, 1.5)
    10
    >>> last_large_ratio(math.log10(2), 1, 1.5)
    Traceback (most recent call last):
        ...
    ValueError: limit must be at least 2, got 1
    """
    if limit < 2:
        raise ValueError(f"limit must be at least 2, got {limit}")
    total, last = 0.0, None
    for n in range(1, limit + 1):
        t = (n * alpha) % 1.0
        total += 1.0 / (n * min(t, 1 - t))
        if n >= 2 and total / math.log(n) ** 2 > ratio:
            last = n
    return last


def main(argv: list[str] | None = None) -> int:
    """Run the three checks; exit 1 if the block identity fails."""
    parser(__doc__).parse_args(argv)
    mp.dps = 50
    rng = random.Random(SEED)
    checked = bad = 0
    for _ in range(TRIALS):
        k = rng.randint(2, 5)
        quotients = ([rng.randint(1, 4) for _ in range(k)] + [rng.randint(300, 1500)]
                     + [rng.randint(1, 4) for _ in range(20)])
        # [0, log10 d) or a digit interval [log10 d, log10(d+1)), with equal probability
        if rng.random() < 0.5:
            a, b = mpf(0), log10(rng.randint(2, 9))
        else:
            d = rng.randint(2, 8)
            a, b = log10(d), log10(d + 1)
        n, failures = block_failures(quotients, k, a, b)
        checked, bad = checked + n, bad + failures
    print("CG-4 identity: N checked", checked, "failures", bad)
    alpha = math.log10(2)
    first = round(1 / alpha + 1 / (2 * _norm(2 * mpf(alpha))), 4) / math.log(2) ** 2  # S_2/(ln 2)^2
    print("CG-19: S_2/(ln 2)^2 =", float(first), " last N with ratio > 1.5:",
          last_large_ratio(alpha, SUM_LIMIT, RATIO))
    for name, a in (("phi", (1 + sqrt(5)) / 2), ("sqrt2", sqrt(2)), ("sqrt3", sqrt(3))):
        points = [float(n * a - floor(n * a)) for n in range(1, POINTS + 1)]
        print(f"CG-12: log10 D*_N({name}) at N={POINTS}: {math.log10(star_discrepancy(points)):.5f}")
    return exit_status(bad == 0)


if __name__ == "__main__":
    sys.exit(main())
