"""verify_lemma_3_1.py -- the golden-ratio example of the Diophantine sum bound.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Supplement Example S8.3 [SI:ex:dioph-golden] and Lemma S8.4 [SI:lem:dioph] (Diophantine sum bound):
    for alpha = phi all partial quotients equal 1, so M = 1 and S_N = sum_{k <= N} 1/(k ||k alpha||) <=
    3 (log N + 2)^2.  At N = 10^4 the bound is about 377 and the direct sum about 114, a factor about
    3.3.

Method
    Direct summation of S_N at 50 digits for N = 100, 1000, 10000.

Usage
    python3 -I verify_lemma_3_1.py

Output
    Three lines with S_N(phi), the bound (M+2)(log N + 2)^2 and their ratio; then the
    comparison at N = 10^4 with the values that Example S8.3 [SI:ex:dioph-golden] states.
    Saved log: verify_lemma_3_1_output.txt.

Runtime
    About 1 s.

Dependencies
    Python 3.10+, mpmath; the package benford_rotations in code/.

Reproducibility
    Deterministic: no random input.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.
    Lang (1966). Introduction to Diophantine Approximations. Addison-Wesley.

Notes
    The file name keeps an old lemma number.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

from mpmath import mp, mpf, nint, sqrt

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.cli import exit_status, parser

__all__ = ["diophantine_sum", "main", "sum_bound"]

DIGITS = 50
N_VALUES = (100, 1000, 10000)
STATED = (377, 114, 3.3)  # Example S8.3 [SI:ex:dioph-golden] at N = 10^4: bound, direct sum, their ratio
STATED_TOLERANCE = (0.5, 0.5, 0.05)  # half a unit of the last printed digit


def diophantine_sum(alpha: mpf, n: int) -> mpf:
    """S_n(alpha) = sum_{k <= n} 1/(k ||k alpha||), summed directly.

    Parameters
    ----------
    alpha : mpf
        Irrational number at the working precision.
    n : int
        Number of terms, at least 1.

    Returns
    -------
    mpf
        The sum.

    Raises
    ------
    ValueError
        If ``n`` is less than 1.

    Examples
    --------
    >>> golden = (1 + sqrt(mpf(5))) / 2
    >>> round(float(diophantine_sum(golden, 100)), 1)
    36.8
    >>> diophantine_sum(golden, 0)
    Traceback (most recent call last):
        ...
    ValueError: n must be at least 1, got 0
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    return sum((1 / (k * abs(k * alpha - nint(k * alpha))) for k in range(1, n + 1)), mpf(0))


def sum_bound(m: int, n: int) -> float:
    """The bound (M + 2)(log n + 2)^2 of Lemma S8.4 [SI:lem:dioph].

    Parameters
    ----------
    m : int
        Bound M on the partial quotients.
    n : int
        n >= 2.

    Returns
    -------
    float
        The bound.

    Raises
    ------
    ValueError
        If m < 1 or n < 2.

    Examples
    --------
    >>> round(sum_bound(1, 10**4))
    377
    >>> sum_bound(0, 10)
    Traceback (most recent call last):
        ...
    ValueError: need m >= 1 and n >= 2, got 0 and 10
    """
    if m < 1 or n < 2:
        raise ValueError(f"need m >= 1 and n >= 2, got {m} and {n}")
    return (m + 2) * (math.log(n) + 2) ** 2


def main(argv: list[str] | None = None) -> int:
    """Print the sum, the bound and their ratio; exit 1 if they miss the values of Example S8.3 [SI:ex:dioph-golden]."""
    parser(__doc__).parse_args(argv)
    mp.dps = DIGITS
    golden = (1 + sqrt(mpf(5))) / 2
    print("the Diophantine sum for the golden ratio (all partial quotients equal 1)")
    clean = True
    for n in N_VALUES:
        total, bound = float(diophantine_sum(golden, n)), sum_bound(1, n)
        clean &= total <= bound
        print(f"N = {n:>6}: S_N = {total:>7.2f}, bound 3 (log N + 2)^2 = {bound:>7.2f}, ratio = {bound / total:.2f}")
    found = (bound, total, bound / total)
    agree = all(abs(f - s) <= t for f, s, t in zip(found, STATED, STATED_TOLERANCE, strict=True))
    print(f"stated at N = 10^4: bound {STATED[0]}, sum {STATED[1]}, ratio {STATED[2]}: "
          f"{'agree' if agree else 'DISAGREE'}")
    return exit_status(clean and agree)


if __name__ == "__main__":
    sys.exit(main())
