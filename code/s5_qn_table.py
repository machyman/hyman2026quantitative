"""s5_qn_table.py -- the normalized squared deviation Q_N for r^n (Supplement Table S4 [SI:tab:chi-sq-evidence]).

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Supplement Table S4 [SI:tab:chi-sq-evidence]: Q_N = sum_d Delta_N(d)^2/(N p_d) for r = 2, phi, e,
    pi, 7 at N = 10^3..10^6.

Method
    Counts are exact floor sums for alpha = floor(2^160 log10 r)/2^160, by
    benford_rotations.floorsum.  For integer r the
    first 64 powers are checked against exact integers, and the counts corrected where a power sits on
    a digit boundary.

Usage
    python3 -I s5_qn_table.py

Output
    One line per base: Q_N and MAD(N) at N = 10^3, 10^4, 10^5, 10^6.  Saved log: s5_qn_table_output.txt.

Runtime
    Under 1 s.

Dependencies
    Python 3.10+, mpmath; the package benford_rotations in code/.

Reproducibility
    Deterministic: no random input.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.
"""

from __future__ import annotations

import sys
from pathlib import Path

from mpmath import e, log10, mp, mpf, pi, sqrt

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.cli import parser
from benford_rotations.digits import BENFORD, EXACT_POWERS, q_statistic
from benford_rotations.floorsum import RotationCounter

__all__ = ["main", "power_deviations"]

N_VALUES = (10**3, 10**4, 10**5, 10**6)  # the columns of Table S4 [SI:tab:chi-sq-evidence]


def power_deviations(counter: RotationCounter, r: int | mpf, n: int) -> list[float]:
    """Exact deviations Delta_N(d) of the leading digits of r, r^2, ..., r^n.

    Parameters
    ----------
    counter : RotationCounter
        Exact counter.
    r : int or mpmath.mpf
        Base r > 1.  For an integer base the first 64 digits are read from the integers r^n,
        since powers such as 2, 4 and 8 sit on a digit boundary.
    n : int
        Number of terms, at least 64.

    Returns
    -------
    list of float
        The nine deviations.

    Raises
    ------
    ValueError
        If ``n`` is less than 64.

    Examples
    --------
    >>> dev = power_deviations(RotationCounter(), 2, 1000)
    >>> [round(x, 2) for x in dev[:3]]            # digits 1 and 3: 301 and 125 powers
    [-0.03, -0.09, 0.06]
    >>> abs(sum(dev)) < 1e-9
    True
    >>> power_deviations(RotationCounter(), 2, 10)
    Traceback (most recent call last):
        ...
    ValueError: n must be at least 64, got 10
    """
    if n < EXACT_POWERS:
        raise ValueError(f"n must be at least {EXACT_POWERS}, got {n}")
    if not isinstance(r, int):
        # no power of an irrational base sits on a digit boundary
        return counter.digit_deviations(counter.grid(log10(r)), n)
    p = counter.grid_log10(r)
    deviations = counter.digit_deviations(p, n)
    # the grid point lies below log10 r, so a power that equals d 10^k falls just below its boundary;
    # replace the grid's first 64 digits by the exact ones
    exact = [0] * 9
    for k in range(1, EXACT_POWERS + 1):
        exact[int(str(r**k)[0]) - 1] += 1
    grid = counter.digit_deviations(p, EXACT_POWERS)
    return [deviations[i] + (exact[i] - EXACT_POWERS * BENFORD[i] - grid[i]) for i in range(9)]


def main(argv: list[str] | None = None) -> int:
    """Print Q_N and MAD(N) for the five bases of Table S4 [SI:tab:chi-sq-evidence]; see the header."""
    parser(__doc__).parse_args(argv)
    mp.dps = 70
    counter = RotationCounter()
    for name, r in (("2", 2), ("phi", (1 + sqrt(5)) / 2), ("e", +e), ("pi", +pi), ("7", 7)):
        row = []
        for n in N_VALUES:
            deviations = power_deviations(counter, r, n)
            # MAD(N) = (1/9) sum_d |Delta_N(d)|/N
            mad = sum(abs(x) for x in deviations) / 9 / n
            row.append(f"Q={q_statistic(deviations, n):.3f} MAD={mad:.3e}")
        print(f"{name:4s}", " | ".join(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
