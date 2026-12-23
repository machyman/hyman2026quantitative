#!/usr/bin/env python3
"""s6_fibonacci_mad.py -- certified Benford MAD profile of the Fibonacci numbers.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Supplement Corollary S7.14 [SI:cor:fibonacci] (Fibonacci sequence) and its numerical part: sup N
    MAD(N)/ln N = 0.2301 at N = 256 over 100 <= N <= 10^6 (the Supplement on linear recurrences).

Method
    For 1 <= n <= 300 the leading digit of F_n is read from the exact integer.  For n > 300, F_n =
    phi^n/sqrt 5 (1 - (-1)^n phi^(-2n)), and the relative correction is below 10^-120, so the leading
    digit of F_n is that of 10^(y_n) with y_n = {n log10 phi - log10 sqrt 5}, provided y_n is not within
    10^-50 of a digit boundary log10 d.  y_n is computed in exact integer arithmetic at scale 10^60
    (accumulated error below n 10^-60), and the script reports the smallest distance to a boundary as
    the certificate.

Usage
    python3 -I s6_fibonacci_mad.py

Output
    The smallest boundary distance, sup N MAD(N)/ln N and sup N MAD(N)/(log10 N)^2 over
    100 <= N <= 10^6 with their arguments, and MAD at N = 10^2, ..., 10^6.  Saved log:
    s6_fibonacci_mad_output.txt.

Runtime
    About 2 s.

Dependencies
    Python 3.10+, mpmath; the package benford_rotations in code/.

Reproducibility
    Deterministic: no random input.  Exact integer or interval arithmetic throughout.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.
"""

from __future__ import annotations

import bisect
import math
import sys
from collections.abc import Iterator
from pathlib import Path

from mpmath import floor, log10, mp, sqrt

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.cli import exit_status, parser
from benford_rotations.continued import log10_scaled
from benford_rotations.digits import mad

__all__ = ["fibonacci_digits", "main"]

SCALE = 10**60
EXACT_TERMS = 300  # beyond n = 300 the relative correction (-1)^n phi^(-2n) is below 10^-120
SAFE_GAP = 10**10  # 10^-50 in units of 1/SCALE: far above the accumulated error n 10^-60
NMAX = 10**6
REPORT_AT = (100, 1000, 10**4, 10**5, 10**6)


def fibonacci_digits(nmax: int) -> Iterator[tuple[int, int, int]]:
    """Leading digits of F_1, ..., F_nmax with their distance to a digit boundary.

    Parameters
    ----------
    nmax : int
        Last index.

    Yields
    ------
    (int, int, int)
        n, the leading digit of F_n, and the distance from {n log10 phi - log10 sqrt 5} to the
        nearest boundary in units of 10^-60 (SCALE for n <= 300, where F_n is exact).

    Raises
    ------
    ValueError
        If ``nmax`` is less than 1.

    Examples
    --------
    >>> [d for _, d, _ in fibonacci_digits(12)]
    [1, 1, 2, 3, 5, 8, 1, 2, 3, 5, 8, 1]
    >>> n, digit, gap = list(fibonacci_digits(301))[-1]      # F_301 = 3.59...e62
    >>> n, digit, gap > SAFE_GAP
    (301, 3, True)
    """
    if nmax < 1:
        raise ValueError(f"nmax must be at least 1, got {nmax}")
    mp.dps = 90
    step = log10_scaled((1 + sqrt(5)) / 2, SCALE)
    shift = int(floor(log10(sqrt(5)) * SCALE))
    bounds = [log10_scaled(d, SCALE) for d in range(2, 10)]
    previous, current = 0, 1  # F_0, F_1
    for n in range(1, nmax + 1):
        if n <= EXACT_TERMS:
            yield n, int(str(current)[0]), SCALE
            previous, current = current, previous + current
        else:
            y = (n * step - shift) % SCALE  # Binet: F_n = phi^n/sqrt 5 (1 - (-1)^n phi^(-2n))
            gap = min(y, SCALE - y, *(abs(y - b) for b in bounds))
            yield n, bisect.bisect_right(bounds, y) + 1, gap


def main(argv: list[str] | None = None) -> int:
    """Print the certificate, the two suprema and MAD at powers of ten; exit 1 if not certified."""
    parser(__doc__).parse_args(argv)
    counts = [0] * 9
    min_gap = SCALE
    sup_ln, sup_log10 = (0.0, 0), (0.0, 0)
    report = {}
    for n, digit, gap in fibonacci_digits(NMAX):
        counts[digit - 1] += 1
        min_gap = min(min_gap, gap)
        if n < 100:
            continue
        value = mad(counts, n)
        # Corollary S7.14 [SI:cor:fibonacci]
        sup_ln = max(sup_ln, (n * value / math.log(n), n), key=lambda t: t[0])
        sup_log10 = max(sup_log10, (n * value / math.log10(n) ** 2, n), key=lambda t: t[0])
        if n in REPORT_AT:
            report[n] = value
    print("smallest distance to a digit boundary (n > 300):", min_gap / SCALE)
    print("sup N*MAD/ln N on [100, 1e6]:      {:.4f} at N = {}".format(*sup_ln))
    print("sup N*MAD/(log10 N)^2 on [100,1e6]: {:.4f} at N = {}".format(*sup_log10))
    for n, value in report.items():
        print(f"MAD({n}) = {value:.4e}")
    return exit_status(min_gap > SAFE_GAP)


if __name__ == "__main__":
    sys.exit(main())
