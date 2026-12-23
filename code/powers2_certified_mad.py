"""powers2_certified_mad.py -- certified MAD(N) for the leading digits of 2^n, every N in a range.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Supplement Proposition S7.5 [SI:thm:powers2] (Powers of 2: certified finite range): MAD(N) <= 0.31
    (log10 N)^2/N for 100 <= N <= 10^6, with maximum 0.3007 of MAD(N) N/(log10 N)^2 at N = 146.

Method
    alpha and the digit boundaries log10 d are integers scaled by 10^P (P = 60 digits, from mpmath at
    80 digits).  {n alpha} is computed exactly as (n A) mod 10^P, with accumulated error below
    (n + 2) 10^-P.  The script records the smallest distance from any {n alpha} to a digit boundary;
    when it exceeds the error bound, every leading digit is certified.  MAD(N) =
    (1/9) sum_d |P_N(d) - log10(1 + 1/d)| is then exact up to float rounding of the final sums
    (relative error about 1e-15).
    Exact boundary hits occur only for 2^1 = 2, 2^2 = 4 and 2^3 = 8, so the first 64 digits are taken
    from the exact integers and the boundary-gap check starts at n = 65.

Usage
    python3 -I powers2_certified_mad.py [Nmax] [Nmin]     defaults Nmax = 1000000, Nmin = 100

Output
    The range, the smallest boundary distance, the error bound and whether the digits are certified, the
    maximum of MAD(N) N/(log10 N)^2 and where it occurs, the constant rounded up to two decimals, and
    the last N with MAD(N) >= 0.01.  Saved log: powers2_certified_mad_output.txt (default arguments).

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

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.cli import at_least, exit_status, parser
from benford_rotations.digits import DigitStream, mad

__all__ = ["last_above", "main", "worst_ratio"]

LEVEL = 0.01  # the Supplement: MAD(N) < 0.01 for every N >= 83
STATED_CONSTANT = 0.31  # Proposition S7.5 [SI:thm:powers2]: MAD(N) <= 0.31 (log10 N)^2/N on [100, 10^6]


def worst_ratio(stream: DigitStream, nmin: int, nmax: int) -> tuple[float, int]:
    """Largest value of MAD(N) N/(log10 N)^2 over nmin <= N <= nmax.

    Parameters
    ----------
    stream : DigitStream
        Digit source; its certificate is read afterwards.
    nmin, nmax : int
        Range of N, 2 <= nmin <= nmax.

    Returns
    -------
    (float, int)
        The maximum and the first N that attains it.

    Raises
    ------
    ValueError
        If the range is empty or starts below 2.

    Examples
    --------
    >>> value, where = worst_ratio(DigitStream(2), 100, 1000)
    >>> value < 0.31
    True
    >>> worst_ratio(DigitStream(2), 1, 10)
    Traceback (most recent call last):
        ...
    ValueError: need 2 <= nmin <= nmax, got 1 and 10
    """
    if not 2 <= nmin <= nmax:
        raise ValueError(f"need 2 <= nmin <= nmax, got {nmin} and {nmax}")
    best, where = 0.0, nmin
    for n, _ in stream.run(nmax):
        if n >= nmin:
            # the ratio of Proposition S7.5 [SI:thm:powers2]
            ratio = mad(stream.counts, n) * n / math.log10(n) ** 2
            if ratio > best:
                best, where = ratio, n
    return best, where


def last_above(level: float, nmax: int) -> int | None:
    """Last N <= nmax at which MAD(N) for 2^n is at least ``level``.

    Parameters
    ----------
    level : float
        Positive level.
    nmax : int
        Range of N.

    Returns
    -------
    int or None
        The last such N, or None if there is none.

    Raises
    ------
    ValueError
        If ``level`` is not positive.

    Examples
    --------
    >>> last_above(0.01, 1000)
    82
    >>> last_above(0.0, 1000)
    Traceback (most recent call last):
        ...
    ValueError: level must be positive, got 0.0
    """
    if level <= 0:
        raise ValueError(f"level must be positive, got {level}")
    stream, last = DigitStream(2), None
    for n, _ in stream.run(nmax):
        if mad(stream.counts, n) >= level:
            last = n
    return last


def main(argv: list[str] | None = None) -> int:
    """Print the certificate and the constant; exit 1 if either fails."""
    p = parser(__doc__)
    p.add_argument("nmax", nargs="?", type=at_least(2), default=1_000_000)
    p.add_argument("nmin", nargs="?", type=at_least(2), default=100)
    args = p.parse_args(argv)
    stream = DigitStream(2)
    ratio, where = worst_ratio(stream, args.nmin, args.nmax)
    print(f"range {args.nmin} <= N <= {args.nmax}")
    print(f"min distance from {{n alpha}} to a digit boundary: {stream.min_gap / stream.scale:.3e}")
    print(f"error bound on {{n alpha}}: {stream.error / stream.scale:.3e}  ->  "
          f"digits certified: {stream.certified}")
    print(f"max over N of MAD(N) * N / (log10 N)^2 = {ratio:.6f} at N = {where}")
    print(f"certified constant (rounded up to 2 decimals): {math.ceil(ratio * 100) / 100:.2f}")
    print(f"last N <= {args.nmax} with MAD(N) >= {LEVEL}: {last_above(LEVEL, args.nmax)}")
    return exit_status(stream.certified and ratio <= STATED_CONSTANT)


if __name__ == "__main__":
    sys.exit(main())
