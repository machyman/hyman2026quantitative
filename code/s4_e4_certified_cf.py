"""s4_e4_certified_cf.py -- certified continued-fraction expansions of log10 r for seven constants.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Supplement Table S2 [SI:tab:exceptional] (exceptional bases) and the partial-quotient bounds used in
    Supplement Section S7 [SI:sec:S-classical]: log10 2 has maximum 42 among a_1..a_100
    (Example S7.3 [SI:ex:two-vs-seven], Proposition S7.5 [SI:thm:powers2]), and log10 7 has a_7 = 4813
    (Proposition S7.6 [SI:thm:powers7]).  Also the bound M_100 = 42 used for
    Figure S2 [SI:fig:spectral-convergence].

Method
    Interval arithmetic (mpmath.iv) at 400 decimal digits: log10 r is enclosed in an interval
    [lo, hi]; the Gauss map is applied to the interval, and a partial quotient is accepted only when
    floor(lo) = floor(hi).  The expansion stops at the first ambiguous step, so every quotient used is
    certified.

Usage
    python3 -I s4_e4_certified_cf.py [terms]     default terms = 100

Output
    For log10 2, 3, 7, phi, 5, e and pi: the number of certified quotients, the maximum and its index,
    a_1..a_20, every quotient >= 20 and q_1..q_8.  Saved log: s4_e4_certified_cf_output.txt.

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

from mpmath import iv

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.cli import at_least, exit_status, parser
from benford_rotations.continued import INTERVAL_DIGITS, certified_quotients, convergents

__all__ = ["large_quotients", "log10_constants", "main"]

LARGE = 20  # partial quotients listed with their index


def log10_constants() -> dict[str, object]:
    """Intervals that enclose log10 of 2, 3, 7, phi, 5, e and pi.

    Returns
    -------
    dict of str to mpmath.iv.mpf
        One enclosure per name.

    Examples
    --------
    >>> enclosures = log10_constants()
    >>> list(enclosures)
    ['log10 2', 'log10 3', 'log10 7', 'log10 phi', 'log10 5', 'log10 e', 'log10 pi']
    >>> certified_quotients(enclosures["log10 pi"], 6)
    [0, 2, 87, 4, 1, 1]
    """
    iv.dps = INTERVAL_DIGITS
    ten = iv.log(10)
    return {
        "log10 2": iv.log(2) / ten,
        "log10 3": iv.log(3) / ten,
        "log10 7": iv.log(7) / ten,
        "log10 phi": iv.log((1 + iv.sqrt(5)) / 2) / ten,
        "log10 5": iv.log(5) / ten,
        "log10 e": 1 / ten,
        "log10 pi": iv.log(iv.pi) / ten,
    }


def large_quotients(quotients: list[int], floor: int = LARGE) -> list[tuple[int, int]]:
    """Pairs (k, a_k) with a_k >= floor.

    Parameters
    ----------
    quotients : list of int
        a_1, a_2, ...
    floor : int, optional
        Smallest quotient listed, at least 1.

    Returns
    -------
    list of (int, int)
        Index (from 1) and value.

    Raises
    ------
    ValueError
        If ``floor`` is less than 1.

    Examples
    --------
    >>> large_quotients([1, 5, 2, 5, 6, 1, 4813])
    [(7, 4813)]
    >>> large_quotients([1, 2], floor=0)
    Traceback (most recent call last):
        ...
    ValueError: floor must be at least 1, got 0
    """
    if floor < 1:
        raise ValueError(f"floor must be at least 1, got {floor}")
    return [(k, a) for k, a in enumerate(quotients, start=1) if a >= floor]


def main(argv: list[str] | None = None) -> int:
    """Print the certified expansions; exit 1 if any stops before the requested length."""
    p = parser(__doc__)
    p.add_argument("terms", nargs="?", type=at_least(20), default=100)
    args = p.parse_args(argv)
    complete = True
    for name, enclosure in log10_constants().items():
        quotients = certified_quotients(enclosure, args.terms + 1)[1:]  # drop a_0
        complete &= len(quotients) == args.terms
        largest = max(quotients)  # 42 for log10 2 (Example S7.3 [SI:ex:two-vs-seven])
        print(f"{name}: {len(quotients)} certified partial quotients; max {largest} "
              f"at k = {quotients.index(largest) + 1}")
        print(f"  a_1..a_20 = {quotients[:20]}")
        print(f"  partial quotients >= 20 (k, a_k): {large_quotients(quotients)}")
        print(f"  denominators q_1..q_8 = {[q for _, q in convergents(quotients[:8])[1:]]}")
    return exit_status(complete)


if __name__ == "__main__":
    sys.exit(main())
