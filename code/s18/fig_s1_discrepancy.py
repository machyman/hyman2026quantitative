#!/usr/bin/env python3
"""fig_s1_discrepancy.py -- coordinates of the curves of Supplement Figure S1 [SI:fig:S-quadratic-discrepancy].

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Supplement Figure S1 [SI:fig:S-quadratic-discrepancy] and Proposition S4.1 [SI:prop:S-quadratic]
    (quadratic irrationals): log10 D*_N of ({n alpha}), n <= N, for alpha = phi, sqrt 2, sqrt 3 at N =
    round(10^x), x = 2.0, 2.5, ..., 5.0.

Method
    Star discrepancy by sorting, as in benford_rotations.discrepancy.  Fractional parts in
    40-digit arithmetic.  The Supplement's LaTeX draws the figure from the printed coordinates.

Usage
    python3 -I fig_s1_discrepancy.py

Output
    Three lines (phi, sqrt2, sqrt3) of pgfplots coordinates '(x, log10 D*)', and two lines for the
    dashed bounds of Theorem S7.4 [SI:thm:main], M = 1 and 2.  Saved log: fig_s1_discrepancy_output.txt.

Runtime
    About 2 s.

Dependencies
    Python 3.10+, mpmath; the package benford_rotations in code/.

Reproducibility
    Deterministic: no random input.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from pathlib import Path

from mpmath import floor, mp, mpf, sqrt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the folder that holds benford_rotations

from benford_rotations.cli import parser
from benford_rotations.discrepancy import niederreiter_bound, star_discrepancy

__all__ = ["bound_curve", "computed_curve", "main"]

ABSCISSAE = (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)  # log10 N


def computed_curve(alpha: mpf, abscissae: Sequence[float] = ABSCISSAE) -> list[tuple[float, float]]:
    """Points (x, log10 D*_N) of a computed curve of Figure S1 [SI:fig:S-quadratic-discrepancy], N = round(10^x).

    Parameters
    ----------
    alpha : mpmath.mpf
        Rotation number at the working precision.
    abscissae : sequence of float, optional
        Values of x.

    Returns
    -------
    list of (float, float)
        The points.

    Raises
    ------
    ValueError
        If an abscissa is negative.

    Examples
    --------
    >>> [(x, round(y, 2)) for x, y in computed_curve((1 + sqrt(5)) / 2, (2.0,))]
    [(2.0, -1.85)]
    >>> computed_curve(sqrt(2), (-1.0,))
    Traceback (most recent call last):
        ...
    ValueError: abscissae must be nonnegative
    """
    if min(abscissae) < 0:
        raise ValueError("abscissae must be nonnegative")
    out = []
    for x in abscissae:
        points = [float(n * alpha - floor(n * alpha)) for n in range(1, int(round(10**x)) + 1)]
        out.append((x, math.log10(star_discrepancy(points))))
    return out


def bound_curve(m: int, abscissae: Sequence[float] = ABSCISSAE) -> list[tuple[float, float]]:
    """Points (x, log10 of the bound of Theorem S7.4 [SI:thm:main]) of a dashed curve of
    Figure S1 [SI:fig:S-quadratic-discrepancy].

    Parameters
    ----------
    m : int
        Bound M on the partial quotients.
    abscissae : sequence of float, optional
        Values of x = log10 N.

    Returns
    -------
    list of (float, float)
        The points.

    Raises
    ------
    ValueError
        If an abscissa is negative.

    Examples
    --------
    >>> [(x, round(y, 2)) for x, y in bound_curve(1, (2.0,))]
    [(2.0, -0.72)]
    >>> bound_curve(1, (-1.0,))
    Traceback (most recent call last):
        ...
    ValueError: abscissae must be nonnegative
    """
    if min(abscissae) < 0:
        raise ValueError("abscissae must be nonnegative")
    return [(x, math.log10(niederreiter_bound(int(round(10**x)), m))) for x in abscissae]


def main(argv: list[str] | None = None) -> int:
    """Print the coordinates of the computed curves and of the bounds."""
    parser(__doc__).parse_args(argv)
    mp.dps = 40
    for name, alpha in (("phi", (1 + sqrt(5)) / 2), ("sqrt2", sqrt(2)), ("sqrt3", sqrt(3))):
        print(name, " ".join(f"({x:.2f}, {y:.2f})" for x, y in computed_curve(alpha)))
    for m in (1, 2):
        print(f"bound, M = {m}:", " ".join(f"({x:.2f}, {y:.2f})" for x, y in bound_curve(m)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
