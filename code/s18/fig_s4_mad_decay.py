#!/usr/bin/env python3
"""fig_s4_mad_decay.py -- coordinates and slopes of Supplement Figure S4 [SI:fig:convergence] (MAD for 2^n, 3^n, 7^n).

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Supplement Figure S4 [SI:fig:convergence]: log10 MAD(N) of the leading digits of r^n, r = 2, 3, 7,
    at N = round(10^x); the caption quotes the least-squares slopes -0.90 and -0.92 for r = 2 and 3, and
    the plateau for r = 7 (Proposition S7.6 [SI:thm:powers7]).

Method
    Exact leading digits: the significand of r^n is tracked as an integer with 60 guard digits
    (truncation error per step below 10^-59, far below any digit-boundary gap that occurs for
    n <= 10^6).  MAD(N) = (1/9) sum_d |count_d/N - log10(1 + 1/d)|.  Slopes are least squares of
    log10 MAD against log10 N.  The Supplement's LaTeX draws the figure from the printed coordinates.

Usage
    python3 -I fig_s4_mad_decay.py

Output
    One line per r: the slope and the pgfplots coordinates.  Saved log: fig_s4_mad_decay_output.txt.

Runtime
    About 1 s.

Dependencies
    Python 3.10+ (standard library only); the package benford_rotations in code/.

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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the folder that holds benford_rotations

from benford_rotations.cli import exit_status, parser
from benford_rotations.digits import mad, significand_digits

__all__ = ["least_squares_slope", "mad_curve", "main"]

GRID = (2.00, 2.30, 2.70, 3.00, 3.30, 3.70, 4.00, 4.30, 4.70, 5.00, 5.30, 5.70, 6.00)  # log10 N


def mad_curve(base: int, grid: Sequence[float] = GRID) -> list[tuple[float, float]]:
    """Points (x, log10 MAD(N)) for base^n, N = round(10^x).

    Parameters
    ----------
    base : int
        Integer base in 2..9.
    grid : sequence of float, optional
        Increasing values of x = log10 N.

    Returns
    -------
    list of (float, float)
        The points.

    Raises
    ------
    ValueError
        If the grid is not increasing.

    Examples
    --------
    >>> [(x, round(y, 2)) for x, y in mad_curve(2, (2.0, 3.0))]
    [(2.0, -2.41), (3.0, -3.17)]
    >>> mad_curve(2, (3.0, 2.0))
    Traceback (most recent call last):
        ...
    ValueError: the grid must be increasing
    """
    if list(grid) != sorted(set(grid)):
        raise ValueError("the grid must be increasing")
    targets = {int(round(10**x)): x for x in grid}
    counts, out = [0] * 9, []
    for n, d in significand_digits(base, max(targets)):
        counts[d - 1] += 1
        if n in targets:
            out.append((targets[n], math.log10(mad(counts, n))))
    return out


def least_squares_slope(points: Sequence[tuple[float, float]]) -> float:
    """Slope of the least-squares line through the points.

    Parameters
    ----------
    points : sequence of (float, float)
        At least two points with different abscissae.

    Returns
    -------
    float
        The slope.

    Raises
    ------
    ValueError
        If there are fewer than two points.

    Examples
    --------
    >>> least_squares_slope([(0.0, 1.0), (1.0, 0.0), (2.0, -1.0)])
    -1.0
    >>> least_squares_slope([(0.0, 1.0)])
    Traceback (most recent call last):
        ...
    ValueError: need at least two points, got 1
    """
    if len(points) < 2:
        raise ValueError(f"need at least two points, got {len(points)}")
    x_mean = sum(x for x, _ in points) / len(points)
    y_mean = sum(y for _, y in points) / len(points)
    return (sum((x - x_mean) * (y - y_mean) for x, y in points)
            / sum((x - x_mean) ** 2 for x, _ in points))


def main(argv: list[str] | None = None) -> int:
    """Print the slope and the coordinates for the bases 2, 3 and 7 of Figure S4 [SI:fig:convergence]."""
    parser(__doc__).parse_args(argv)
    slopes = []
    for base in (2, 3, 7):
        curve = mad_curve(base)
        slopes.append(least_squares_slope(curve))
        print(f"r={base} slope={slopes[-1]:.2f} coords:", " ".join(f"({x:.2f}, {y:.2f})" for x, y in curve))
    return exit_status(max(slopes) < 0)


if __name__ == "__main__":
    sys.exit(main())
