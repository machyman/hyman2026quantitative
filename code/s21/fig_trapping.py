#!/usr/bin/env python3
"""fig_trapping.py -- Figure 1 [fig:trapping]: the trapping mechanism behind Theorem 3.1 [thm:zero-one].

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Figure 1 [fig:trapping] (Section 1 [sec:intro]).  Panel (a) shows the clusters of
    Lemma 2.5 [lem:lattice-lower](c); panel (b) shows the linear growth used in the proof of
    Theorem 3.1 [thm:zero-one](ii): along each residue class mod q_k, Delta_N is an arithmetic
    progression with step Delta_{q_k}.

Method
    alpha = [0; 1, 2, 1, 1, 3, 1, 2, A, 1, 2, 1, 3, ...] with A = 60, so q_k = 89 (k = 7) and
    q_{k+1} = 5372.  The interval is I_1 = [0, log10 2), the leading digit 1.
    (a) the points {n alpha}, n <= m q_k, near three lattice points j/q_k beside the endpoint
        log10 2, for m = 1..m0: each lattice point collects a cluster of m points on one side, and none
        crosses the endpoint;
    (b) Delta_N(alpha; I_1) for 1 <= N <= X = m0 q_k, with the points N = m q_k marked.
    alpha is the rational with these partial quotients (denominator about 1e14); its orbit up to X
    is that of any irrational with this prefix, and it is computed by integer arithmetic.

Usage
    python3 -I fig_trapping.py [OUT]     OUT defaults to fig_trapping.pdf in the working directory

Output
    fig_trapping.pdf, and two lines on stdout: q_k, q_{k+1}, mu = ||q_k log10 2||, m0, X and
    Delta_X, then the name of the file written.  Saved log: fig_trapping_output.txt.

Runtime
    About 1 s.

Dependencies
    Python 3.10+, mpmath, Matplotlib (tested with 3.11); the package benford_rotations in code/.

Reproducibility
    Deterministic: no random input.  Exact integer or interval arithmetic throughout.

References
    Khinchin (1964). Continued Fractions. University of Chicago Press.
    Lemma 2.5 [lem:lattice-lower] and Theorem 3.1 [thm:zero-one] of the paper.

Notes
    The count uses x < floor(Q log10 2) for x = nP mod Q.  This differs from {n alpha} < log10 2 only if
    some x equals floor(Q log10 2), that is if a point lies within 1/Q of the endpoint.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import matplotlib
from mpmath import floor, frac, log10, mp

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the folder that holds benford_rotations

from benford_rotations.cli import parser
from benford_rotations.continued import convergents

__all__ = ["Orbit", "draw", "main", "trapped_orbit"]

DIGITS = 60
QUOTIENTS = (1, 2, 1, 1, 3, 1, 2, 60, 1, 2, 1, 3, 1, 1, 2, 1, 4, 1, 2, 1, 1, 3)
INDEX = 7  # the large quotient a_8 = 60 follows q_7


class Orbit(NamedTuple):
    """The orbit over one window and its deviation from log10 2."""

    qk: int
    qk1: int
    clearance: float
    m0: int
    points: list[float]
    deviation: list[float]


def trapped_orbit(quotients: Sequence[int] = QUOTIENTS, k: int = INDEX) -> Orbit:
    """Exact orbit {n alpha}, n <= m0 q_k, and Delta_n for [0, log10 2).

    Parameters
    ----------
    quotients : sequence of int, optional
        a_1, a_2, ... of alpha, a rational.
    k : int, optional
        Index of the convergent in front of the large quotient.

    Returns
    -------
    Orbit
        The window parameters, the points and the deviations.

    Raises
    ------
    ValueError
        If there is no quotient a_{k+1}.

    Examples
    --------
    >>> orbit = trapped_orbit()
    >>> orbit.qk, orbit.m0 * orbit.qk == len(orbit.points)
    (89, True)
    >>> trapped_orbit((1, 2), 2)
    Traceback (most recent call last):
        ...
    ValueError: need a quotient after index k = 2
    """
    if not 1 <= k < len(quotients):
        raise ValueError(f"need a quotient after index k = {k}")
    chain = convergents(quotients)
    (p, q), (_, qk), (_, qk1) = chain[-1], chain[k], chain[k + 1]
    beta = log10(2)
    end = int(floor(beta * q))  # the endpoint in units of 1/q
    clearance = float(min(frac(qk * beta), 1 - frac(qk * beta)))
    m0 = math.floor(clearance * qk1 / qk)  # the largest m of Lemma 2.5 [lem:lattice-lower](c)
    points, deviation, count, x = [], [], 0, 0
    for n in range(1, m0 * qk + 1):
        x = (x + p) % q
        count += x < end  # x/q < log10 2, compared in integers
        points.append(x / q)
        deviation.append(count - n * float(beta))
    return Orbit(qk, qk1, clearance, m0, points, deviation)


def draw(orbit: Orbit, path: str) -> None:
    """Draw Figure 1 [fig:trapping]: the clusters beside the lattice, and the deviation over the window.

    Parameters
    ----------
    orbit : Orbit
        Result of ``trapped_orbit``.
    path : str
        Output file; its suffix sets the format.
    """
    qk, beta = orbit.qk, math.log10(2)
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.2, 3.4))
    # (a) the lattice points j/q_k next to the endpoint
    j0 = round(beta * qk)
    low, high = (j0 - 1.5) / qk, (j0 + 1.5) / qk
    for j in range(j0 - 1, j0 + 2):
        left.axvline(j / qk, color="0.75", lw=0.8, zorder=0)
    left.axvline(beta, color="C3", lw=1.4, label=r"endpoint $\log_{10}2$")
    near = [(t, i // qk + 1) for i, t in enumerate(orbit.points) if low <= t <= high]
    left.scatter([t for t, _ in near], [m for _, m in near], s=5, color="C0", label=r"$\{n\alpha\}$, $n \leq mq_k$")
    left.set_xlim(low, high)
    left.set_xlabel(r"position on the circle (lattice $j/q_k$ in grey)")
    left.set_ylabel(r"block $m$ containing $n$")
    left.set_title(rf"(a) clusters beside the lattice, $q_k = {qk}$", fontsize=10)
    left.legend(loc="upper right", fontsize=7, frameon=False)
    # (b) at N = m q_k the deviation is m Delta_{q_k}, Lemma 2.5 [lem:lattice-lower](c)
    right.plot(range(1, len(orbit.deviation) + 1), orbit.deviation, lw=0.5, color="C0")
    marks = [qk * m for m in range(1, orbit.m0 + 1)]
    right.plot(marks, [orbit.deviation[n - 1] for n in marks], "o", ms=2.5, color="C3", label=r"$N = mq_k$")
    right.set_xlabel(r"$N$")
    right.set_ylabel(r"$\Delta_N(\alpha; [0, \log_{10}2))$")
    right.set_title(r"(b) linear growth on the window $N \leq m_0q_k$", fontsize=10)
    right.legend(loc="upper left", fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """Compute the orbit, print its parameters and write the figure."""
    p = parser(__doc__)
    p.add_argument("path", nargs="?", default="fig_trapping.pdf")
    args = p.parse_args(argv)
    mp.dps = DIGITS
    orbit = trapped_orbit()
    print(f"q_k={orbit.qk} q_k+1={orbit.qk1} mu={orbit.clearance:.4f} m0={orbit.m0} "
          f"X={orbit.m0 * orbit.qk} Delta_X={orbit.deviation[-1]:.3f}")
    draw(orbit, args.path)
    print("wrote", args.path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
