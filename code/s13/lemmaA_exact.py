#!/usr/bin/env python3
"""lemmaA_exact.py -- brute-force check of the one-step sum of Lemma S1.2 [SI:lem:S-lattice].

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Supplement Lemma S1.2 [SI:lem:S-lattice] (i) and (ii): for S(gamma) = sum e(q gamma) |K cap J(q, m;
    tau X)| over coprime (q, m) with p1 < q <= N, |S(0) - c0 |X||K| W| <= |X| E_1/(p1^2 G) and
    |S(gamma)| <= |X| E_2/(p1^2 G). main_error_bound and twisted_error_bound hold E_1 and E_2 of the
    lemma.

Method
    S(h) = sum over coprime (q, m), p1 < q <= N, of e(h q beta) |K cap J(q, m; tau X)|, with
    K = m1/p1 + sigma Y/(p1^2 G) and J(q, m; tau X) = m/q + (-1)^m tau X/(q^2 G).  G plays the role
    of ln N (G an integer, N = floor(e^G)); Lambda = 1/delta bounds X and Y.  Every interval length is
    an exact integer over the common denominator L = p1^2 q^2 G DEN; floats enter only when the
    lengths are accumulated (math.fsum) and in the twist e(h q beta).  The loop runs over q and over all
    m with J(q, m) near K.  It does not use the lattice parametrization (n, l) of the proof, so it
    checks the statement independently.

Usage
    python3 -I lemmaA_exact.py [G] [first last]     G defaults to 12; first:last selects cases The saved
    log was made with G = 9, 11, 13 (G = 13 for the first five cases only) and 12, in that order.

Output
    For each case: the number of pairs, S(0), the main term c0 |X||Y| W/(p1^2 G), their ratio, the
    difference and the bound with 'ok=True' or 'ok=False'; then for h = 1, 2, 3 the twisted sum and
    its bound.  Saved log: lemmaA_exact.log (four runs).

Runtime
    Seconds for G = 9; minutes for G = 13.

Dependencies
    Python 3.10+ (standard library only); the package benford_rotations in code/.

Reproducibility
    Deterministic: no random input.

References
    Dolgopyat and Sarig (2020). Quenched and annealed temporal limit theorems for
        circle rotations. Asterisque 415.

Notes
    A control, not a proof: the statements are proved in Supplement
    Section S1 [SI:sec:S-uniform-phases].
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from math import gcd
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the folder that holds benford_rotations

from benford_rotations.cli import at_least, exit_status, parser

__all__ = ["CASES", "DEN", "LAMBDA", "Case", "main", "main_error_bound", "one_step_sum", "twisted_error_bound"]

DEN = 2  # the endpoints of X and Y are integers over DEN
LAMBDA = 2  # Lambda = 1/delta bounds X and Y
G_MIN = 8  # Lemma S1.2 [SI:lem:S-lattice] needs G > 4 Lambda
INTENSITY = 6 / math.pi**2  # c_0
TWISTS = (1, 2, 3)
D_MAX = 300  # the bounds hold for every D >= 1; the smallest over D < D_MAX is reported


class Case(NamedTuple):
    """An earlier resonance m1/p1 with its sign and window (sigma Y), and the window tau X."""

    p1: int
    m1: int
    sigma: int
    y: tuple[int, int]
    tau: int
    x: tuple[int, int]


CASES = (
    Case(29, 12, +1, (1, 4), +1, (0, 4)),
    Case(29, 12, -1, (0, 4), -1, (2, 4)),
    Case(31, 7, +1, (2, 3), -1, (0, 2)),
    Case(93, 40, -1, (0, 2), +1, (0, 4)),
    Case(196, 75, +1, (1, 4), +1, (0, 4)),
    Case(485, 222, +1, (1, 4), +1, (0, 4)),
)


def one_step_sum(
    case: Case, g: int, n: int, twists: Sequence[int] = (), beta: float = 0.0
) -> tuple[float, dict[int, float], int]:
    """S(0) and |S(h)| = |sum e(h q beta) |K cap J(q, m; tau X)|| by brute force.

    Every interval length is an exact integer over the common denominator p1^2 q^2 G DEN.

    Parameters
    ----------
    case : Case
        The interval K = m1/p1 + sigma Y/(p1^2 G) and the window tau X.
    g : int
        Stands for log N.
    n : int
        Largest q, above p1.
    twists : sequence of int, optional
        The frequencies h.
    beta : float, optional
        Endpoint in the phase e(h q beta).

    Returns
    -------
    (float, dict of int to float, int)
        S(0), |S(h)| for each h, and the number of pairs (q, m) that meet K.

    Raises
    ------
    ValueError
        If p1 and m1 are not coprime, or n <= p1.

    Examples
    --------
    >>> total, _, pairs = one_step_sum(CASES[0], 8, 2980)
    >>> pairs > 0 and total > 0
    True
    >>> one_step_sum(Case(4, 2, 1, (0, 4), 1, (0, 4)), 8, 100)
    Traceback (most recent call last):
        ...
    ValueError: need gcd(p1, m1) = 1 and n > p1, got p1 = 4, m1 = 2, n = 100
    """
    p1, m1, sigma, (ya, yb), tau, (xa, xb) = case
    if gcd(p1, m1) != 1 or n <= p1:
        raise ValueError(f"need gcd(p1, m1) = 1 and n > p1, got p1 = {p1}, m1 = {m1}, n = {n}")
    lengths: list[float] = []
    twisted = {h: [0.0, 0.0] for h in twists}
    p2 = p1 * p1
    for q in range(p1 + 1, n + 1):
        q2 = q * q
        common = p2 * q2 * g * DEN
        ends = [m1 * p1 * q2 * g * DEN + sigma * y * q2 for y in (ya, yb)]  # K, times common
        k_low, k_high = min(ends), max(ends)
        reach = xb * p2
        base = q * p2 * g * DEN  # (m/q) times common is m base
        for m in range(-((-(k_low - reach)) // base), (k_high + reach) // base + 1):
            if gcd(m, q) != 1:
                continue
            # J(q, m; tau X) = m/q + (-1)^m tau X/(q^2 G): the side alternates with the parity of m
            side = tau if m % 2 == 0 else -tau
            j_ends = (m * base + side * xa * p2, m * base + side * xb * p2)
            overlap = min(max(j_ends), k_high) - max(min(j_ends), k_low)
            if overlap > 0:
                w = overlap / common
                lengths.append(w)
                for h in twists:
                    angle = 2 * math.pi * ((h * q * beta) % 1.0)
                    twisted[h][0] += w * math.cos(angle)
                    twisted[h][1] += w * math.sin(angle)
    return math.fsum(lengths), {h: math.hypot(*v) for h, v in twisted.items()}, len(lengths)


def main_error_bound(p1: int, g: int, length_x: float, big_d: int) -> float:
    """Bound |X| E_1/(p1^2 G) on |S(0) - main term|, Lemma S1.2 [SI:lem:S-lattice](i).

    Parameters
    ----------
    p1, g : int
        Earlier resonance and the stand-in for log N.
    length_x : float
        |X|.
    big_d : int
        The free parameter D >= 1.

    Returns
    -------
    float
        The bound.

    Raises
    ------
    ValueError
        If ``big_d`` is less than 1.

    Examples
    --------
    >>> main_error_bound(29, 12, 2.0, 20) > main_error_bound(29, 24, 2.0, 20)
    True
    >>> main_error_bound(29, 12, 2.0, 0)
    Traceback (most recent call last):
        ...
    ValueError: D must be at least 1, got 0
    """
    if big_d < 1:
        raise ValueError(f"D must be at least 1, got {big_d}")
    lam = LAMBDA
    e1 = (20 * lam**2 / g**2 + (2 * lam**2 / g**2 + 3 * lam) / big_d
          + 2 * (lam * (1 + math.log(big_d) + math.log(g)) + 2 + lam * math.log(lam)) / g)
    return length_x / (p1 * p1 * g) * e1


def twisted_error_bound(p1: int, g: int, length_x: float, big_d: int, theta: float) -> float:
    """Bound |X| E_2/(p1^2 G) on |S(h)|, Lemma S1.2 [SI:lem:S-lattice](ii).

    Parameters
    ----------
    p1, g, length_x, big_d
        As in ``main_error_bound``.
    theta : float
        min over d <= D of ||d h p1 beta||, positive.

    Returns
    -------
    float
        The bound.

    Raises
    ------
    ValueError
        If ``theta`` is not positive.

    Examples
    --------
    >>> twisted_error_bound(29, 12, 2.0, 20, 0.1) < twisted_error_bound(29, 12, 2.0, 20, 0.01)
    True
    >>> twisted_error_bound(29, 12, 2.0, 20, 0.0)
    Traceback (most recent call last):
        ...
    ValueError: theta must be positive, got 0.0
    """
    if theta <= 0:
        raise ValueError(f"theta must be positive, got {theta}")
    lam = LAMBDA
    e2 = 16 * lam**2 / g**2 + 2 * lam**2 / (g**2 * theta) + (2 * lam**2 / g**2 + 2 * lam) / big_d
    return length_x / (p1 * p1 * g) * e2


def _norm(x: float) -> float:
    return abs(x - round(x))


def _best_twisted_bound(case: Case, g: int, length_x: float, h: int, beta: float) -> tuple[float, int, float]:
    # smallest bound over D, with the running minimum theta of the lemma
    best, theta = (math.inf, 0, 0.0), 1.0
    for big_d in range(1, D_MAX):
        theta = min(theta, _norm(h * big_d * case.p1 * beta))
        value = twisted_error_bound(case.p1, g, length_x, big_d, theta)
        if value < best[0]:
            best = (value, big_d, theta)
    return best


def main(argv: list[str] | None = None) -> int:
    """Compare the sums with the bounds of Lemma S1.2 [SI:lem:S-lattice]; exit 1 if a bound fails."""
    p = parser(__doc__)
    p.add_argument("g", nargs="?", type=at_least(G_MIN), default=12)
    p.add_argument("first", nargs="?", type=at_least(0), default=0)
    p.add_argument("last", nargs="?", type=at_least(1), default=len(CASES))
    args = p.parse_args(argv)
    g, n, beta = args.g, math.floor(math.exp(args.g)), math.log10(2.0)
    print(f"G={g} N={n} Lambda={LAMBDA}", flush=True)
    clean = True
    for case in CASES[args.first : args.last]:
        total, twisted, pairs = one_step_sum(case, g, n, TWISTS, beta)
        length_x, length_y = (case.x[1] - case.x[0]) / DEN, (case.y[1] - case.y[0]) / DEN
        # main term c_0 |X| |K| W of Lemma S1.2 [SI:lem:S-lattice](i), |K| = |Y|/(p1^2 G), W = 1 - log p1/G
        main_term = INTENSITY * length_x * length_y / (case.p1**2 * g) * (1 - math.log(case.p1) / g)
        bound = min(main_error_bound(case.p1, g, length_x, d) for d in range(1, D_MAX))
        error = abs(total - main_term)
        clean &= error <= bound
        print(f"p1={case.p1:4d} m1={case.m1:4d} sg={case.sigma:+d} tau={case.tau:+d} "
              f"Y={case.y[0] / DEN}-{case.y[1] / DEN} X={case.x[0] / DEN}-{case.x[1] / DEN} pairs={pairs:8d} "
              f"S0={total:.6e} main={main_term:.6e} S0/main={total / main_term:.4f} "
              f"|S0-main|={error:.3e} bound={bound:.3e} ok={error <= bound}", flush=True)
        for h in TWISTS:
            value, big_d, theta = _best_twisted_bound(case, g, length_x, h, beta)
            clean &= twisted[h] <= value
            print(f"      h={h}: |S(h)|/S0={twisted[h] / total:.4f}  |S(h)|={twisted[h]:.3e} bound={value:.3e} "
                  f"(D={big_d}, theta={theta:.4f}) ok={twisted[h] <= value}  "
                  f"||h p1 beta||={_norm(h * case.p1 * beta):.4f}", flush=True)
    return exit_status(clean)


if __name__ == "__main__":
    sys.exit(main())
