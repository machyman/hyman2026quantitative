#!/usr/bin/env python3
"""first_moment.py -- first moment of the marked prime resonances (Lemma S1.4 [SI:lem:S-first-moment]).

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Supplement Lemma S1.4 [SI:lem:S-first-moment] (first moment) and
    Proposition 5.10 [prop:uniform-phases]: the expected number of prime resonant 2 <= p <= N with log
    p/log N in U, xi_p in X and {p beta} in I equals (|X|/log N) sum_{p in N^U, {p beta} in I}
    phi(p)/p^2 (for delta log N > 2).

Method
    (1) The weighted Weyl statement sum_{p <= x, {p beta} in I} phi(p)/p^2 ~ |I| (6/pi^2) ln x, in
        float64 with a totient sieve up to 10^7: Lemma S1.4 [SI:lem:S-first-moment](i) (the constant)
        and (ii) (the twisted sums stay bounded).
    (2) An exact check of the measure identity at small N: the resonances are counted on the grid
        alpha = (j + 1/2)/M with exact integer arithmetic and compared with the formula.

Usage
    python3 -I first_moment.py

Output
    The differences sum phi(p)/p^2 - c_0 ln x, the ratios over p in (x/100, x] for three arcs and three
    beta, the twisted sums for h = 1, 2, 3, and the grid mean against the exact formula.  Saved log:
    first_moment.log.

Runtime
    About 10 s.

Dependencies
    Python 3.10+, NumPy; the package benford_rotations in code/.

Reproducibility
    Deterministic: no random input.

References
    Dolgopyat and Sarig (2020). Quenched and annealed temporal limit theorems for
        circle rotations. Asterisque 415.
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.

Notes
    A control, not a proof: the statements are proved in Supplement
    Section S1 [SI:sec:S-uniform-phases].
"""

from __future__ import annotations

import math
import sys
from fractions import Fraction
from math import gcd
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the folder that holds benford_rotations

from benford_rotations.cli import exit_status, parser

__all__ = ["grid_mean", "main", "totients", "window_mean"]

LIMIT = 10**7
INTENSITY = 6 / math.pi**2  # c_0, the intensity of the Poisson limit (Proposition 5.10 [prop:uniform-phases])
ARCS = ((0.0, 0.1), (0.3, 0.8), (0.95, 1.0))
GRID_N, GRID_POINTS = 60, 200_000
GRID_THRESHOLD = Fraction(1, 5)  # plays 1/(delta log N) < 1/2
GRID_TOLERANCE = 0.01


def totients(n: int) -> np.ndarray:
    """Euler's phi(0), ..., phi(n) by a sieve (phi(0) is set to 0).

    Parameters
    ----------
    n : int
        Limit, at least 1.

    Returns
    -------
    numpy.ndarray of int64
        The totients.

    Raises
    ------
    ValueError
        If ``n`` is less than 1.

    Examples
    --------
    >>> totients(10).tolist()
    [0, 1, 1, 2, 2, 4, 2, 6, 4, 6, 4]
    >>> totients(0)
    Traceback (most recent call last):
        ...
    ValueError: n must be at least 1, got 0
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    phi = np.arange(n + 1, dtype=np.int64)
    for p in range(2, n + 1):
        if phi[p] == p:  # p is prime: no smaller prime has changed it
            phi[p::p] -= phi[p::p] // p
    return phi


def window_mean(n: int, threshold: Fraction, phi: np.ndarray) -> Fraction:
    """Exact mean number of prime resonances 2 <= q <= n: sum of 2 phi(q) threshold/q^2.

    Parameters
    ----------
    n : int
        Largest denominator.
    threshold : fractions.Fraction
        q ||q alpha|| <= threshold, below 1/2.
    phi : numpy.ndarray
        Totients up to n.

    Returns
    -------
    fractions.Fraction
        The mean for alpha uniform on (0, 1).

    Raises
    ------
    ValueError
        If ``threshold`` is not in (0, 1/2).

    Examples
    --------
    >>> window_mean(3, Fraction(1, 5), totients(3))
    Fraction(17, 90)
    >>> window_mean(3, Fraction(1, 2), totients(3))
    Traceback (most recent call last):
        ...
    ValueError: threshold must lie in (0, 1/2), got 1/2
    """
    if not 0 < threshold < Fraction(1, 2):
        raise ValueError(f"threshold must lie in (0, 1/2), got {threshold}")
    return sum(Fraction(2 * int(phi[q]), q * q) * threshold for q in range(2, n + 1))


def grid_mean(n: int, points: int, inverse_threshold: int) -> float:
    """Mean number of resonances over the grid alpha = (j + 1/2)/points, in integer arithmetic.

    Parameters
    ----------
    n : int
        Largest denominator q.
    points : int
        Number of grid points.
    inverse_threshold : int
        1/threshold: a resonance has q ||q alpha|| <= 1/inverse_threshold with p, q coprime.

    Returns
    -------
    float
        The mean count.

    Examples
    --------
    >>> abs(grid_mean(3, 20000, 5) - 17 / 90) < 1e-3
    True
    >>> grid_mean(1, 100, 5)
    0.0
    """
    numerators = 2 * np.arange(points, dtype=np.int64) + 1  # alpha = numerator/modulus
    modulus = 2 * points
    total = 0
    for q in range(2, n + 1):
        r = (numerators * q) % modulus
        signed = np.where(r <= points, r, r - modulus)  # modulus times ((q alpha))
        hit = np.abs(signed) * q * inverse_threshold <= modulus
        nearest = (numerators[hit] * q - signed[hit]) // modulus
        total += sum(gcd(int(m), q) == 1 for m in nearest)
    return total / points


def main(argv: list[str] | None = None) -> int:
    """Print the weighted sums, the arcs, the twists and the exact check; exit 1 if it fails."""
    parser(__doc__).parse_args(argv)
    phi = totients(LIMIT)
    p = np.arange(1, LIMIT + 1, dtype=np.float64)
    weight = phi[1:] / p**2
    total = np.cumsum(weight)
    print("sum phi(p)/p^2, p<=x, minus c0 ln x:")
    for x in (10**3, 10**4, 10**5, 10**6, 10**7):
        # Lemma S1.4 [SI:lem:S-first-moment](i): the difference stays bounded
        main_term = INTENSITY * math.log(x)
        print(f"  x={x:>9d}: sum={total[x - 1]:.6f}  c0 ln x={main_term:.6f}  diff={total[x - 1] - main_term:.6f}")
    for d in (2, 3, 7):
        phase = np.mod(p * math.log10(d), 1.0)
        for a, b in ARCS:
            inside = np.cumsum(weight * ((phase >= a) & (phase < b)))
            row = "  ".join(
                f"x=1e{k}: {(inside[top] - inside[low]) / (total[top] - total[low]):.5f}"
                for k, top, low in ((k, 10**k - 1, 10 ** (k - 2) - 1) for k in (3, 5, 7)))
            print(f"beta=log10 {d} I=[{a},{b}) |I|={b - a:.2f}  ratio over p in (x/100, x]: {row}")
        for h in (1, 2, 3):
            # Lemma S1.4 [SI:lem:S-first-moment](ii): bounded
            twisted = np.abs(np.cumsum(weight * np.exp(2j * np.pi * h * phase)))
            print(f"   beta=log10 {d} h={h}: |sum_(p<=x) phi(p) e(h p beta)/p^2| at x=1e3,1e5,1e7: "
                  f"{twisted[10**3 - 1]:.4f} {twisted[10**5 - 1]:.4f} {twisted[10**7 - 1]:.4f}  "
                  "(bounded; ln x = 6.9, 11.5, 16.1)")
    counted = grid_mean(GRID_N, GRID_POINTS, GRID_THRESHOLD.denominator)
    exact = float(window_mean(GRID_N, GRID_THRESHOLD, phi))
    print(f"grid mean #resonant (N={GRID_N}, threshold 1/5, grid {GRID_POINTS}): {counted:.6f}   "
          f"exact formula sum 2 phi(q) thr/q^2 = {exact:.6f}")
    return exit_status(abs(counted - exact) < GRID_TOLERANCE)


if __name__ == "__main__":
    sys.exit(main())
