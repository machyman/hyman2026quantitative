"""s3_cauchy_scale_prediction.py -- annealed Cauchy scales predicted by the resonance heuristic.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Theorem 5.6 [thm:annealed] and Table 1 [tab:annealed] (the row rho_d: 0.1592, 0.1061, 0.0981),
    Corollary 5.7 [cor:onestart] (scale 1/(2 pi) from x = 0) and Lemma 5.8 [lem:amplitude].  The script
    is the Monte Carlo prediction that preceded the proofs.

Method
    Resonance heuristic (after Dolgopyat and Sarig 2020): near a resonance q (||q alpha|| small) the
    Birkhoff sum of f picks up (1/(q delta)) A(theta), with theta the resonance phase (uniform), and the
    scale of the limiting symmetric Cauchy law of S_N/ln N is rho = (6/pi) E|A|.  With
    Theta(y) = sum_{j != 0} e(j y)/(4 pi^2 j^2) = ({y}^2 - {y} + 1/6)/2:
      sawtooth, start x:  A = Theta(qx + theta) - Theta(qx);
      digit d (x = 0):    A = Theta(theta - u1) - Theta(-u1) - Theta(theta - u2) + Theta(-u2),
                          u1 = q log10 d, u2 = q log10(d+1) (mod 1), with their rational relations kept.
    Monte Carlo over theta and the q-phases, 2,000,000 samples per case.

Usage
    python3 -I s3_cauchy_scale_prediction.py [samples]     default 2000000 draws per scale

Output
    rho for the sawtooth (x = 0, generic x, and the centred value of Dolgopyat and Sarig), for the nine
    digits and for the centred digit statistics.  Saved log: s3_cauchy_scale_prediction_output.txt.

Runtime
    About 30 s.

Dependencies
    Python 3.10+ (standard library only); the package benford_rotations in code/.

Reproducibility
    Seed fixed: random.Random(7).

References
    Dolgopyat and Sarig (2020). Quenched and annealed temporal limit theorems for
        circle rotations. Asterisque 415.
"""

from __future__ import annotations

import math
import random
import sys
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.cli import at_least, parser

__all__ = ["cauchy_scale", "digit_term", "main", "theta"]

SEED = 7
SAMPLES = 2_000_000
RHO_FACTOR = 6 / math.pi  # rho = (6/pi) E|A|, Theorem 5.6 [thm:annealed]


def theta(y: float) -> float:
    """Theta(y) = ({y}^2 - {y} + 1/6)/2 for one float (Dolgopyat and Sarig 2020, (2.4)).

    A scalar version of ``benford_rotations.amplitude.theta``: this program draws one sample at a
    time, where a NumPy call per draw would be ten times slower.

    Parameters
    ----------
    y : float
        Real argument.

    Returns
    -------
    float
        Theta(y).

    Examples
    --------
    >>> abs(theta(0.0) - 1 / 12) < 1e-15
    True
    >>> round(theta(1.5), 6)
    -0.041667
    """
    f = y % 1
    return (f**2 - f + 1 / 6) / 2


def cauchy_scale(draw: Callable[[], float], samples: int = SAMPLES) -> float:
    """Monte Carlo value of (6/pi) E|A|.

    Parameters
    ----------
    draw : callable
        Returns one draw of the amplitude A.
    samples : int, optional
        Number of draws.

    Returns
    -------
    float
        The estimate.

    Raises
    ------
    ValueError
        If ``samples`` is less than 1.

    Examples
    --------
    >>> round(cauchy_scale(lambda: math.pi / 6, 10), 6)
    1.0
    >>> cauchy_scale(lambda: 1.0, 0)
    Traceback (most recent call last):
        ...
    ValueError: samples must be at least 1, got 0
    """
    if samples < 1:
        raise ValueError(f"samples must be at least 1, got {samples}")
    return RHO_FACTOR * sum(abs(draw()) for _ in range(samples)) / samples


def digit_term(d: int, rng: random.Random, centred: bool = False) -> Callable[[], float]:
    """Sampler of the amplitude of the digit-d interval.

    Parameters
    ----------
    d : int
        Digit 1..9.
    rng : random.Random
        Seeded generator.
    centred : bool, optional
        Drop the terms Theta(-u): the statistic centred by its average over n <= N.

    Returns
    -------
    callable
        Returns one draw of A.

    Raises
    ------
    ValueError
        If ``d`` is outside 1..9.

    Examples
    --------
    >>> draw = digit_term(1, random.Random(1))
    >>> abs(draw()) <= 1 / 4
    True
    >>> digit_term(10, random.Random(1))
    Traceback (most recent call last):
        ...
    ValueError: digit must lie in 1..9, got 10
    """
    if not 1 <= d <= 9:
        raise ValueError(f"digit must lie in 1..9, got {d}")

    def draw() -> float:
        # phases of log10 2, 3, 7; those of 4, 5, 6, 8, 9 follow from the integer relations
        s, t, w = rng.random(), rng.random(), rng.random()
        phase = (0.0, s, t, 2 * s, -s, s + t, w, 3 * s, 2 * t, 0.0)
        th = rng.random()
        u1, u2 = phase[d - 1], phase[d]
        if centred:
            return theta(th - u1) - theta(th - u2)
        return theta(th - u1) - theta(-u1) - theta(th - u2) + theta(-u2)

    return draw


def main(argv: list[str] | None = None) -> int:
    """Print the predicted scales; see the header."""
    p = parser(__doc__)
    p.add_argument("samples", nargs="?", type=at_least(1), default=SAMPLES)
    args = p.parse_args(argv)
    rng = random.Random(SEED)

    def scale(draw: Callable[[], float]) -> float:
        return round(cauchy_scale(draw, args.samples), 4)

    def generic_start() -> float:
        th, u = rng.random(), rng.random()
        return theta(u + th) - theta(u)

    print("sawtooth, x = 0       :", scale(lambda: theta(rng.random()) - theta(0)),
          " exact 1/(2 pi) =", round(1 / (2 * math.pi), 4))
    print("sawtooth, generic x   :", scale(generic_start), " (uncentred)")
    print("sawtooth, DS centred  :", round(1 / (3 * math.pi * math.sqrt(3)), 4), " (Dolgopyat-Sarig rho_2)")
    for d in range(1, 10):
        print(f"digit {d}               :", scale(digit_term(d, rng)))
    print("centred digit statistic (subtract the average over n <= N, as in Dolgopyat-Sarig):")
    for d in range(1, 10):
        print(f"digit {d} (centred)      :", scale(digit_term(d, rng, centred=True)))
    print("check: centred sawtooth A = Theta(u + theta), E|Theta| = 1/(18 sqrt 3):",
          scale(lambda: theta(rng.random())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
