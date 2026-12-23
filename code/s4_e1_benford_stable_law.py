"""s4_e1_benford_stable_law.py -- the joint annealed law of the nine digit deviations.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Theorem 5.6 [thm:annealed] (the joint symmetric 1-stable law, eq. (joint-law)) and
    Lemma 5.8 [lem:amplitude].  Part 1 gives the scales rho_d of Table 1 [tab:annealed] (E|A| = 1/12,
    1/18 and 0.051344 for digit 4).  Part 2 gives the quartiles 0.074, 0.133, 0.290 of the limit law of
    N MAD(N)/log M, and part 3 the simulation values 0.078, 0.132, 0.275 at M = 10^18, both quoted in
    the evidence paragraph after Theorem 5.6 [thm:annealed].

Method
    With r random (with a density) and N uniform on {1..M}, (Delta_N(1), ..., Delta_N(9))/ln M
    converges to a symmetric 1-stable vector X whose projections have scale (6/pi) E|<t, A>|, where
      A_d = Theta(theta - u_d) - Theta(-u_d) - Theta(theta - u_{d+1}) + Theta(-u_{d+1}),
    Theta(y) = ({y}^2 - {y} + 1/6)/2, theta uniform, u_d = q log10 d mod 1 with the rational relations
    among log10 2, log10 3, log10 5 = 1 - log10 2 and log10 7 kept.
    Part 1. E|A_d| by midpoint quadrature at two resolutions; rho_d = (6/pi) E|A_d|.
    Part 2. X by the LePage series X = sum_k Gamma_k^{-1} eps_k W_k, W = (12/pi^2) A (K = 400 terms;
            scale (pi/2) E|<t, W>| = (6/pi) E|<t, A>|), and the law of (1/9) sum_d |X_d|.
    Part 3. Direct annealed simulation of N MAD(N)/ln M at M = 10^12 and 10^18 with the exact floor
            sums of benford_rotations.floorsum.

Usage
    python3 -I s4_e1_benford_stable_law.py [series_samples] [direct_samples]     defaults 20000, 20000

Output
    Part 1: E|A_d| and rho_d for digits 1, 9, 4, 2 with the references 1/12 and 1/18.  Part 2: the
    median of |X_d| for each digit and the quantiles of the MAD limit.  Part 3: the quantiles of the
    direct simulation.  Saved log: s4_e1_benford_stable_law_output.txt.

Runtime
    About 20 s.

Dependencies
    Python 3.10+, NumPy, mpmath; the package benford_rotations in code/.

Reproducibility
    Seeds fixed: numpy default_rng(20261112) for part 2, random.Random(5) for part 3.

References
    Dolgopyat and Sarig (2020). Quenched and annealed temporal limit theorems for
        circle rotations. Asterisque 415.
    LePage, Woodroofe and Zinn (1981). Convergence to a stable distribution via
        order statistics. Ann. Probab. 9, 624-632.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.amplitude import digit_amplitude, digit_phases
from benford_rotations.cli import at_least, parser
from benford_rotations.floorsum import RotationCounter

__all__ = ["direct_mad", "lepage_vector", "main", "mean_abs_amplitude"]

SERIES_SEED, DIRECT_SEED = 20261112, 5
SERIES_TERMS = 400  # the omitted tail of the LePage series is of order 1/sqrt(400) per sample
QUADRATURE = ((1, 4000), (9, 4000), (4, 4000), (2, 600))  # (digit, midpoints per axis)
LEVELS = (0.25, 0.5, 0.75, 0.9)


def mean_abs_amplitude(digit: int, n: int) -> float:
    """E|A_d| by the midpoint rule on n points per axis.

    Digits 1, 4 and 9 have one free phase; for the others the two endpoint phases are independent
    and the value is that of digit 2.

    Parameters
    ----------
    digit : int
        Digit 1..9.
    n : int
        Midpoints per axis.

    Returns
    -------
    float
        The quadrature value.

    Raises
    ------
    ValueError
        If ``digit`` is outside 1..9 or n < 1.

    Examples
    --------
    >>> round(mean_abs_amplitude(1, 400), 5), round(mean_abs_amplitude(4, 400), 4)
    (0.08333, 0.0513)
    >>> mean_abs_amplitude(0, 10)
    Traceback (most recent call last):
        ...
    ValueError: need digit in 1..9 and n >= 1, got digit = 0, n = 10
    """
    if not 1 <= digit <= 9 or n < 1:
        raise ValueError(f"need digit in 1..9 and n >= 1, got digit = {digit}, n = {n}")
    grid = (np.arange(n) + 0.5) / n
    theta_axis, u = grid[:, None], grid[None, :]
    # digit 4: phases (2s, -s), Supplement Section S3.9 [SI:ab-sec:const]
    ends = {1: (0 * u, u), 9: (u, 0 * u), 4: (2 * u, -u)}
    if digit in ends:
        return float(np.mean(np.abs(digit_amplitude(theta_axis, *ends[digit]))))
    total = 0.0
    for u1 in grid:  # third axis one slice at a time, to keep memory at n^2
        total += float(np.mean(np.abs(digit_amplitude(theta_axis, u1, u))))
    return total / n


def lepage_vector(rng: np.random.Generator, terms: int = SERIES_TERMS) -> np.ndarray:
    """One draw of the limit vector (X_1, ..., X_9) of Theorem 5.6 [thm:annealed].

    Parameters
    ----------
    rng : numpy.random.Generator
        Seeded generator.
    terms : int, optional
        Terms kept of the LePage series.

    Returns
    -------
    numpy.ndarray
        The nine components.

    Examples
    --------
    >>> x = lepage_vector(np.random.default_rng(1))
    >>> x.shape
    (9,)
    >>> bool(abs(x.sum()) < 1e-10)       # the nine deviations sum to zero
    True
    """
    arrival = np.cumsum(rng.exponential(size=terms))  # Gamma_k, arrival times of a Poisson process
    sign = rng.choice([-1.0, 1.0], size=terms)
    s, t, w, th = (rng.random(terms) for _ in range(4))
    phase = digit_phases(s, t, w)
    amplitude = np.stack([digit_amplitude(th, phase[i], phase[i + 1]) for i in range(9)], axis=1)
    # X = sum_k sign_k W_k / Gamma_k with W = (12/pi^2) A: a symmetric 1-stable vector
    return (sign / arrival) @ ((12 / math.pi**2) * amplitude)


def direct_mad(counter: RotationCounter, exponent: int, samples: int, rng: random.Random) -> np.ndarray:
    """Sample N MAD(N)/ln M from exact counts, alpha uniform and N uniform on {1..M}.

    Parameters
    ----------
    counter : RotationCounter
        Exact counter.
    exponent : int
        log10 M.
    samples : int
        Number of pairs.
    rng : random.Random
        Seeded generator.

    Returns
    -------
    numpy.ndarray
        The sample.

    Examples
    --------
    >>> v = direct_mad(RotationCounter(), 6, 50, random.Random(1))
    >>> v.shape, bool(v.min() > 0)
    ((50,), True)
    """
    log_m = math.log(10**exponent)
    out = []
    for _ in range(samples):
        p = rng.randrange(1, counter.Q)
        n = rng.randrange(1, 10**exponent + 1)
        out.append(sum(abs(x) for x in counter.digit_deviations(p, n)) / 9 / log_m)
    return np.array(out)


def _quantiles(values: np.ndarray) -> str:
    return "quantiles 25/50/75/90% = " + ", ".join(f"{np.quantile(values, q):.4f}" for q in LEVELS)


def main(argv: list[str] | None = None) -> int:
    """Print the quadrature, the LePage model and the direct simulation; see the header."""
    p = parser(__doc__)
    p.add_argument("series_samples", nargs="?", type=at_least(1), default=20000)
    p.add_argument("direct_samples", nargs="?", type=at_least(1), default=20000)
    args = p.parse_args(argv)

    print("Part 1: rho_d = (6/pi) E|A_d| (midpoint quadrature, two resolutions)")
    for d, n in QUADRATURE:
        coarse, fine = mean_abs_amplitude(d, n // 2), mean_abs_amplitude(d, n)
        print(f"  digit {d}: E|A| = {coarse:.6f} (n={n // 2}), {fine:.6f} (n={n});  "
              f"rho = {6 / math.pi * fine:.6f}")
    print(f"  references: 1/12 = {1 / 12:.6f} -> 1/(2 pi) = {1 / (2 * math.pi):.6f};  "
          f"1/18 = {1 / 18:.6f} -> 1/(3 pi) = {1 / (3 * math.pi):.6f}")

    rng = np.random.default_rng(SERIES_SEED)
    x = np.array([lepage_vector(rng) for _ in range(args.series_samples)])
    print(f"\nPart 2: LePage model (K = {SERIES_TERMS} terms per sample)")
    for d in range(9):
        print(f"  digit {d + 1}: median|X_d| = {np.median(np.abs(x[:, d])):.4f}")
    # (1/9) sum_d |X_d| is the limit of N MAD(N)/ln M
    print(f"  MAD* = (1/9) sum |X_d|: {_quantiles(np.mean(np.abs(x), axis=1))}")

    print("\nPart 3: direct annealed N MAD(N)/ln M (r with a density, N uniform)")
    counter, draws = RotationCounter(), random.Random(DIRECT_SEED)
    for e in (12, 18):
        print(f"  M = 1e{e}: {_quantiles(direct_mad(counter, e, args.direct_samples, draws))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
