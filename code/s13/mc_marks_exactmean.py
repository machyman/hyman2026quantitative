#!/usr/bin/env python3
"""mc_marks_exactmean.py -- the marks of mc_marks.py against the exact finite-N first moment.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Supplement Lemma S1.4 [SI:lem:S-first-moment] (first moment): E #{resonant p : {p beta} in bin} =
    (2/(delta ln N)) sum_{2 <= p <= N, {p beta} in bin} phi(p)/p^2.  This explains the chi-square excess
    of the marks against the uniform law at finite N (Proposition 5.10 [prop:uniform-phases] is a limit
    statement).

Method
    The same resonances as mc_marks.py (same seed).  The sum is computed for p <= 10^7 in float64; the
    range 10^7 < p <= N is replaced by its uniform limit (6/pi^2) ln(N/10^7) |bin|, with error
    O(10^-7 log).  Negative control: the rational phase beta = 1/4 must not give uniform marks; the
    exact measure predicts the class weights 1/6, 1/3, 1/6, 1/3 asymptotically.

Usage
    python3 -I mc_marks_exactmean.py

Output
    For beta = log10 2, 3, 7: chi-square against the exact measure and against the uniform law, and the
    h = 1, 2 Fourier sums against their exact predictions; then the beta = 1/4 control.  Saved log:
    mc_marks_exactmean.log.

Runtime
    About 10 s.

Dependencies
    Python 3.10+, NumPy, mpmath; first_moment.py and mc_marks.py in the same folder; the package
    benford_rotations in code/.

Reproducibility
    Seed fixed: random.Random(20261120), the seed of mc_marks.py.

References
    Dolgopyat and Sarig (2020). Quenched and annealed temporal limit theorems for
        circle rotations. Asterisque 415.

Notes
    A control, not a proof: the statements are proved in Supplement
    Section S1 [SI:sec:S-uniform-phases].
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the folder that holds benford_rotations
sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.cli import parser
from first_moment import INTENSITY, totients
from mc_marks import DELTA, LOG_N, SEED, N, endpoint_phase, resonances

__all__ = ["chi_square", "main"]

SAMPLES = 20_000
SIEVE = 10**7  # exact weights phi(p)/p^2 up to here, the uniform limit beyond
BINS = 20


def chi_square(observed: np.ndarray, expected: np.ndarray | float) -> float:
    """Pearson's statistic sum (observed - expected)^2/expected.

    Parameters
    ----------
    observed : numpy.ndarray
        Counts.
    expected : numpy.ndarray or float
        Expected counts, positive.

    Returns
    -------
    float
        The statistic.

    Raises
    ------
    ValueError
        If an expected count is not positive.

    Examples
    --------
    >>> chi_square(np.array([8, 12]), 10.0)
    0.8
    >>> chi_square(np.array([8, 12]), 0.0)
    Traceback (most recent call last):
        ...
    ValueError: expected counts must be positive
    """
    if np.min(expected) <= 0:
        raise ValueError("expected counts must be positive")
    return float(((observed - expected) ** 2 / expected).sum())


def main(argv: list[str] | None = None) -> int:
    """Print the comparison for the three endpoints and the rational control; see the header."""
    parser(__doc__).parse_args(argv)
    rng = random.Random(SEED)  # the alpha of mc_marks.py
    denominators = [q for _ in range(SAMPLES) for q, _ in resonances(rng)]
    n = len(denominators)
    p = np.arange(2, SIEVE + 1, dtype=np.float64)
    weight = totients(SIEVE)[2:] / p**2
    per_sample = 2 / (DELTA * LOG_N)
    tail = INTENSITY * math.log(N / SIEVE)  # sum of phi(p)/p^2 over SIEVE < p <= N, up to O(1/SIEVE)
    for d in (2, 3, 7):
        marks = np.array([endpoint_phase(q, d) for q in denominators])
        phase = np.mod(p * math.log10(d), 1.0)
        exact = np.histogram(phase, bins=BINS, range=(0, 1), weights=weight)[0]
        expected = SAMPLES * per_sample * (exact + tail / BINS)
        observed = np.histogram(marks, bins=BINS, range=(0, 1))[0]
        print(f"beta=log10 {d}: n={n} expected total={expected.sum():.1f}  "
              f"chi2 vs exact finite-N measure={chi_square(observed, expected):.1f}  "
              f"chi2 vs uniform={chi_square(observed, n / BINS):.1f}  ({BINS} bins)")
        for h in (1, 2):
            # Lemma S1.4 [SI:lem:S-first-moment](ii)
            predicted = per_sample * np.sum(weight * np.exp(2j * np.pi * h * phase))
            found = np.exp(2j * np.pi * h * marks).sum() / SAMPLES
            print(f"    h={h}: per-sample sum of e(h v): observed {found.real:+.4f}{found.imag:+.4f}i   "
                  f"exact prediction {predicted.real:+.4f}{predicted.imag:+.4f}i   "
                  f"(s.e. about {math.sqrt(n / SAMPLES / 2 / SAMPLES):.4f} per component)")
    # negative control, beta = 1/4: the residues of p mod 4 carry weights 1/6, 1/3, 1/6, 1/3, not 1/4
    observed = np.bincount([q % 4 for q in denominators], minlength=4)
    residue = np.arange(2, SIEVE + 1) % 4
    exact = np.array([weight[residue == r].sum() for r in range(4)])
    expected = SAMPLES * per_sample * (exact + np.array([1 / 6, 1 / 3, 1 / 6, 1 / 3]) * tail)
    print("negative control beta=1/4: observed class counts", observed.tolist(), " exact-measure prediction",
          [round(float(x), 1) for x in expected],
          f" chi2 vs prediction={chi_square(observed, expected):.1f}  "
          f"chi2 vs uniform={chi_square(observed, n / 4):.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
