#!/usr/bin/env python3
"""mc_marks.py -- Monte Carlo of the marked resonance process for uniform alpha (not a proof).

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Proposition 5.10 [prop:uniform-phases] and Supplement Theorem S1.1 [SI:thm:S-chain]: the prime
    resonances with their marks (log p/log N, xi_p, {p beta_1}, {p beta_2}, {p beta_3}) converge to a
    Poisson process with intensity 6/pi^2 times Lebesgue measure; the mean count is 12/(pi^2 delta) and
    the marks are uniform and independent of each other and of the resonances.

Method
    alpha = A/B with B = 10^260 and A uniform; continued fraction by exact integer Euclid; N = 10^100,
    delta = 0.1.  The prime resonant p are the convergent denominators q_k <= N with
    q_k |q_k alpha - p_k| <= 1/(delta ln N), q_k >= 2.  Marks {p beta} for beta = log10 2, log10 3,
    log10 7, from 400-digit values, by exact integer reduction mod 1.  xi uses the sign convention of
    Dolgopyat and Sarig, <<x>> = (-1)^m ((x)).  Reports the count, the mean marks, chi-square and
    Fourier statistics of the marks, joint characters, and pair factorial moments.

Usage
    python3 -I mc_marks.py [seed] [samples]     defaults 20261120 and 20000

Output
    The counts and mean marks, the chi-square and Fourier statistics for each endpoint, seven joint
    characters, three restricted samples, and seven pair moments with their predictions.  Saved log:
    mc_marks.log.

Runtime
    About 7 s.

Dependencies
    Python 3.10+, NumPy, mpmath; the package benford_rotations in code/.

Reproducibility
    Seed fixed: random.Random(20261120) by default.

References
    Dolgopyat and Sarig (2020). Quenched and annealed temporal limit theorems for
        circle rotations. Asterisque 415.

Notes
    A control, not a proof: the statements are proved in Supplement
    Section S1 [SI:sec:S-uniform-phases].  The chi-square excess of the marks against the uniform law at
    this finite N is explained by mc_marks_exactmean.py.
"""

from __future__ import annotations

import math
import random
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the folder that holds benford_rotations

from benford_rotations.cli import at_least, parser
from benford_rotations.continued import log10_scaled

__all__ = ["DELTA", "LOG_N", "N", "SEED", "endpoint_phase", "main", "pair_moment", "resonances"]

SEED = 20261120
N = 10**100
LOG_N = 100 * math.log(10)
DELTA = 0.1
THRESHOLD = 1 / (DELTA * LOG_N)
MODULUS = 10**260  # alpha = a/MODULUS: far finer than 1/N^2, so the convergents up to N are typical
SCALE = 10**400
BETA = {d: log10_scaled(d, SCALE) for d in (2, 3, 7)}
CHARACTERS = ((1, 1, 0), (1, -1, 0), (1, 0, 1), (0, 1, -1), (1, 1, 1), (2, -1, 1), (1, 2, -3))
PAIR_TWISTS = ((1, 1), (1, -1), (1, 2), (2, -1), (0, 1))
BINS = 20


def endpoint_phase(q: int, d: int) -> float:
    """{q log10 d} for d = 2, 3 or 7, from 400 decimals of log10 d.

    Parameters
    ----------
    q : int
        Denominator below about 10^380.
    d : int
        2, 3 or 7.

    Returns
    -------
    float
        The phase in [0, 1).

    Examples
    --------
    >>> round(endpoint_phase(10, 2), 4)
    0.0103
    >>> endpoint_phase(0, 3)
    0.0
    """
    return ((q * BETA[d]) % SCALE) / SCALE


def resonances(rng: random.Random) -> Iterator[tuple[int, float]]:
    """Prime resonances 2 <= q <= N of one uniform alpha, by the exact Euclidean algorithm.

    A reduced fraction p/q with q |q alpha - p| below 1/2 is a convergent (Legendre), so the
    convergent denominators contain every resonance.

    Parameters
    ----------
    rng : random.Random
        Seeded generator; one call draws one alpha.

    Yields
    ------
    (int, float)
        The denominator q and the mark xi = (-1)^p q ((q alpha)) log N, with the sign
        convention of Dolgopyat and Sarig.

    Examples
    --------
    >>> marks = [xi for _ in range(200) for _, xi in resonances(random.Random(_))]
    >>> all(abs(xi) <= 10 for xi in marks)          # |xi| <= 1/delta
    True
    >>> 1500 < len(marks) < 3500                     # the mean per alpha tends to 12/(pi^2 delta) = 12.2
    True
    """
    numerator = rng.randrange(1, MODULUS)
    a, b = MODULUS, numerator
    p0, q0, p1, q1 = 1, 0, 0, 1
    while b != 0:
        t = a // b
        a, b = b, a - t * b
        p0, q0, p1, q1 = p1, q1, t * p1 + p0, t * q1 + q0
        if q1 > N:
            return
        if q1 < 2:
            continue
        offset = q1 * numerator - p1 * MODULUS  # (q alpha - p) times MODULUS, exact
        size = q1 * abs(offset) / MODULUS  # q ||q alpha||
        if size <= THRESHOLD:
            sign = (1 if offset > 0 else -1) * (1 if p1 % 2 == 0 else -1)
            yield q1, sign * size * LOG_N


def pair_moment(
    f: np.ndarray, g: np.ndarray, sample: np.ndarray, samples: int
) -> tuple[complex, float]:
    """Mean over samples of the sum of f_i g_j over ordered pairs i != j, with its standard error.

    Parameters
    ----------
    f, g : numpy.ndarray of complex
        Values at the resonances.
    sample : numpy.ndarray of int
        Sample index of each resonance, in increasing order.
    samples : int
        Number of samples.

    Returns
    -------
    (complex, float)
        Mean and standard error.

    Raises
    ------
    ValueError
        If the arrays differ in length.

    Examples
    --------
    >>> one = np.ones(5, dtype=complex)
    >>> mean, _ = pair_moment(one, one, np.array([0, 0, 0, 1, 1]), 2)     # (3*2 + 2*1)/2
    >>> mean.real
    4.0
    >>> pair_moment(one, one[:2], np.array([0, 0, 0, 1, 1]), 2)
    Traceback (most recent call last):
        ...
    ValueError: f, g and sample must have the same length
    """
    if not len(f) == len(g) == len(sample):
        raise ValueError("f, g and sample must have the same length")
    start = np.searchsorted(sample, np.arange(samples))
    end = np.searchsorted(sample, np.arange(samples), side="right")
    values = np.empty(samples, dtype=complex)
    for s in range(samples):
        a, b = f[start[s] : end[s]], g[start[s] : end[s]]
        values[s] = a.sum() * b.sum() - (a * b).sum()  # all pairs minus the diagonal
    return complex(values.mean()), float(values.std()) / math.sqrt(samples)


def _character(h: int, v: np.ndarray) -> np.ndarray:
    return np.exp(2j * np.pi * h * v)


def main(argv: list[str] | None = None) -> int:
    """Print the counts, the marks and the pair moments; see the header."""
    p = parser(__doc__)
    p.add_argument("seed", nargs="?", type=at_least(0), default=SEED)
    p.add_argument("samples", nargs="?", type=at_least(1), default=20000)
    args = p.parse_args(argv)
    rng, samples = random.Random(args.seed), args.samples
    counts, rows = [], []
    for s in range(samples):
        found = list(resonances(rng))
        counts.append(len(found))
        rows += [(s, math.log(q) / LOG_N, xi, *(endpoint_phase(q, d) for d in (2, 3, 7))) for q, xi in found]
    count, data = np.array(counts), np.array(rows)
    sample, u, xi, phases = data[:, 0].astype(int), data[:, 1], data[:, 2], data[:, 3:]
    n = len(data)
    mean_limit = 12 / (math.pi**2 * DELTA)  # (6/pi^2)(2/delta), Proposition 5.10 [prop:uniform-phases]
    print(f"samples={samples}  resonances={n}  mean count={count.mean():.4f} "
          f"(Poisson prediction 12/(pi^2 delta)={mean_limit:.4f})  var={count.var():.4f}")
    print(f"mean u={u.mean():.4f} (0.5)  mean xi={xi.mean():.4f} (0)  mean |xi|={np.abs(xi).mean():.4f} "
          f"({1 / (2 * DELTA):.1f})  frac xi>0={np.mean(xi > 0):.4f}")
    for i, d in enumerate((2, 3, 7)):
        v = phases[:, i]
        observed = np.histogram(v, bins=BINS, range=(0, 1))[0]
        chi2 = ((observed - n / BINS) ** 2 / (n / BINS)).sum()
        fourier = " ".join(f"{abs(_character(h, v).mean()):.4f}" for h in (1, 2, 3, 4))
        print(f"marks log10 {d}: chi2(19 dof)={chi2:.1f}  |mean e(h v)| h=1..4: {fourier}"
              f"   (noise scale 1/sqrt(n)={1 / math.sqrt(n):.4f})")
    for h in CHARACTERS:
        joint = np.exp(2j * np.pi * (h[0] * phases[:, 0] + h[1] * phases[:, 1] + h[2] * phases[:, 2]))
        print(f"  joint character h={h}: |mean|={abs(joint.mean()):.4f}")
    # independence of the mark {q log10 2} from the position of the resonance
    v = phases[:, 0]
    for label, mask in (("xi>0", xi > 0), ("|xi|<2.5", np.abs(xi) < 2.5), ("u<0.5", u < 0.5)):
        print(f"  marks(log10 2) restricted to {label}: n={mask.sum()}  "
              f"|mean e(v)|={abs(_character(1, v[mask]).mean()):.4f}  frac v<0.3={np.mean(v[mask] < 0.3):.4f} (0.3)")
    square = mean_limit**2  # the second factorial moment of a Poisson count
    for h1, h2 in PAIR_TWISTS:
        moment, error = pair_moment(_character(h1, v), _character(h2, v), sample, samples)
        print(f"  pair factorial moment, twist (h1,h2)=({h1},{h2}): |mean|={abs(moment):.3f}  s.e.={error:.3f}"
              f"   (untwisted value ~ lambda^2 = {square:.1f})")
    arc1, arc2 = (v < 0.3).astype(complex), ((v >= 0.5) & (v < 0.9)).astype(complex)
    moment, error = pair_moment(arc1, arc2, sample, samples)
    print(f"  pair factorial moment with arcs I1=[0,0.3), I2=[0.5,0.9): {moment.real:.3f} +- {error:.3f}  "
          f"prediction lambda^2 |I1||I2| = {square * 0.3 * 0.4:.3f}")
    one = np.ones(n, dtype=complex)
    moment, error = pair_moment(one, one, sample, samples)
    print(f"  untwisted pair factorial moment: {moment.real:.3f} +- {error:.3f}  prediction lambda^2 = {square:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
