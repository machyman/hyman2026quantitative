"""s3_quenched_logsampling.py -- quenched log-sampling test for a fixed base.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    The discussion of Theorem 5.4 [thm:no-tdlt] and Remark 5.5 [rem:no-clt-bounded-type]: for a fixed
    base the deviations have no temporal limit law.  The test asks whether sampling ln N uniformly
    restores a universal law; it does not (median |X| differs across alpha and from the annealed scale
    1/(3 pi) of digit 2).

Method
    For fixed alpha, sample N with ln N uniform on [ln 10^3, ln M] and record Delta_N(d)/ln N for
    d = 2 and 4.  Bases: log10 2, log10 3, 1/phi and four random alpha.  The exact floor-sum counts of
    s3_temporal_laws.py are used (that file is read and executed up to its sampling loop).

Usage
    python3 -I s3_quenched_logsampling.py [samples]     default 20000

Output
    For M = 10^9 and 10^18, one line per alpha with median |X|, q75/median and the median, for d = 2
    and d = 4.  Saved log: s3_quenched_logsampling_output.txt.

Runtime
    About 25 s.

Dependencies
    Python 3.10+, mpmath; the package benford_rotations in code/.

Reproducibility
    Seeds fixed: random.Random(99) for N, random.Random(1000 + i) for the random alpha.

References
    Dolgopyat and Sarig (2020). Quenched and annealed temporal limit theorems for
        circle rotations. Asterisque 415.
    Fruhwirth and Hauke (2024). On Birkhoff sums that satisfy no temporal
        distributional limit theorem for almost every irrational. Ann. Henri Lebesgue.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

from mpmath import mp, sqrt

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.cli import at_least, parser
from benford_rotations.floorsum import RotationCounter, order_quantile

__all__ = ["log_uniform_sample", "main"]

SEED = 99
N_MIN = 1e3  # ln N is uniform on [ln N_MIN, ln M]
EXPONENTS = (9, 18)


def log_uniform_sample(
    counter: RotationCounter, p: int, exponent: int, samples: int, rng: random.Random
) -> tuple[list[float], list[float]]:
    """Sample Delta_N(2)/ln N and Delta_N(4)/ln N with ln N uniform on [ln 1000, ln M].

    Parameters
    ----------
    counter : RotationCounter
        Exact counter.
    p : int
        Grid point of the fixed alpha.
    exponent : int
        log10 M, at least 4.
    samples : int
        Number of times N.
    rng : random.Random
        Seeded generator.

    Returns
    -------
    (list of float, list of float)
        The samples for the digits 2 and 4.

    Raises
    ------
    ValueError
        If ``exponent`` is less than 4.

    Examples
    --------
    >>> rc = RotationCounter()
    >>> two, four = log_uniform_sample(rc, rc.grid_log10(2), 9, 100, random.Random(1))
    >>> len(two) == len(four) == 100
    True
    >>> log_uniform_sample(rc, rc.grid_log10(2), 3, 100, random.Random(1))
    Traceback (most recent call last):
        ...
    ValueError: exponent must be at least 4, got 3
    """
    if exponent < 4:
        raise ValueError(f"exponent must be at least 4, got {exponent}")
    two, four = [], []
    for _ in range(samples):
        n = int(math.exp(rng.uniform(math.log(N_MIN), math.log(10**exponent))))
        delta, log_n = counter.digit_deviations(p, n), math.log(n)
        two.append(delta[1] / log_n)  # normalized by ln N, not by ln M
        four.append(delta[3] / log_n)
    return two, four


def main(argv: list[str] | None = None) -> int:
    """Print the medians for seven fixed values of alpha; see the header."""
    p = parser(__doc__)
    p.add_argument("samples", nargs="?", type=at_least(1), default=20000)
    args = p.parse_args(argv)
    mp.dps = 70
    counter, rng = RotationCounter(), random.Random(SEED)
    # a bounded-type and four random alpha beside two logarithms: Theorem 5.4 [thm:no-tdlt] is about
    # almost every alpha
    alphas = [("log10 2", counter.grid_log10(2)), ("log10 3", counter.grid_log10(3)),
              ("1/phi (bounded type)", counter.grid((sqrt(5) - 1) / 2))]
    alphas += [(f"random #{i}", random.Random(1000 + i).randrange(1, counter.Q)) for i in range(1, 5)]
    for e in EXPONENTS:
        print(f"M = 1e{e}: ln N uniform on [ln 1e3, ln M]; statistic Delta_N(2)/ln N and Delta_N(4)/ln N")
        for name, alpha in alphas:
            two, four = log_uniform_sample(counter, alpha, e, args.samples, rng)
            size2, size4 = [abs(x) for x in two], [abs(x) for x in four]
            median2 = order_quantile(size2, 0.5)
            print(f"   {name:22s} d=2 median|X| {median2:.4f} "
                  f"q75/med {order_quantile(size2, 0.75) / median2:.2f} "
                  f"median {order_quantile(two, 0.5):+.4f} | d=4 median|X| {order_quantile(size4, 0.5):.4f} "
                  f"median {order_quantile(four, 0.5):+.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
