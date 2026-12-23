"""hypA_scale_check.py -- scale check that ruled out Hypothesis (A) (historical; not used by v2_5_7).

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    None in v2_5_7.  Hypothesis (A), a coupling of Delta_N(d) with a Brownian motion, was withdrawn
    (rulings R6 and R11).  The check is consistent with Proposition 5.1 [prop:fluct-upper] (the
    deviations are logarithmic in size, not diffusive).

Method
    Hypothesis (A) coupled Delta_N(d) = #{n <= N : {n alpha} in I_d} - N p_d to a Brownian motion with
    variance p_d(1 - p_d) per step, up to o(sqrt N).  For Lebesgue-almost every alpha the discrepancy
    bound N D_N = O((log N)^3) (Erdos-Turan plus Borel-Cantelli) forces Delta_N(d)/sqrt N -> 0, which no
    such coupling allows.  The script shows the two scales: Delta_N for random alpha (rotation)
    against Delta_N for i.i.d. uniform points.  {n alpha} is formed in float64 by subtracting the
    integer part, with error below 1e-9 for N <= 1e6.

Usage
    python3 -I hypA_scale_check.py [N] [seed]     defaults 1000000 and 20261112

Output
    A table: for five random alpha and three i.i.d. samples, max |Delta| and |Delta_N|/sqrt N at
    N = 10^2, ..., 10^6; then (log N)^3 and sqrt N.  Saved log: hypA_scale_check_output.txt.

Runtime
    Under 1 s.

Dependencies
    Python 3.10+, NumPy; the package benford_rotations in code/.

Reproducibility
    Seed fixed: numpy default_rng(seed), 20261112 by default.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.
    Dolgopyat and Sarig (2020). Quenched and annealed temporal limit theorems for
        circle rotations. Asterisque 415.

Notes
    Kept as the record of the check that led to the withdrawal.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.cli import at_least, parser

__all__ = ["counting_deviation", "main"]

SEED = 20261112
P1 = np.log10(2.0)  # Benford probability of digit 1, I_1 = [0, log10 2)
ROTATIONS, IID_SAMPLES = 5, 3


def counting_deviation(points: np.ndarray) -> np.ndarray:
    """Delta_n = #{k <= n : x_k < log10 2} - n log10 2 for n = 1..N.

    Parameters
    ----------
    points : numpy.ndarray
        Points x_1, ..., x_N in [0, 1).

    Returns
    -------
    numpy.ndarray
        The N running deviations.

    Raises
    ------
    ValueError
        If there are no points.

    Examples
    --------
    >>> [round(float(x), 5) for x in counting_deviation(np.array([0.1, 0.9]))]
    [0.69897, 0.39794]
    >>> counting_deviation(np.array([]))
    Traceback (most recent call last):
        ...
    ValueError: need at least one point
    """
    if len(points) == 0:
        raise ValueError("need at least one point")
    return np.cumsum((points < P1).astype(np.float64) - P1)


def main(argv: list[str] | None = None) -> int:
    """Print |Delta_n|/sqrt(n) for rotations and for i.i.d. points; see the header."""
    p = parser(__doc__)
    p.add_argument("n", nargs="?", type=at_least(100), default=1_000_000)
    p.add_argument("seed", nargs="?", type=at_least(0), default=SEED)
    args = p.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    index = np.arange(1, args.n + 1, dtype=np.float64)
    checkpoints = [10**k for k in range(2, len(str(args.n)))]
    print(f"N = {args.n}, seed = {args.seed}, digit d = 1, p_1 = {P1:.6f}, sigma_1 = {np.sqrt(P1 * (1 - P1)):.4f}")
    print("source          max_{N'<=N} |Delta|   |Delta_N|/sqrt(N) at checkpoints "
          + " ".join(f"1e{len(str(c)) - 1}" for c in checkpoints))

    def row(points: np.ndarray) -> str:
        delta = counting_deviation(points)
        ratios = " ".join(f"{abs(delta[c - 1]) / np.sqrt(c):6.4f}" for c in checkpoints)
        return f"{np.max(np.abs(delta)):10.2f}          {ratios}"

    for _ in range(ROTATIONS):
        alpha = rng.random()
        x = index * alpha
        print(f"rotation a={alpha:.6f}  {row(x - np.floor(x))}")
    for k in range(IID_SAMPLES):  # independent points: deviations of order sqrt N
        print(f"i.i.d. sample {k}    {row(rng.random(args.n))}")
    # the two scales that separate Proposition 5.1 [prop:fluct-upper] from a Brownian coupling
    print(f"(log N)^3 at N = {args.n}: {np.log(args.n) ** 3:.1f};  sqrt(N) = {np.sqrt(args.n):.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
