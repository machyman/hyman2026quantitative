"""fig1_classification.py -- Supplement Figure S3 [SI:fig:classification]: the Diophantine
classification in one picture.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Supplement Figure S3 [SI:fig:classification] (Section S9 [SI:sec:S-figures]) and
    Definition S7.1 [SI:def:classification]: star discrepancy D*_N of {n alpha} for one alpha in each
    regime.  Bounded type: alpha = 1/phi, sup a_k = 1, rate Theta(log N/N) (Theorem S7.4 [SI:thm:main]).
    Generic: three uniform random alpha, rate O(log N (log log N)^(1+eps)/N) (Khintchine's metric
    theorem; Theorem 4.1 [thm:metric] context).  Trapping: alpha = log10 7, which plateaus at the
    convergent 431/510 (Proposition S7.6 [SI:thm:powers7]).

Method
    D*_N = 1/(2N) + max_i |y_(i) - (2i-1)/(2N)| over the sorted points (Niederreiter's formula;
    Kuipers-Niederreiter, Ch. 2).  Fractional parts by exact integer reduction: alpha ~ P/Q
    with Q = 10^50 and P = round(alpha 10^50) from a 60-digit value; r_n = (r_{n-1} + P) mod Q.  The
    result is validated against a float64 computation (maximum relative difference printed).

Usage
    python3 -I fig1_classification.py [STEM]     writes STEM.pdf and STEM.png, default
    fig_classification

Output
    fig_classification.pdf and fig_classification.png; on stdout the validation figure, the first and
    last value and the log-log slope of each curve, and the plateau gap at N = 10^6.

Runtime
    About 2 to 30 s, depending on the machine (26 values of N up to 10^6, five curves).

Dependencies
    Python 3.10+, NumPy, mpmath, Matplotlib; the package benford_rotations in code/.

Reproducibility
    Seed fixed: numpy.random.default_rng(seed=20260601) draws the three generic alpha.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.
    Drmota and Tichy (1997). Sequences, Discrepancies and Applications. Springer.
    Khinchin (1964). Continued Fractions. University of Chicago Press.

Notes
    The file name keeps an old figure number; the figure is Supplement
    Figure S3 [SI:fig:classification].
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
from mpmath import log10, mp, mpf, nint, sqrt

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.cli import exit_status, parser
from benford_rotations.discrepancy import star_discrepancy

__all__ = ["discrepancy_curve", "draw", "exact_orbit", "main"]

DIGITS = 60
SCALE = 10**50  # alpha is replaced by round(alpha 10^50)/10^50 and reduced exactly
SEED = 20260601
N_MAX = 10**6
N_VALUES = np.unique(np.round(np.logspace(2, 6, 26)).astype(int))
TRAP_DENOMINATOR = 510  # q_6 of log10 7: the plateau is near 1/510 (Proposition S7.6 [SI:thm:powers7])
AGREEMENT = 1e-4  # largest relative difference allowed between exact and float64 curves


def exact_orbit(alpha: mpf, n: int) -> np.ndarray:
    """{alpha}, {2 alpha}, ..., {n alpha} by exact reduction at 50 digits.

    Parameters
    ----------
    alpha : mpmath.mpf
        Rotation number in (0, 1).
    n : int
        Number of points, at least 1.

    Returns
    -------
    numpy.ndarray
        The points in double precision.

    Raises
    ------
    ValueError
        If ``alpha`` is outside (0, 1) or ``n`` is less than 1.

    Examples
    --------
    >>> [round(float(x), 4) for x in exact_orbit(mpf("0.4"), 3)]
    [0.4, 0.8, 0.2]
    >>> exact_orbit(mpf("1.4"), 3)
    Traceback (most recent call last):
        ...
    ValueError: need 0 < alpha < 1 and n >= 1
    """
    if not 0 < alpha < 1 or n < 1:
        raise ValueError("need 0 < alpha < 1 and n >= 1")
    # integers modulo 10^50: no rounding accumulates over the 10^6 steps
    step, r = int(nint(alpha * SCALE)), 0
    unit = 1.0 / float(SCALE)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        r += step
        if r >= SCALE:
            r -= SCALE
        out[i] = r * unit
    return out


def discrepancy_curve(points: np.ndarray, n_values: np.ndarray = N_VALUES) -> np.ndarray:
    """Star discrepancy of the first N points, for each N.

    Parameters
    ----------
    points : numpy.ndarray
        The orbit.
    n_values : numpy.ndarray of int, optional
        Values of N, at most ``len(points)``.

    Returns
    -------
    numpy.ndarray
        D*_N for each N.

    Raises
    ------
    ValueError
        If an N exceeds the number of points.

    Examples
    --------
    >>> discrepancy_curve(np.array([0.5, 0.25]), np.array([1, 2])).tolist()
    [0.5, 0.5]
    >>> discrepancy_curve(np.array([0.5]), np.array([2]))
    Traceback (most recent call last):
        ...
    ValueError: need N <= 1, got 2
    """
    if max(n_values) > len(points):
        raise ValueError(f"need N <= {len(points)}, got {max(n_values)}")
    return np.array([star_discrepancy(points[:n]) for n in n_values])


def _slope(curve: np.ndarray) -> float:
    return np.polyfit(np.log10(N_VALUES.astype(float)), np.log10(curve), 1)[0]


def draw(bounded: np.ndarray, generic: list[np.ndarray], trapped: np.ndarray, stem: str) -> None:
    """Draw Supplement Figure S3 [SI:fig:classification] and write stem.pdf and stem.png.

    Parameters
    ----------
    bounded, trapped : numpy.ndarray
        Curves for 1/phi and log10 7.
    generic : list of numpy.ndarray
        Curves for the random alpha.
    stem : str
        Output path without suffix.
    """
    blue, grey, red = "#1f77b4", "#6a6a6a", "#d62728"
    n = N_VALUES.astype(float)
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    ax.loglog(n, bounded, marker="o", ms=4.5, lw=1.9, color=blue, zorder=4)
    for i, curve in enumerate(generic):
        ax.loglog(n, curve, marker="^", ms=3.2, lw=1.0, color=grey, alpha=0.5 + 0.13 * i, zorder=3)
    ax.loglog(n, trapped, marker="s", ms=4.2, lw=1.9, color=red, zorder=5)
    # the plateau of the trapped orbit: D* >= 1/(2 q_6) while q_6 <= N <= q_7/2
    ax.axhline(1.0 / TRAP_DENOMINATOR, ls=":", lw=1.0, color=red, alpha=0.55, zorder=2)
    reference = np.array([1e2, 1e6])
    ax.loglog(reference, 0.6 / reference, ls="--", lw=1.0, color="gray", alpha=0.7, zorder=1)
    ax.text(1.6e2, 3.4e-4, "trapping base $7$:\ntrapped $\\Rightarrow$ plateaus",
            fontsize=9.5, color=red, ha="left", va="top")
    ax.annotate("Lebesgue-a.e. $\\alpha$:  rate $\\to 0$", xy=(6e5, bounded[-2]), xytext=(2.4e4, 1.4e-5),
                fontsize=9.5, color="#333333", ha="left",
                arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0, alpha=0.8))
    handles = [
        Line2D([0], [0], color=blue, marker="o", lw=1.9, ms=6,
               label=r"bounded type ($\sup_k a_k<\infty$): $D^*_N=O\!\left(\frac{\log N}{N}\right)$, "
                     "sharp along a subsequence (Niederreiter)"),
        Line2D([0], [0], color=grey, marker="^", lw=1.0, ms=6,
               label=r"generic (a.e. $\alpha$): "
                     r"$D^*_N=O\!\left(\frac{\log N\,(\log\log N)^{1+\varepsilon}}{N}\right)$ (Khintchine)"),
        Line2D([0], [0], color=red, marker="s", lw=1.9, ms=6,
               label=r"trapping base $7$ ($\alpha=\log_{10}7$): $D^*_N \geq 1/(2q_6)$ "
                     r"for $q_6 \leq N \leq q_7/2$"),
        Line2D([0], [0], color="gray", ls="--", lw=1.0, label=r"reference rate $C/N$"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8.8,
              framealpha=0.94, edgecolor="0.8", handlelength=2.4)
    ax.set_xlabel(r"$N$ (number of points)", fontsize=11)
    ax.set_ylabel(r"star discrepancy $D^*_N(\alpha)$", fontsize=11)
    ax.set_xlim(1e2, 1e6)
    ax.set_ylim(2e-6, 2e-1)
    ax.grid(True, which="both", ls="--", lw=0.3, alpha=0.45)
    ax.tick_params(labelsize=10)
    ax.set_title(r"The continued fraction of $\alpha$ controls the equidistribution rate of $\{n\alpha\}$",
                 fontsize=12.5, pad=10)
    fig.tight_layout()
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{stem}.png", bbox_inches="tight", dpi=170)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """Compute the five curves, print their slopes and write the figure."""
    p = parser(__doc__)
    p.add_argument("stem", nargs="?", default="fig_classification")
    args = p.parse_args(argv)
    mp.dps = DIGITS
    golden, seven = (sqrt(5) - 1) / 2, log10(mpf(7))
    draws = [float(a) for a in np.random.default_rng(seed=SEED).random(3)]
    print("Computing exact 50-digit star-discrepancy curves...")
    bounded = discrepancy_curve(exact_orbit(golden, N_MAX))
    generic = [discrepancy_curve(exact_orbit(mpf(a), N_MAX)) for a in draws]
    trapped = discrepancy_curve(exact_orbit(seven, N_MAX))
    # a second evaluation in plain double precision
    index = np.arange(1, N_MAX + 1, dtype=np.float64)
    worst = max(np.max(np.abs(curve - discrepancy_curve(np.mod(index * float(alpha), 1.0))) / curve)
                for curve, alpha in ((bounded, golden), (trapped, seven)))
    print(f"  validation: max relative diff (hp vs float64) = {worst:.2e}")
    print(f"  bounded-type 1/phi : {bounded[0]:.3e} -> {bounded[-1]:.3e}, slope {_slope(bounded):+.3f}")
    for i, (a, curve) in enumerate(zip(draws, generic, strict=True), start=1):
        print(f"  generic #{i} a={a:.6f}: {curve[0]:.3e} -> {curve[-1]:.3e}, slope {_slope(curve):+.3f}")
    print(f"  exceptional log10 7: {trapped[0]:.3e} -> {trapped[-1]:.3e}, slope {_slope(trapped):+.3f}")
    print(f"  peel-off gap at N=1e6: {trapped[-1] / bounded[-1]:.0f}x")
    draw(bounded, generic, trapped, args.stem)
    print(f"Saved {args.stem}.{{pdf,png}}")
    return exit_status(worst < AGREEMENT)


if __name__ == "__main__":
    sys.exit(main())
