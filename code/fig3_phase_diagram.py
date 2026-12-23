"""fig3_phase_diagram.py -- Supplement Figure S5 [SI:fig:phase-diagram]: phase diagram of the Ostrowski
discrepancy bound.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Supplement Figure S5 [SI:fig:phase-diagram] and Proposition S7.11 [SI:prop:ostrowski-bound]
    (Ostrowski-type bound) across the bounded-type regime.

Method
    Heat map with x = log10 M, y = log10 N and colour log10 of the bound
        D_N <= Dbar(N) = (M+3)(K(N)+1)/N,   K(N) = 1 + floor(log N/log phi),
    which bounds D_N and hence MAD(N) (Lemma 2.3 [lem:mad-disc]).  Since q_K >= phi^(K-1), K(N) is at
    least the index K of Proposition S7.11 [SI:prop:ostrowski-bound].  Where Dbar(N) >= 1 the bound is
    vacuous; that region is shown in grey, not clipped into the colour scale.

Usage
    python3 -I fig3_phase_diagram.py [STEM]     writes STEM.pdf and STEM.png, default fig_phase_diagram

Output
    fig_phase_diagram.pdf and fig_phase_diagram.png; on stdout the bound at the two marked points and
    the names of the files.

Runtime
    About 2 s.

Dependencies
    Python 3.10+, NumPy, Matplotlib; the package benford_rotations in code/.

Reproducibility
    Deterministic: a fixed 300 x 300 grid.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.
    Khinchin (1964). Continued Fractions. University of Chicago Press.

Notes
    The file name keeps an old figure number.  Versions up to v2_5_5 plotted the looser bound
    3(M+1)(K+1)/N, which Proposition S7.11 [SI:prop:ostrowski-bound] also states.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
from numpy.typing import ArrayLike, NDArray

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.cli import parser
from benford_rotations.discrepancy import GOLDEN

__all__ = ["draw", "main", "ostrowski_bound"]

GRID = 300
COLOUR_RANGE = (-6.5, 0.0)
# among the first 100 partial quotients of log10 2 (Proposition S7.5 [SI:thm:powers2])
LARGEST_QUOTIENT_BASE2 = 42


def ostrowski_bound(m: ArrayLike, n: ArrayLike) -> NDArray[np.float64]:
    """The bound (M + 3)(K(N) + 1)/N of Proposition S7.11 [SI:prop:ostrowski-bound] for the discrepancy D_N.

    K(N) = 1 + floor(log N/log phi) replaces the index K with q_K <= N < q_{K+1}: since
    q_K >= phi^(K-1), it is at least K, so the value is a valid upper bound.

    Parameters
    ----------
    m : array_like
        Bound M >= 1 on the partial quotients.
    n : array_like
        Number of points N >= 1.

    Returns
    -------
    numpy.ndarray
        The bound; values of 1 or more say nothing.

    Raises
    ------
    ValueError
        If some M or N is less than 1.

    Examples
    --------
    >>> float(ostrowski_bound(1, 100))            # K(100) = 1 + 9 = 10
    0.44
    >>> ostrowski_bound(0, 100)
    Traceback (most recent call last):
        ...
    ValueError: need M >= 1 and N >= 1
    """
    m, n = np.asarray(m, dtype=float), np.asarray(n, dtype=float)
    if np.min(m) < 1 or np.min(n) < 1:
        raise ValueError("need M >= 1 and N >= 1")
    index = 1.0 + np.floor(np.log(n) / np.log(GOLDEN))
    return (m + 3.0) * (index + 1.0) / n


def draw(stem: str) -> None:
    """Draw Supplement Figure S5 [SI:fig:phase-diagram] and write stem.pdf and stem.png.

    Parameters
    ----------
    stem : str
        Output path without suffix.
    """
    log_m, log_n = np.meshgrid(np.linspace(0, 3, GRID), np.linspace(2, 8, GRID))
    log_bound = np.log10(ostrowski_bound(10**log_m, 10**log_n))
    # the vacuous region, bound >= 1, is masked and shows the grey background
    shown = np.ma.masked_where(log_bound >= 0.0, np.clip(log_bound, *COLOUR_RANGE))

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.set_facecolor("0.75")
    image = ax.pcolormesh(log_m, log_n, shown, cmap="viridis", shading="auto",
                          norm=Normalize(*COLOUR_RANGE), rasterized=True)
    bar = fig.colorbar(image, ax=ax, pad=0.02)
    bar.set_label(r"$\log_{10}\,\overline{D}(N)$  (bound for $D_N$, hence for $\mathrm{MAD}$)", fontsize=10)
    bar.ax.tick_params(labelsize=9)
    # level sets of the bound, one per power of ten
    lines = ax.contour(log_m, log_n, log_bound, levels=[-6, -5, -4, -3, -2, -1],
                       colors="white", linewidths=0.7, alpha=0.85)
    ax.clabel(lines, inline=True, fontsize=7.5, fmt=r"$10^{%d}$", inline_spacing=2)
    # the edge of the vacuous region, where the bound equals 1
    ax.contour(log_m, log_n, log_bound, levels=[0.0], colors="black", linewidths=0.9)
    ax.text(2.7, 2.2, "bound $\\geq 1$\n(vacuous)", fontsize=8, ha="center", va="bottom")

    ax.scatter([0], [6.0], marker="*", color="white", edgecolors="black", s=110, zorder=5, linewidth=1.0,
               clip_on=False)
    ax.scatter([np.log10(LARGEST_QUOTIENT_BASE2)], [6.0], marker="o", color="white",
               edgecolors="black", s=55, zorder=5, linewidth=1.0)
    marker = dict(color="w", markerfacecolor="white", markeredgecolor="black", linestyle="None")
    ax.legend(handles=[
        Line2D([0], [0], marker="*", markersize=11, label=r"$\phi$ (golden ratio, $M=1$)", **marker),
        Line2D([0], [0], marker="o", markersize=8, label=r"$\log_{10} 2$  ($M=42$, computational)", **marker),
    ], loc="upper left", fontsize=8.5, framealpha=0.9, edgecolor="gray")
    ax.set_xlabel(r"$\log_{10} M$  where $M = \sup_{k} a_k(\alpha)$", fontsize=10)
    ax.set_ylabel(r"$\log_{10} N$", fontsize=10)
    ax.tick_params(labelsize=9)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels([r"$1$", r"$10$", r"$10^2$", r"$10^3$"])
    ax.set_yticks([2, 3, 4, 5, 6, 7, 8])
    ax.set_xlim(0, 3)
    ax.set_ylim(2, 8)
    ax.set_title("Phase diagram: discrepancy upper bound across the bounded-type regime", fontsize=10.5, pad=8)
    fig.tight_layout()
    fig.savefig(f"{stem}.pdf", bbox_inches="tight", dpi=150)
    fig.savefig(f"{stem}.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """Write the figure and print the bound at its two marked points."""
    p = parser(__doc__)
    p.add_argument("stem", nargs="?", default="fig_phase_diagram")
    args = p.parse_args(argv)
    for name, m in (("golden ratio", 1), ("log10 2", LARGEST_QUOTIENT_BASE2)):
        print(f"{name}: M = {m}, bound (M+3)(K+1)/N = {float(ostrowski_bound(m, 10**6)):.2e} at N = 10^6")
    draw(args.stem)
    print(f"Saved {args.stem}.{{pdf,png}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
