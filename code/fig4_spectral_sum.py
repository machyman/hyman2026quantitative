#!/usr/bin/env python3
"""fig4_spectral_sum.py -- Supplement Figure S2 [SI:fig:spectral-convergence]: the spectral sum of
Proposition S8.6 [SI:prop:spectral-convergence] for the sawtooth.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Supplement Figure S2 [SI:fig:spectral-convergence] and
    Proposition S8.6 [SI:prop:spectral-convergence] (spectral convergence),
    Remark S8.7 [SI:rem:spectral-sharp].

Method
    f(x) = {x} - 1/2, so |f^(h)| = 1/(2 pi |h|) for h != 0 and
        S(H) = sum_{1 <= |h| <= H} |f^(h)|^2/(2 ||h alpha||) = (1/(4 pi^2)) sum_{h=1}^{H} 1/(h^2 ||h
        alpha||).
    Term-by-term majorant: for q_k <= h < q_{k+1},
        ||h alpha|| >= ||q_k alpha|| > 1/(q_{k+1} + q_k) >= 1/((M+2) h),
    where M bounds a_1..a_{k+1} in the range, so S(H) <= B(H) = ((M+2)/(4 pi^2)) sum_{h=1}^{H} 1/h,
    which diverges like log H.  For alpha = log10 2 the bound uses M = 42, the largest of the first
    100 partial quotients (certified by s4_e4_certified_cf.py); it is valid for H < q_100.
    ||h alpha|| is computed exactly modulo 2^64 from A = floor(alpha 2^64) (NumPy uint64 multiplication
    wraps mod 2^64), so the error in h alpha is below h 2^-64 < 1e-13 for h <= 1e6.

Usage
    python3 -I fig4_spectral_sum.py [PATH]     default fig_spectral_sum.pdf

Output
    fig_spectral_sum.pdf in the working directory; on stdout S(3000), S(10^6), B(3000), B(10^6) and
    max S/B for each alpha.

Runtime
    About 5 s.

Dependencies
    Python 3.10+, NumPy, Matplotlib, mpmath; the package benford_rotations in code/.

Reproducibility
    Deterministic: no random input.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.
    Khinchin (1964). Continued Fractions. University of Chicago Press.

Notes
    The file name keeps an old figure number; the figure is Supplement
    Figure S2 [SI:fig:spectral-convergence].
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
from mpmath import floor, log10, mp, mpf, sqrt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.cli import exit_status, parser

__all__ = ["draw", "main", "majorant", "spectral_sums"]

DIGITS = 50
H_PLOT, H_MAX = 3000, 10**6


def spectral_sums(alpha: mpf, h_max: int) -> np.ndarray:
    """Partial sums S(1), ..., S(h_max) of 1/(4 pi^2 h^2 ||h alpha||) (Proposition S8.6 [SI:prop:spectral-convergence]).

    Parameters
    ----------
    alpha : mpmath.mpf
        Rotation number at 20 digits or more.
    h_max : int
        Largest truncation index, 1 <= h_max <= 10^9.

    Returns
    -------
    numpy.ndarray
        The partial sums.

    Raises
    ------
    ValueError
        If ``h_max`` is out of range.

    Examples
    --------
    >>> float(spectral_sums(mpf("0.25"), 1)[0] * np.pi**2)
    1.0
    >>> spectral_sums(mpf("0.25"), 0)
    Traceback (most recent call last):
        ...
    ValueError: h_max must lie in 1..10^9, got 0
    """
    if not 1 <= h_max <= 10**9:
        raise ValueError(f"h_max must lie in 1..10^9, got {h_max}")
    # h alpha mod 1 in units of 2^-64: unsigned 64-bit products wrap, which is exact reduction
    step = np.uint64(int(floor((alpha - floor(alpha)) * mpf(2) ** 64)))
    with np.errstate(over="ignore"):
        x = (np.arange(1, h_max + 1, dtype=np.uint64) * step).astype(np.float64) / 2.0**64
    h = np.arange(1, h_max + 1, dtype=np.float64)
    # the terms h and -h of |f^(h)|^2/(2 ||h alpha||) together
    return np.cumsum(1.0 / (4 * np.pi**2 * h**2 * np.minimum(x, 1.0 - x)))


def majorant(m: int, h_max: int) -> np.ndarray:
    """The majorant B(H) = ((M + 2)/(4 pi^2)) sum_{h <= H} 1/h of Proposition S8.6 [SI:prop:spectral-convergence].

    Parameters
    ----------
    m : int
        Bound M >= 1 on the partial quotients.
    h_max : int
        Largest truncation index.

    Returns
    -------
    numpy.ndarray
        B(1), ..., B(h_max).

    Raises
    ------
    ValueError
        If ``m`` is less than 1.

    Examples
    --------
    >>> round(float(majorant(1, 1)[0]), 6)
    0.075991
    >>> majorant(0, 1)
    Traceback (most recent call last):
        ...
    ValueError: M must be at least 1, got 0
    """
    if m < 1:
        raise ValueError(f"M must be at least 1, got {m}")
    return (m + 2) / (4 * np.pi**2) * np.cumsum(1.0 / np.arange(1, h_max + 1, dtype=np.float64))


def draw(panels: list[tuple[str, np.ndarray, np.ndarray]], path: str) -> None:
    """Draw Supplement Figure S2 [SI:fig:spectral-convergence]: S(H) and B(H) for the golden ratio and for log10 2.

    Parameters
    ----------
    panels : list of (str, numpy.ndarray, numpy.ndarray)
        Title, S and B for each of the two panels; the second has a logarithmic axis.
    path : str
        Output file.
    """
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
    index = np.arange(1, H_PLOT + 1)
    for i, (ax, (title, s, b)) in enumerate(zip(axes, panels, strict=True)):
        ax.plot(index, s[:H_PLOT], color="#1f5fa8", lw=1.4, label=r"Spectral sum $S(H)$")
        ax.plot(index, b[:H_PLOT], color="#b03a2e", lw=1.2, ls="--", label=r"Majorant $B(H)$")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Truncation index $H$", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.text(0.97, (0.06, 0.30)[i], f"$S(10^6) = {s[-1]:.3f}$ (beyond plotted $H$)",
                transform=ax.transAxes, ha="right", fontsize=7, color="#1f5fa8")
        ax.legend(fontsize=6.5, loc=("upper left", "center right")[i], frameon=True, framealpha=0.9, edgecolor="0.8")
    axes[0].set_ylabel("Partial sum", fontsize=8)
    axes[1].set_yscale("log")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """Print both sums, write the figure; exit 1 if S(H) exceeds B(H) anywhere."""
    p = parser(__doc__)
    p.add_argument("path", nargs="?", default="fig_spectral_sum.pdf")
    args = p.parse_args(argv)
    mp.dps = DIGITS
    cases = (("phi", (1 + sqrt(5)) / 2, 1, r"$\alpha = \phi$, $M = 1$"),
             ("log10_2", log10(2), 42, r"$\alpha = \log_{10} 2$, $M_{100} = 42$"))
    panels, clean = [], True
    for name, alpha, m, title in cases:
        s, b = spectral_sums(alpha, H_MAX), majorant(m, H_MAX)
        clean &= bool(np.all(s <= b))
        print(f"{name}: S(3000) = {s[H_PLOT - 1]:.4f}, S(10^6) = {s[-1]:.4f}, "
              f"B(3000) = {b[H_PLOT - 1]:.3f}, B(10^6) = {b[-1]:.3f}, max S/B = {np.max(s / b):.3f}")
        panels.append((title, s, b))
    draw(panels, args.path)
    print("wrote", args.path)
    return exit_status(clean)


if __name__ == "__main__":
    sys.exit(main())
