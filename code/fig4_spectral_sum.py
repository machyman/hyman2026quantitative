#!/usr/bin/env python3
"""fig4_spectral_sum.py -- Supplement Figure S2: the spectral sum of Proposition S8.6 for the sawtooth.

Paper anchor (hyman2026quantitative v2_5_5)
    Supplement Figure S2 and Proposition S8.6 (spectral convergence), Remark S8.7.

Method
    f(x) = {x} - 1/2, so |f^(h)| = 1/(2 pi |h|) for h != 0 and
        S(H) = sum_{1 <= |h| <= H} |f^(h)|^2/(2 ||h alpha||) = (1/(4 pi^2)) sum_{h=1}^{H} 1/(h^2 ||h alpha||).
    Term-by-term majorant: for q_k <= h < q_{k+1},
        ||h alpha|| >= ||q_k alpha|| > 1/(q_{k+1} + q_k) >= 1/((M+2) h),
    where M bounds a_1..a_{k+1} in the range, so S(H) <= B(H) = ((M+2)/(4 pi^2)) sum_{h=1}^{H} 1/h,
    which diverges like log H.  For alpha = log10 2 the bound uses M = 42, the largest of the first
    100 partial quotients (certified by s4_e4_certified_cf.py); it is valid for H < q_100.
    ||h alpha|| is computed exactly modulo 2^64 from A = floor(alpha 2^64) (NumPy uint64 multiplication
    wraps mod 2^64), so the error in h alpha is below h 2^-64 < 1e-13 for h <= 1e6.

Usage
    python3 -I fig4_spectral_sum.py

Output
    fig_spectral_sum.pdf in the working directory; on stdout S(3000), S(10^6), B(3000), B(10^6) and
    max S/B for each alpha.

Runtime
    About 5 s.

Dependencies
    Python 3.8+, NumPy, Matplotlib, mpmath.

Reproducibility
    Deterministic: no random input.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.
    Khinchin (1964). Continued Fractions. University of Chicago Press.

Notes
    Written when the statement was Proposition 3.4; the statement numbers above are those of v2_5_5.
    Saved log: fig4_spectral_sum_output.txt (stdout, made in session S28); check.sh reruns it with --all.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpmath import mp, mpf, sqrt, log10, floor as mpfloor

mp.dps = 50
HPLOT = 3000
HFAR = 10 ** 6
# phi: M = 1; log10 2: M_100 = 42, certified (Proposition S7.5)
CASES = [("phi", (1 + sqrt(5)) / 2, 1, r"$\alpha = \phi$, $M = 1$"),
         ("log10_2", log10(2), 42, r"$\alpha = \log_{10} 2$, $M_{100} = 42$")]


def spectral_terms(alpha, H):
    """Terms 1/(4 pi^2 h^2 ||h alpha||), h = 1..H, of the spectral sum.

    Parameters
    ----------
    alpha : mpmath.mpf
        Rotation number.
    H : int
        Number of terms.

    Returns
    -------
    numpy.ndarray
        Float64 array of the H terms.
    """
    frac = alpha - mpfloor(alpha)
    # A = floor({alpha} 2^64): h A mod 2^64 is h alpha mod 1 in units of 2^-64
    A = np.uint64(int(mpfloor(frac * mpf(2) ** 64)))
    h = np.arange(1, H + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        r = h * A                                   # exact mod 2^64
    x = r.astype(np.float64) / 2.0 ** 64
    # ||h alpha|| from the fractional part h alpha mod 1
    d = np.minimum(x, 1.0 - x)
    hf = np.arange(1, H + 1, dtype=np.float64)
    # term |f^(h)|^2/(2 ||h alpha||) summed over h and -h: 1/(4 pi^2 h^2 ||h alpha||)
    return 1.0 / (4 * np.pi ** 2 * hf ** 2 * d)


def main():
    """Draw the two panels of Figure S2 and print the values quoted in its caption."""
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for ax, (name, alpha, M, title) in zip(axes, CASES):
        t = spectral_terms(alpha, HFAR)
        # partial sums S(H) of Proposition S8.6
        S = np.cumsum(t)
        hf = np.arange(1, HFAR + 1, dtype=np.float64)
        # majorant B(H) = ((M+2)/(4 pi^2)) sum 1/h
        B = (M + 2) / (4 * np.pi ** 2) * np.cumsum(1.0 / hf)
        assert np.all(S <= B), "the spectral sum exceeds its majorant B(H)"
        print(f"{name}: S(3000) = {S[HPLOT - 1]:.4f}, S(10^6) = {S[-1]:.4f}, "
              f"B(3000) = {B[HPLOT - 1]:.3f}, B(10^6) = {B[-1]:.3f}, "
              f"max S/B = {np.max(S / B):.3f}")
        Hs = np.arange(1, HPLOT + 1)
        ax.plot(Hs, S[:HPLOT], color="#1f5fa8", lw=1.4, label=r"Spectral sum $S(H)$")
        ax.plot(Hs, B[:HPLOT], color="#b03a2e", lw=1.2, ls="--", label=r"Majorant $B(H)$")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Truncation index $H$", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.text(0.97, 0.06 if name == "phi" else 0.30, f"$S(10^6) = {S[-1]:.3f}$ (beyond plotted $H$)",
                transform=ax.transAxes, ha="right", fontsize=7, color="#1f5fa8")
        if name == "log10_2":
            ax.set_yscale("log")
        else:
            ax.set_ylabel("Partial sum", fontsize=8)
        ax.legend(fontsize=6.5, loc="center right" if name == "log10_2" else "upper left", frameon=True, framealpha=0.9, edgecolor="0.8")
    fig.tight_layout()
    # Supplement Figure S2
    fig.savefig("fig_spectral_sum.pdf")
    print("wrote fig_spectral_sum.pdf")


if __name__ == "__main__":
    main()
