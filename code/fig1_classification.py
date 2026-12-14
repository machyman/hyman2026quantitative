"""fig1_classification.py -- Supplement Figure S3: the Diophantine classification in one picture.

Paper anchor (hyman2026quantitative v2_5_5)
    Supplement Figure S3 (Section S9) and Definition S7.1: star discrepancy D*_N of {n alpha} for one
    alpha in each regime.  Bounded type: alpha = 1/phi, sup a_k = 1, rate Theta(log N/N)
    (Theorem S7.4).  Generic: three uniform random alpha, rate O(log N (log log N)^(1+eps)/N)
    (Khintchine's metric theorem; Theorem 4.1 context).  Trapping: alpha = log10 7, which plateaus at
    the convergent 431/510 (Proposition S7.6).

Method
    D*_N = 1/(2N) + max_i |y_(i) - (2i-1)/(2N)| over the sorted points (Niederreiter's formula;
    Kuipers-Niederreiter, Ch. 2).  Fractional parts by exact integer reduction: alpha ~ P/Q
    with Q = 10^50 and P = round(alpha 10^50) from a 60-digit value; r_n = (r_{n-1} + P) mod Q.  The
    result is validated against a float64 computation (maximum relative difference printed).

Usage
    python3 -I fig1_classification.py

Output
    fig_classification.pdf and fig_classification.png; on stdout the validation figure, the first and
    last value and the log-log slope of each curve, and the plateau gap at N = 10^6.

Runtime
    About 2 to 30 s, depending on the machine (26 values of N up to 10^6, five curves).

Dependencies
    Python 3.8+, NumPy, mpmath, Matplotlib.

Reproducibility
    Seed fixed: numpy.random.default_rng(seed=20260601) draws the three generic alpha.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.
    Drmota and Tichy (1997). Sequences, Discrepancies and Applications. Springer.
    Khinchin (1964). Continued Fractions. University of Chicago Press.

Notes
    Legend rates follow ruling R8 (2026-11-12).  The inset for the withdrawn Hypothesis (A) was
    removed under rulings R6 and R11 (2026-11-15).  The file name keeps its old figure number; the
    figure is Supplement Figure S3 in v2_5_5.  Saved log: fig1_classification_output.txt (stdout, made in session S28); check.sh reruns it with --all.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpmath import mp, mpf, sqrt as mpsqrt, log10 as mplog10
from matplotlib.lines import Line2D

mp.dps = 60
PREC_Q = 10**50  # exact reduction modulus (50 digits)

def residues_exact(P, Q, N_max):
    """Exact residues r_n = (n P) mod Q for n = 1..N_max, returned as floats r_n/Q.

    Parameters
    ----------
    P : int
        Numerator of the rational approximation of alpha.
    Q : int
        Denominator 10^50.
    N_max : int
        Number of points.

    Returns
    -------
    numpy.ndarray
        Float64 array of {n alpha}, n = 1..N_max.
    """
    r = 0
    out = np.empty(N_max, dtype=np.float64)
    invQ = 1.0 / float(Q)
    # exact incremental reduction r_n = r_{n-1} + P mod Q
    for k in range(N_max):
        r += P
        if r >= Q:
            r -= Q
        out[k] = r * invQ
    return out

def star_discrepancy_from_x(x, N_values):
    """Star discrepancy D*_N of the first N points, for each N requested.

    Parameters
    ----------
    x : numpy.ndarray
        Points in [0, 1).
    N_values : array of int
        Values of N.

    Returns
    -------
    numpy.ndarray
        D*_N for each N, by Niederreiter's formula.
    """
    out = np.empty(len(N_values), dtype=np.float64)
    for j, N in enumerate(N_values):
        # sorted points y_(1) <= ... <= y_(N)
        y = np.sort(x[:N])
        i = np.arange(1, N + 1, dtype=np.float64)
        # D*_N = 1/(2N) + max_i |y_(i) - (2i-1)/(2N)| (Niederreiter's formula)
        dev = np.max(np.abs(y - (2.0 * i - 1.0) / (2.0 * N)))
        out[j] = 1.0 / (2.0 * N) + dev
    return out

def P_of(alpha_mp):
    """Numerator P = round(alpha 10^50) of the 50-digit rational approximation.

    Parameters
    ----------
    alpha_mp : mpmath.mpf
        alpha at 60 digits.

    Returns
    -------
    int
        P.
    """
    # P = round(alpha 10^50)
    return int(mp.nint(alpha_mp * PREC_Q))

# alpha values
# bounded type: 1/phi = [0; 1, 1, 1, ...] (Definition S7.1)
phi_inv_mp = (mpsqrt(5) - 1) / 2
# trapping base 7: a_7 = 4813 at q_6 = 510 (Proposition S7.6)
log7_mp    = mplog10(mpf(7))
# three generic alpha: uniform draws with a fixed seed
rng = np.random.default_rng(seed=20260601)
generic_floats = [float(a) for a in rng.random(3)]
generic_mp = [mpf(a) for a in generic_floats]

N_max = 10**6
# 26 log-spaced values of N from 10^2 to 10^6
N_values = np.unique(np.round(np.logspace(2, 6, 26)).astype(int))
logN = N_values.astype(float)

def curve_hp(alpha_mp):
    """D*_N curve from the exact 50-digit residues.

    Parameters
    ----------
    alpha_mp : mpmath.mpf
        alpha.

    Returns
    -------
    numpy.ndarray
        D*_N at N_values.
    """
    x = residues_exact(P_of(alpha_mp), PREC_Q, N_max)
    return star_discrepancy_from_x(x, N_values)

def curve_f64(alpha_f):
    """D*_N curve from float64 fractional parts (validation only).

    Parameters
    ----------
    alpha_f : float
        alpha.

    Returns
    -------
    numpy.ndarray
        D*_N at N_values.
    """
    n = np.arange(1, N_max + 1, dtype=np.float64)
    return star_discrepancy_from_x(np.mod(n * alpha_f, 1.0), N_values)

print("Computing exact 50-digit star-discrepancy curves...")
D_bounded = curve_hp(phi_inv_mp)
D_generic = [curve_hp(a) for a in generic_mp]
D_except  = curve_hp(log7_mp)

# validation against float64
val_pairs = [(D_bounded, curve_f64(float(phi_inv_mp))),
             (D_except,  curve_f64(float(log7_mp)))]
# validation: exact residues against float64
maxrel = max(np.max(np.abs(a - b) / a) for a, b in val_pairs)
assert maxrel < 1e-4, "exact and float64 discrepancy curves disagree"
print(f"  validation: max relative diff (hp vs float64) = {maxrel:.2e}")

def slope(D):
    """Least-squares slope of log10 D*_N against log10 N.

    Parameters
    ----------
    D : numpy.ndarray
        D*_N at N_values.

    Returns
    -------
    float
        Slope of the log-log fit.
    """
    # least-squares slope of the log-log curve
    return np.polyfit(np.log10(logN), np.log10(D), 1)[0]
print(f"  bounded-type 1/phi : {D_bounded[0]:.3e} -> {D_bounded[-1]:.3e}, slope {slope(D_bounded):+.3f}")
for k, (a, D) in enumerate(zip(generic_floats, D_generic)):
    print(f"  generic #{k+1} a={a:.6f}: {D[0]:.3e} -> {D[-1]:.3e}, slope {slope(D):+.3f}")
print(f"  exceptional log10 7: {D_except[0]:.3e} -> {D_except[-1]:.3e}, slope {slope(D_except):+.3f}")
print(f"  peel-off gap at N=1e6: {D_except[-1]/D_bounded[-1]:.0f}x")

# ---- figure (approved overlay design) --------------------------------
fig, ax = plt.subplots(figsize=(8.4, 5.4))
col_bounded, col_generic, col_except = "#1f77b4", "#6a6a6a", "#d62728"
ref_x = np.array([1e2, 1e6]); ref_y = 0.6 / ref_x

ax.loglog(logN, D_bounded, marker="o", ms=4.5, lw=1.9, color=col_bounded, zorder=4)
for k, D in enumerate(D_generic):
    ax.loglog(logN, D, marker="^", ms=3.2, lw=1.0, color=col_generic,
              alpha=0.5 + 0.13 * k, zorder=3)
ax.loglog(logN, D_except, marker="s", ms=4.2, lw=1.9, color=col_except, zorder=5)
# plateau level 1/510 = 1/q_6 of the trapping base 7 (Proposition S7.6)
ax.axhline(1.0 / 510, ls=":", lw=1.0, color=col_except, alpha=0.55, zorder=2)
ax.loglog(ref_x, ref_y, ls="--", lw=1.0, color="gray", alpha=0.7, zorder=1)

# annotations in open regions (clear of inset and curves)
ax.text(1.6e2, 3.4e-4, "trapping base $7$:\ntrapped $\\Rightarrow$ plateaus",
        fontsize=9.5, color=col_except, ha="left", va="top")
ax.annotate("Lebesgue-a.e. $\\alpha$:  rate $\\to 0$",
            xy=(6e5, D_bounded[-2]), xytext=(2.4e4, 1.4e-5),
            fontsize=9.5, color="#333333", ha="left",
            arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0, alpha=0.8))

legend_handles = [
    Line2D([0], [0], color=col_bounded, marker="o", lw=1.9, ms=6,
           label=r"bounded type ($\sup_k a_k<\infty$): $D^*_N=O\!\left(\frac{\log N}{N}\right)$, sharp along a subsequence (Niederreiter)"),
    Line2D([0], [0], color=col_generic, marker="^", lw=1.0, ms=6,
           label=r"generic (a.e. $\alpha$): $D^*_N=O\!\left(\frac{\log N\,(\log\log N)^{1+\varepsilon}}{N}\right)$ (Khintchine)"),
    Line2D([0], [0], color=col_except, marker="s", lw=1.9, ms=6,
           label=r"trapping base $7$ ($\alpha=\log_{10}7$): $D^*_N \geq 1/(2q_6)$ for $q_6 \leq N \leq q_7/2$"),
    Line2D([0], [0], color="gray", ls="--", lw=1.0, label=r"reference rate $C/N$"),
]
ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8.8,
          framealpha=0.94, edgecolor="0.8", handlelength=2.4)

ax.set_xlabel(r"$N$ (number of points)", fontsize=11)
ax.set_ylabel(r"star discrepancy $D^*_N(\alpha)$", fontsize=11)
ax.set_xlim(1e2, 1e6); ax.set_ylim(2e-6, 2e-1)
ax.grid(True, which="both", ls="--", lw=0.3, alpha=0.45)
ax.tick_params(labelsize=10)
ax.set_title(r"The continued fraction of $\alpha$ controls the equidistribution rate of $\{n\alpha\}$",
             fontsize=12.5, pad=10)

plt.tight_layout()
plt.savefig("fig_classification.pdf", bbox_inches="tight")
plt.savefig("fig_classification.png", bbox_inches="tight", dpi=170)
print("Saved fig_classification.{pdf,png}")
