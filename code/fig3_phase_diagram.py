"""fig3_phase_diagram.py -- Supplement Figure S5: phase diagram of the Ostrowski discrepancy bound.

Paper anchor (hyman2026quantitative v2_5_5)
    Supplement Figure S5 and Proposition S7.11 (Ostrowski-type bound) across the bounded-type regime.

Method
    Heat map with x = log10 M, y = log10 N and colour log10 of the bound
        D_N <= Dbar(N) = 3 (M+1)(K(N)+1)/N,   K(N) = 1 + floor(log N/log phi),
    which bounds D_N and hence MAD(N) (Lemma 2.3).  Since q_K >= phi^(K-1), K(N) is at least the index K
    of Proposition S7.11.  Where Dbar(N) >= 1 the bound is vacuous; that region is shown in grey, not
    clipped into the colour scale.

Usage
    python3 -I fig3_phase_diagram.py

Output
    fig_phase_diagram.pdf and fig_phase_diagram.png; one line on stdout.

Runtime
    About 2 s.

Dependencies
    Python 3.8+, NumPy, Matplotlib.

Reproducibility
    Deterministic: a fixed 300 x 300 grid.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.
    Khinchin (1964). Continued Fractions. University of Chicago Press.

Notes
    Proposition S7.11 states D_N <= (M+3)(K+1)/N.  For M >= 0 the plotted 3(M+1)(K+1)/N is at least
    that value, so the figure shows a valid but weaker bound.  Revised in S18 (v2_3_0): K(N)
    corrected (MACR CO-10), the quantity relabelled as a discrepancy bound and the vacuous region
    marked (CO-18).  Saved log: fig3_phase_diagram_output.txt (stdout, made in session S28); check.sh reruns it with --all.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

# Grid
# M = sup a_k from 1 to 10^3
M_vals = np.logspace(0, 3, 300)
# N from 10^2 to 10^8
log10_N_vals = np.linspace(2, 8, 300)
log_M, log_N = np.meshgrid(np.log10(M_vals), log10_N_vals)

phi = (1 + np.sqrt(5)) / 2
N_grid = 10**log_N
M_grid = 10**log_M
# K(N) = 1 + floor(log N/log phi) >= K, since q_K >= phi^(K-1)
K_grid = 1.0 + np.floor(np.log(N_grid) / np.log(phi))
# the plotted bound 3(M+1)(K+1)/N; Proposition S7.11 gives (M+3)(K+1)/N
D_upper = 3.0 * (M_grid + 1.0) * (K_grid + 1.0) / N_grid
log10_D = np.log10(D_upper)

assert np.all(np.isfinite(log10_D)), "the bound must be finite on the whole grid"
vmin, vmax = -6.5, 0.0
# mask the vacuous region (bound >= 1); it shows the grey background
masked = np.ma.masked_where(log10_D >= 0.0, np.clip(log10_D, vmin, vmax))

fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.set_facecolor("0.75")  # vacuous region (bound >= 1) shows through the mask
im = ax.pcolormesh(
    log_M, log_N, masked,
    cmap="viridis", shading="auto",
    norm=Normalize(vmin=vmin, vmax=vmax),
    rasterized=True,
)
cbar = fig.colorbar(im, ax=ax, pad=0.02)
cbar.set_label(r"$\log_{10}\,\overline{D}(N)$  (bound for $D_N$, hence for $\mathrm{MAD}$)",
               fontsize=10)
cbar.ax.tick_params(labelsize=9)

# Contour lines
levels = [-6, -5, -4, -3, -2, -1]
# contours at 10^-6, ..., 10^-1
cs = ax.contour(log_M, log_N, log10_D, levels=levels,
                colors="white", linewidths=0.7, alpha=0.85)
ax.clabel(cs, inline=True, fontsize=7.5, fmt=r"$10^{%d}$",
          inline_spacing=2)
# boundary Dbar(N) = 1 of the vacuous region
ax.contour(log_M, log_N, log10_D, levels=[0.0], colors="black", linewidths=0.9)
ax.text(2.55, 2.35, "bound $\\geq 1$\n(vacuous)", fontsize=8, ha="center", va="bottom")

# Example bases as scatter markers (no overlapping labels)
ax.scatter([0], [6.0], marker="*", color="white",
           edgecolors="black", s=110, zorder=5, linewidth=1.0)
# log10 2: M = 42 among the first 100 quotients (Proposition S7.5)
ax.scatter([np.log10(42)], [6.0], marker="o", color="white",
           edgecolors="black", s=55, zorder=5, linewidth=1.0)

from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], marker="*", color="w", markerfacecolor="white",
           markeredgecolor="black", markersize=11, linestyle="None",
           label=r"$\phi$ (golden ratio, $M=1$)"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor="white",
           markeredgecolor="black", markersize=8, linestyle="None",
           label=r"$\log_{10} 2$  ($M=42$, computational)"),
]
ax.legend(handles=legend_elements, loc="upper left", fontsize=8.5,
          framealpha=0.9, edgecolor="gray")

ax.set_xlabel(r"$\log_{10} M$  where $M = \sup_{k} a_k(\alpha)$", fontsize=10)
ax.set_ylabel(r"$\log_{10} N$", fontsize=10)
ax.tick_params(labelsize=9)
ax.set_xticks([0, 1, 2, 3])
ax.set_xticklabels([r"$1$", r"$10$", r"$10^2$", r"$10^3$"])
ax.set_yticks([2, 3, 4, 5, 6, 7, 8])
ax.set_xlim(0, 3)
ax.set_ylim(2, 8)
ax.set_title("Phase diagram: discrepancy upper bound across "
             "the bounded-type regime",
             fontsize=10.5, pad=8)

plt.tight_layout()
plt.savefig("fig_phase_diagram.pdf", bbox_inches="tight", dpi=150)
plt.savefig("fig_phase_diagram.png", bbox_inches="tight", dpi=150)
print("Saved fig_phase_diagram.pdf")
