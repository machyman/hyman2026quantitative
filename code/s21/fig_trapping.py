#!/usr/bin/env python3
"""fig_trapping.py -- Figure 1: the trapping mechanism behind Theorem 3.1.

Paper anchor (hyman2026quantitative v2_5_5)
    Figure 1 (Section 1).  Panel (a) shows the clusters of Lemma 2.5(c); panel (b) shows the linear
    growth used in the proof of Theorem 3.1(ii): along each residue class mod q_k, Delta_N is an
    arithmetic progression with step Delta_{q_k}.

Method
    alpha = [0; 1, 2, 1, 1, 3, 1, 2, A, 1, 2, 1, 3, ...] with A = 60, so q_k = 89 (k = 7) and
    q_{k+1} = 5372.  The interval is I_1 = [0, log10 2), the leading digit 1.
    (a) the points {n alpha}, n <= m q_k, near three lattice points j/q_k beside the endpoint
        log10 2, for m = 1..m0: each lattice point collects a cluster of m points on one side, and none
        crosses the endpoint;
    (b) Delta_N(alpha; I_1) for 1 <= N <= X = m0 q_k, with the points N = m q_k marked.
    alpha is the rational with these partial quotients (denominator about 1e14); its orbit up to X
    is that of any irrational with this prefix, and it is computed by integer arithmetic.

Usage
    python3 -I fig_trapping.py [OUT]     OUT defaults to fig_trapping.pdf in the working directory

Output
    fig_trapping.pdf, and two lines on stdout: q_k, q_{k+1}, mu = ||q_k log10 2||, m0, X and
    Delta_X, then the name of the file written.  Saved log: fig_trapping_output.txt.

Runtime
    About 1 s.

Dependencies
    Python 3.8+, mpmath, Matplotlib (tested with 3.11).

Reproducibility
    Deterministic: no random input.  Exact integer or interval arithmetic throughout.

References
    Khinchin (1964). Continued Fractions. University of Chicago Press.
    Lemma 2.5 and Theorem 3.1 of the paper.

Notes
    The count uses x < floor(Q log10 2) for x = nP mod Q.  This differs from {n alpha} < log10 2
    only if some x equals floor(Q log10 2), that is if a point lies within 1/Q of the endpoint.
    Written for ruling R46 (v2_5_0); the statement numbers above are those of v2_5_5.
"""
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath

mpmath.mp.dps = 60
out = sys.argv[1] if len(sys.argv) > 1 else "fig_trapping.pdf"
assert out, "the output path must not be empty"
A = 60
cf = [0, 1, 2, 1, 1, 3, 1, 2, A, 1, 2, 1, 3, 1, 1, 2, 1, 4, 1, 2, 1, 1, 3]
# convergents p_k/q_k by q_k = a_k q_{k-1} + q_{k-2}
p0, q0, p1, q1 = 1, 0, cf[0], 1
conv = [(p1, q1)]
for x in cf[1:]:
    p0, q0, p1, q1 = p1, q1, x * p1 + p0, x * q1 + q0
    conv.append((p1, q1))
# alpha := P/Q, the last convergent: a rational with the prescribed partial quotients
P, Q = conv[-1]
k = 7
pk, qk = conv[k]
qk1 = conv[k + 1][1]
# beta = log10 2, the right endpoint of I_1; Bq = floor(beta Q) is the endpoint in units of 1/Q
beta = mpmath.log10(2)
Bq = int(mpmath.floor(beta * Q))
# mu = ||q_k beta||: the clearance of the endpoint from the lattice j/q_k (Lemma 2.5(c))
mu = float(min(mpmath.frac(qk * beta), 1 - mpmath.frac(qk * beta)))
# m0 = floor(mu q_{k+1}/q_k), the largest m allowed by Lemma 2.5(c); window X = m0 q_k
m0 = math.floor(mu * qk1 / qk)
X = m0 * qk
xs, dev = [], []
cnt, x = 0, 0
pts = []
for n in range(1, X + 1):
    # exact orbit: x = nP mod Q, so {n alpha} = x/Q
    x = (x + P) % Q
    if x < Bq:
        cnt += 1
    pts.append(x / Q)
    # Delta_N(alpha; I_1) = #{n <= N : {n alpha} in I_1} - N log10 2
    dev.append(cnt - n * float(beta))
print(f"q_k={qk} q_k+1={qk1} mu={mu:.4f} m0={m0} X={X} Delta_X={dev[-1]:.3f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.4))
# (a) zoom on lattice points near the endpoint
j0 = round(float(beta) * qk)
lo, hi = (j0 - 1.5) / qk, (j0 + 1.5) / qk
for j in range(j0 - 1, j0 + 2):
    ax1.axvline(j / qk, color="0.75", lw=0.8, zorder=0)
ax1.axvline(float(beta), color="C3", lw=1.4, label=r"endpoint $\log_{10}2$")
sel = [(t, n + 1) for n, t in enumerate(pts) if lo <= t <= hi]
ax1.scatter([t for t, _ in sel], [((n - 1) // qk) + 1 for _, n in sel], s=5, color="C0", label=r"$\{n\alpha\}$, $n \leq mq_k$")
ax1.set_xlim(lo, hi)
ax1.set_xlabel(r"position on the circle (lattice $j/q_k$ in grey)")
ax1.set_ylabel(r"block $m$ containing $n$")
ax1.set_title(r"(a) clusters beside the lattice, $q_k = %d$" % qk, fontsize=10)
ax1.legend(loc="upper right", fontsize=7, frameon=False)
# (b) deviation over the window
ax2.plot(range(1, X + 1), dev, lw=0.5, color="C0")
# the points N = m q_k: there Delta_N = m Delta_{q_k} (Lemma 2.5(c))
ax2.plot([qk * m for m in range(1, m0 + 1)], [dev[qk * m - 1] for m in range(1, m0 + 1)], "o", ms=2.5, color="C3", label=r"$N = mq_k$")
ax2.set_xlabel(r"$N$")
ax2.set_ylabel(r"$\Delta_N(\alpha; [0, \log_{10}2))$")
ax2.set_title(r"(b) linear growth on the window $N \leq m_0q_k$", fontsize=10)
ax2.legend(loc="upper left", fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(out)
print("wrote", out)
