#!/usr/bin/env python3
"""mc_marks.py -- Monte Carlo of the marked resonance process for uniform alpha (not a proof).

Paper anchor (hyman2026quantitative v2_5_5)
    Proposition 5.10 and Supplement Theorem S1.1: the prime resonances with their marks
    (log p/log N, xi_p, {p beta_1}, {p beta_2}, {p beta_3}) converge to a Poisson process with intensity
    6/pi^2 times Lebesgue measure; the mean count is 12/(pi^2 delta) and the marks are uniform and
    independent of each other and of the resonances.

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
    Saved log: mc_marks.log.

Runtime
    About 7 s.

Dependencies
    Python 3.8+, NumPy, mpmath.

Reproducibility
    Seed fixed: random.seed(20261120) by default.

References
    Dolgopyat and Sarig (2020). Quenched and annealed temporal limit theorems for
        circle rotations. Asterisque 415.

Notes
    Written in session S13 as controls for the proof of the uniform-phase input (finding F1).
    The chi-square excess of the marks against the uniform law at this finite N is explained by
    mc_marks_exactmean.py.
"""
import random, math, sys
import mpmath
mpmath.mp.dps = 420
SC = 10**400
BETAS = [int(mpmath.floor(mpmath.log10(b)*SC)) for b in (2, 3, 7)]
def frac_mark(q, bi):  # {q*beta} to double precision
    """{q beta} to double precision, from the scaled integer of beta.

    Parameters
    ----------
    q : int
        Resonant denominator.
    bi : int
        Index 0, 1, 2 for log10 2, log10 3, log10 7.

    Returns
    -------
    float
        {q beta}.
    """
    return ((q*BETAS[bi]) % SC)/SC
random.seed(int(sys.argv[1]) if len(sys.argv) > 1 else 20261120)
R = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
assert R >= 1, "samples must be a positive integer"
B = 10**260; N = 10**100; lnN = 100*math.log(10); delta = 0.1; thr = 1/(delta*lnN)
c0 = 6/math.pi**2
counts = []; pts = []   # pts: (sample, u, xi, v2, v3, v7)
for s in range(R):
    A = random.randrange(1, B)
    a, b = A, B
    p0, q0, p1, q1 = 1, 0, 0, 1          # convergents p_{-1}/q_{-1}=1/0, p_0/q_0 = 0/1 (alpha in (0,1))
    a, b = b, a                          # alpha = A/B = 1/(B/A)
    cnt = 0
    while b != 0:
        t = a // b
        a, b = b, a - t*b
        p0, q0, p1, q1 = p1, q1, t*p1 + p0, t*q1 + q0
        if q1 > N: break
        if q1 >= 2:
            # (q alpha - p) B, exact
            num = q1*A - p1*B                  # (q alpha - p) * B, exact
            x = q1*abs(num)/B                  # q ||q alpha||
            # resonance: q ||q alpha|| <= 1/(delta ln N)
            if x <= thr:
                # sign of xi: Dolgopyat and Sarig's convention <<x>> = (-1)^m ((x))
                sgn = (1 if num > 0 else -1)*(1 if p1 % 2 == 0 else -1)
                cnt += 1
                pts.append((s, math.log(q1)/lnN, sgn*x*lnN, frac_mark(q1, 0), frac_mark(q1, 1), frac_mark(q1, 2)))
    counts.append(cnt)
import numpy as np
counts = np.array(counts); P = np.array(pts)
n = len(P)
# Poisson mean (6/pi^2)(2/delta) = 12/(pi^2 delta) (Proposition 5.10)
print(f"samples={R}  resonances={n}  mean count={counts.mean():.4f} (Poisson prediction 12/(pi^2 delta)={12/(math.pi**2*delta):.4f})  var={counts.var():.4f}")
print(f"mean u={P[:,1].mean():.4f} (0.5)  mean xi={P[:,2].mean():.4f} (0)  mean |xi|={np.abs(P[:,2]).mean():.4f} ({1/(2*delta):.1f})  frac xi>0={np.mean(P[:,2]>0):.4f}")
names = ["log10 2", "log10 3", "log10 7"]
for bi in range(3):
    v = P[:, 3+bi]
    hist = np.histogram(v, bins=20, range=(0, 1))[0]
    chi2 = ((hist - n/20)**2/(n/20)).sum()
    fc = [abs(np.exp(2j*np.pi*h*v).mean()) for h in (1, 2, 3, 4)]
    print(f"marks {names[bi]}: chi2(19 dof)={chi2:.1f}  |mean e(h v)| h=1..4: " + " ".join(f"{x:.4f}" for x in fc) + f"   (noise scale 1/sqrt(n)={1/math.sqrt(n):.4f})")
# joint three-phase characters
for hv in ((1, 1, 0), (1, -1, 0), (1, 0, 1), (0, 1, -1), (1, 1, 1), (2, -1, 1), (1, 2, -3)):
    z = np.exp(2j*np.pi*(hv[0]*P[:, 3] + hv[1]*P[:, 4] + hv[2]*P[:, 5])).mean()
    print(f"  joint character h={hv}: |mean|={abs(z):.4f}")
# marks vs points: correlation of e(v) with xi-sign, with |xi|<median, with u<1/2
v = P[:, 3]
for lab, mask in (("xi>0", P[:, 2] > 0), ("|xi|<2.5", np.abs(P[:, 2]) < 2.5), ("u<0.5", P[:, 1] < 0.5)):
    z1 = np.exp(2j*np.pi*v[mask]).mean(); 
    print(f"  marks(log10 2) restricted to {lab}: n={mask.sum()}  |mean e(v)|={abs(z1):.4f}  frac v<0.3={np.mean(v[mask] < 0.3):.4f} (0.3)")
# pair factorial moments: per-sample sums over ordered pairs i != j of e(h1 v_i + h2 v_j), and of indicator products
idx = P[:, 0].astype(int)
order = np.argsort(idx, kind="stable"); starts = np.searchsorted(idx[order], np.arange(R)); ends = np.searchsorted(idx[order], np.arange(R), side="right")
def pair_stat(f1, f2):
    """Mean over samples of sum_{i != j} f1_i f2_j, with its standard error.

    Parameters
    ----------
    f1 : numpy.ndarray
        Values on the resonances (complex).
    f2 : numpy.ndarray
        Values on the resonances (complex).

    Returns
    -------
    tuple(complex, float)
        (mean, standard error).
    """
    vals = np.empty(R, dtype=complex)
    for s in range(R):
        a = f1[order[starts[s]:ends[s]]]; b = f2[order[starts[s]:ends[s]]]
        # sum over ordered pairs i != j: (sum f1)(sum f2) - sum f1 f2
        vals[s] = a.sum()*b.sum() - (a*b).sum()
    return vals.mean(), vals.std()/math.sqrt(R)
lam = 12/(math.pi**2*delta)
for (h1, h2) in ((1, 1), (1, -1), (1, 2), (2, -1), (0, 1)):
    m, se = pair_stat(np.exp(2j*np.pi*h1*v), np.exp(2j*np.pi*h2*v))
    print(f"  pair factorial moment, twist (h1,h2)=({h1},{h2}): |mean|={abs(m):.3f}  s.e.={se:.3f}   (untwisted value ~ lambda^2 = {lam*lam:.1f})")
I1 = (v < 0.3).astype(complex); I2 = ((v >= 0.5) & (v < 0.9)).astype(complex)
m, se = pair_stat(I1, I2); print(f"  pair factorial moment with arcs I1=[0,0.3), I2=[0.5,0.9): {m.real:.3f} +- {se:.3f}  prediction lambda^2 |I1||I2| = {lam*lam*0.3*0.4:.3f}")
m, se = pair_stat(np.ones(n, dtype=complex), np.ones(n, dtype=complex)); print(f"  untwisted pair factorial moment: {m.real:.3f} +- {se:.3f}  prediction lambda^2 = {lam*lam:.3f}")
