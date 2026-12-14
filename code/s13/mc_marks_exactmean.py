#!/usr/bin/env python3
"""mc_marks_exactmean.py -- the marks of mc_marks.py against the exact finite-N first moment.

Paper anchor (hyman2026quantitative v2_5_5)
    Supplement Lemma S1.4 (first moment): E #{resonant p : {p beta} in bin} =
    (2/(delta ln N)) sum_{2 <= p <= N, {p beta} in bin} phi(p)/p^2.  This explains the chi-square
    excess of the marks against the uniform law at finite N (Proposition 5.10 is a limit statement).

Method
    The same resonances as mc_marks.py (same seed).  The sum is computed for p <= 10^7 in float64; the
    range 10^7 < p <= N is replaced by its uniform limit (6/pi^2) ln(N/10^7) |bin|, with error
    O(10^-7 log).  Negative control: the rational phase beta = 1/4 must not give uniform marks; the
    exact measure predicts the class weights 1/6, 1/3, 1/6, 1/3 asymptotically.

Usage
    python3 -I mc_marks_exactmean.py

Output
    For beta = log10 2, 3, 7: chi-square against the exact measure and against the uniform law, and the
    h = 1, 2 Fourier sums against their exact predictions; then the beta = 1/4 control.  Saved log:
    mc_marks_exactmean.log.

Runtime
    About 10 s.

Dependencies
    Python 3.8+, NumPy, mpmath.

Reproducibility
    Seed fixed: random.seed(20261120), the seed of mc_marks.py.

References
    Dolgopyat and Sarig (2020). Quenched and annealed temporal limit theorems for
        circle rotations. Asterisque 415.

Notes
    Written in session S13 as controls for the proof of the uniform-phase input (finding F1).
"""
import math, sys, random
import numpy as np
import mpmath
mpmath.mp.dps = 420
SC = 10**400
BET = {2: int(mpmath.floor(mpmath.log10(2)*SC)), 3: int(mpmath.floor(mpmath.log10(3)*SC)), 7: int(mpmath.floor(mpmath.log10(7)*SC))}
random.seed(20261120); R = 20000
B = 10**260; N = 10**100; lnN = 100*math.log(10); delta = 0.1; thr = 1/(delta*lnN); c0 = 6/math.pi**2
qs = []
for s in range(R):
    A = random.randrange(1, B); a, b = B, A
    p0, q0, p1, q1 = 1, 0, 0, 1
    while b != 0:
        t = a // b; a, b = b, a - t*b
        p0, q0, p1, q1 = p1, q1, t*p1 + p0, t*q1 + q0
        if q1 > N: break
        # resonance test, as in mc_marks.py
        if q1 >= 2 and q1*abs(q1*A - p1*B)/B <= thr: qs.append(q1)
n = len(qs)
assert n > 0, "no resonances found"
P = 10**7
# totient sieve up to 10^7
phi = np.arange(P+1, dtype=np.int64)
for p in range(2, P+1):
    if phi[p] == p: phi[p::p] -= phi[p::p]//p
pp = np.arange(2, P+1, dtype=np.float64); w = phi[2:]/pp**2
for b in (2, 3, 7):
    v = np.array([((q*BET[b]) % SC)/SC for q in qs])
    fr = np.mod(pp*math.log10(b), 1.0)
    hw = np.histogram(fr, bins=20, range=(0, 1), weights=w)[0]
    # exact first moment for p <= 10^7 plus the uniform tail (6/pi^2) ln(N/10^7)/20 per bin
    expect = R*(2/(delta*lnN))*(hw + c0*math.log(N/P)/20)
    obs = np.histogram(v, bins=20, range=(0, 1))[0]
    # chi-square against the exact finite-N measure and against the uniform law
    chi_exact = ((obs-expect)**2/expect).sum(); chi_unif = ((obs-n/20)**2/(n/20)).sum()
    print(f"beta=log10 {b}: n={n} expected total={expect.sum():.1f}  chi2 vs exact finite-N measure={chi_exact:.1f}  chi2 vs uniform={chi_unif:.1f}  (20 bins)")
    for h in (1, 2):
        # exact prediction of the per-sample Fourier sum (Lemma S1.4(ii))
        pred = (2/(delta*lnN))*np.sum(w*np.exp(2j*np.pi*h*fr))
        ob = np.exp(2j*np.pi*h*v).sum()/R
        print(f"    h={h}: per-sample sum of e(h v): observed {ob.real:+.4f}{ob.imag:+.4f}i   exact prediction {pred.real:+.4f}{pred.imag:+.4f}i   (s.e. about {math.sqrt(n/R/2/R):.4f} per component)")

# Negative control: a RATIONAL phase beta = 1/4 must NOT give uniform marks. The exact first-moment measure predicts
# P(p = r mod 4) proportional to sum_{p = r (4)} phi(p)/p^2; asymptotically the classes 0,1,2,3 have weights 1/6,1/3,1/6,1/3
# (density of phi(p)/p in each class: odd classes (1/4)*8/pi^2, classes 0 and 2 (1/4)*4/pi^2).
res = np.array([q % 4 for q in qs]); obs4 = np.bincount(res, minlength=4)
cls = (np.arange(2, P+1) % 4)
hw4 = np.array([w[cls == r].sum() for r in range(4)])
tail = np.array([1/6, 1/3, 1/6, 1/3])*c0*math.log(N/P)
exp4 = R*(2/(delta*lnN))*(hw4 + tail)
print("negative control beta=1/4: observed class counts", obs4.tolist(), " exact-measure prediction", [round(x, 1) for x in exp4],
      f" chi2 vs prediction={((obs4-exp4)**2/exp4).sum():.1f}  chi2 vs uniform={((obs4-n/4)**2/(n/4)).sum():.1f}")
