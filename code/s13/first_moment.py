#!/usr/bin/env python3
"""first_moment.py -- first moment of the marked prime resonances (Lemma S1.4).

Paper anchor (hyman2026quantitative v2_5_5)
    Supplement Lemma S1.4 (first moment) and Proposition 5.10: the expected number of prime resonant
    2 <= p <= N with log p/log N in U, xi_p in X and {p beta} in I equals
    (|X|/log N) sum_{p in N^U, {p beta} in I} phi(p)/p^2 (for delta log N > 2).

Method
    (1) The weighted Weyl statement sum_{p <= x, {p beta} in I} phi(p)/p^2 ~ |I| (6/pi^2) ln x, in
        float64 with a totient sieve up to 10^7: Lemma S1.4(i) (the constant) and (ii) (the twisted
        sums stay bounded).
    (2) An exact check of the measure identity at small N: the resonances are counted on the grid
        alpha = (j + 1/2)/M with exact integer arithmetic and compared with the formula.

Usage
    python3 -I first_moment.py

Output
    The differences sum phi(p)/p^2 - c_0 ln x, the ratios over p in (x/100, x] for three arcs and three
    beta, the twisted sums for h = 1, 2, 3, and the grid mean against the exact formula.  Saved log:
    first_moment.log.

Runtime
    About 10 s.

Dependencies
    Python 3.8+, NumPy.

Reproducibility
    Deterministic: no random input.

References
    Dolgopyat and Sarig (2020). Quenched and annealed temporal limit theorems for
        circle rotations. Asterisque 415.
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.

Notes
    Written in session S13 as controls for the proof of the uniform-phase input (finding F1).
"""
import numpy as np, math
from fractions import Fraction as F
from math import gcd

def phi_sieve(n):
    """Euler's totient phi(k) for k = 0..n by a sieve.

    Parameters
    ----------
    n : int
        Upper limit.

    Returns
    -------
    numpy.ndarray
        phi(0..n) as int64.
    """
    phi = np.arange(n+1, dtype=np.int64)
    for p in range(2, n+1):
        if phi[p] == p:
            phi[p::p] -= phi[p::p]//p
    return phi

X = 10**7
phi = phi_sieve(X)
p = np.arange(1, X+1, dtype=np.float64)
w = phi[1:]/p**2
# c0 = 6/pi^2, the intensity of the Poisson limit (Proposition 5.10)
c0 = 6/math.pi**2
print("sum phi(p)/p^2, p<=x, minus c0 ln x:")
cs = np.cumsum(w)
for x in (10**3, 10**4, 10**5, 10**6, 10**7):
    # Lemma S1.4(i): sum_{p <= x} phi(p)/p^2 - c0 ln x stays bounded
    print(f"  x={x:>9d}: sum={cs[x-1]:.6f}  c0 ln x={c0*math.log(x):.6f}  diff={cs[x-1]-c0*math.log(x):.6f}")
for name, beta in (("log10 2", math.log10(2)), ("log10 3", math.log10(3)), ("log10 7", math.log10(7))):
    fr = np.mod(p*beta, 1.0)
    for (a, b) in ((0.0, 0.1), (0.3, 0.8), (0.95, 1.0)):
        ind = (fr >= a) & (fr < b)
        csI = np.cumsum(w*ind)
        row = "  ".join(f"x=1e{k}: {(csI[10**k-1]-csI[10**(k-2)-1])/(cs[10**k-1]-cs[10**(k-2)-1]):.5f}" for k in (3, 5, 7))
        print(f"beta={name} I=[{a},{b}) |I|={b-a:.2f}  ratio over p in (x/100, x]: {row}")
    for h in (1, 2, 3):
        tw = np.cumsum(w*np.exp(2j*np.pi*h*fr))
        # Lemma S1.4(ii): twisted sums sum phi(p) e(h p beta)/p^2 stay bounded
        print(f"   beta={name} h={h}: |sum_(p<=x) phi(p) e(h p beta)/p^2| at x=1e3,1e5,1e7: {abs(tw[10**3-1]):.4f} {abs(tw[10**5-1]):.4f} {abs(tw[10**7-1]):.4f}  (bounded; ln x = 6.9, 11.5, 16.1)")

# (2) exact check of the measure identity at small scale: count resonances on the grid alpha = (j+1/2)/M with exact rationals
def resonant_set(alpha, N, thr):  # thr = 1/(delta ln N) as Fraction; returns list of (p, m)
    """Resonant pairs (q, m) for one alpha: q ||q alpha|| <= thr with gcd(m, q) = 1.

    Helper kept for reference; the grid loop below inlines the same test.

    Parameters
    ----------
    alpha : fractions.Fraction
        Rotation number.
    N : int
        Largest q.
    thr : fractions.Fraction
        Threshold 1/(delta ln N).

    Returns
    -------
    list of tuple(int, int)
        The resonant pairs (q, m).
    """
    out = []
    for q in range(2, N+1):
        m = round(alpha*q)
        if gcd(m, q) == 1 and abs(alpha*q - m)*q <= thr: out.append((q, m))
    return out
N = 60; thr = F(1, 5)       # plays 1/(delta ln N) = 1/5 < 1/2
M = 200000
tot = 0
for j in range(0, M, 1):
    alpha = F(2*j+1, 2*M)
    # fast: only test q with q*||q alpha|| <= thr
    for q in range(2, N+1):
        r = ((2*j+1)*q) % (2*M)           # q*alpha mod 1 = r/(2M)
        d = min(r, 2*M-r)                  # ||q alpha|| = d/(2M)
        # resonance test q ||q alpha|| <= 1/5 in integers: d q 5 <= 2M
        if d*q*5 <= 2*M:
            m = ((2*j+1)*q - (r if r <= M else r-2*M))//(2*M)
            if gcd(m, q) == 1: tot += 1
# exact first moment: sum_q 2 phi(q) thr/q^2
exact = sum(F(2*int(phi[q]), q*q)*thr for q in range(2, N+1))
assert abs(tot / M - float(exact)) < 0.01, "grid mean and exact first moment disagree"
print(f"grid mean #resonant (N={N}, threshold 1/5, grid {M}): {tot/M:.6f}   exact formula sum 2 phi(q) thr/q^2 = {float(exact):.6f}")
