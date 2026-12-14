#!/usr/bin/env python3
"""lemmaA_refined.py -- the intermediate main term in the proof of Lemma S1.2.

Paper anchor (hyman2026quantitative v2_5_5)
    Proof of Supplement Lemma S1.2(i), steps (a) and (b): the brute-force S(0) of lemmaA_exact.py
    against the refined main term
      M_ref = (|X|/(p1^2 G^2)) sum_{d >= 1} mu(d)/d^2 sum_{n'' >= 1} (1/n'') |Y cap [d n'' p1 G/Qb, d n'' p1 G/Qa]|,
    whose distance from S(0) the proof bounds by 20 |X| Lambda^2/(p1^2 G^3).  Qa = p1 + 1, Qb = N.

Method
    Rational arithmetic (Fractions) for M_ref; no truncation in d.

Usage
    cd code/s13 && python3 lemmaA_refined.py G [G ...]     the saved log used G = 8 9 10 11 12
    Run it without -I, from its own folder: it imports brute and DEN from lemmaA_exact.py, and -I
    removes the script's folder from the import path.

Output
    One line per (G, case): the number of pairs, S(0), M_ref, their ratio, the difference and the
    bound with 'ok=True' or 'ok=False'.  Saved log: lemmaA_refined.log.

Runtime
    Seconds for G <= 10; longer for G = 12.

Dependencies
    Python 3.8+ (standard library only); lemmaA_exact.py in the same folder.

Reproducibility
    Deterministic: no random input.

References
    Dolgopyat and Sarig (2020). Quenched and annealed temporal limit theorems for
        circle rotations. Asterisque 415.

Notes
    Written in session S13 as controls for the proof of the uniform-phase input (finding F1).
"""
import sys, math
from fractions import Fraction as F
from lemmaA_exact import brute, DEN

def mobius_upto(n):
    """Moebius function mu(k) for k = 0..n by a sieve.

    Parameters
    ----------
    n : int
        Upper limit.

    Returns
    -------
    list of int
        mu(0..n); mu(0) is unused.
    """
    # Moebius sieve
    mu = [1]*(n+1); isp = [True]*(n+1)
    for p in range(2, n+1):
        if isp[p]:
            for k in range(p, n+1, p):
                if k > p: isp[k] = False
                # one sign change per prime factor
                mu[k] = -mu[k]
            # mu = 0 on integers that are not squarefree
            for k in range(p*p, n+1, p*p): mu[k] = 0
    return mu

def refined(p1, Y, X, G, N, Lam):
    """The refined main term M_ref of the proof of Lemma S1.2, exactly.

    Parameters
    ----------
    p1 : int
        Denominator of the first resonance.
    Y : tuple(int, int)
        Interval Y as integers over DEN.
    X : tuple(int, int)
        Interval X as integers over DEN.
    G : int
        Plays ln N.
    N : int
        Largest q.
    Lam : float
        Lambda (unused in the sum).

    Returns
    -------
    fractions.Fraction
        M_ref.
    """
    ya, yb = F(Y[0], DEN), F(Y[1], DEN); absX = F(X[1]-X[0], DEN)
    Qa, Qb = p1+1, N
    # terms beyond nmax give empty windows
    nmax = int(yb*Qb/(p1*G)) + 1
    mu = mobius_upto(nmax)
    tot = F(0)
    for d in range(1, nmax+1):
        if mu[d] == 0: continue
        inner = F(0)
        for n2 in range(1, nmax//d + 1):
            # the window [d n'' p1 G/Qb, d n'' p1 G/Qa] intersected with Y
            lo = max(ya, F(d*n2*p1*G, Qb)); hi = min(yb, F(d*n2*p1*G, Qa))
            if hi > lo: inner += (hi-lo)/n2
        # sum over d of mu(d)/d^2 times the inner sum: Moebius inversion of the coprimality in Lemma S1.2
        tot += F(mu[d], d*d)*inner
    return absX*tot/(p1*p1*G*G)

if __name__ == "__main__":
    Lam = 2
    cases = [(29, 12, +1, (1, 4), +1, (0, 4)), (29, 12, -1, (0, 4), -1, (2, 4)), (31, 7, +1, (2, 3), -1, (0, 2)),
             (93, 40, -1, (0, 2), +1, (0, 4)), (196, 75, +1, (1, 4), +1, (0, 4))]
    for G in [int(a) for a in sys.argv[1:]]:
        N = int(math.floor(math.exp(G)))
        assert G >= 8, "G must be at least 8 (Lemma S1.2 needs G > 4 Lambda, Lambda = 2)"
        for (p1, m1, sigma, Y, tau, X) in cases:
            # S(0) by brute force (lemmaA_exact.py)
            S0, _, npairs = brute(p1, m1, sigma, Y, tau, X, G, N, (), 0.0)
            Mref = float(refined(p1, Y, X, G, N, Lam))
            absX = (X[1]-X[0])/DEN
            # bound of steps (a) and (b): 20 |X| Lambda^2/(p1^2 G^3)
            bd = 20*absX*Lam**2/(p1*p1*G**3)
            print(f"G={G} N={N} p1={p1} sg={sigma:+d} tau={tau:+d} pairs={npairs} S0={S0:.8e} M_ref={Mref:.8e} "
                  f"S0/M_ref={S0/Mref:.5f} |diff|={abs(S0-Mref):.3e} bound(a)+(b)={bd:.3e} ok={abs(S0-Mref) <= bd}", flush=True)
