#!/usr/bin/env python3
"""lemmaA_exact.py -- brute-force check of the one-step sum of Lemma S1.2.

Paper anchor (hyman2026quantitative v2_5_5)
    Supplement Lemma S1.2 (i) and (ii): for S(gamma) = sum e(q gamma) |K cap J(q, m; tau X)| over coprime
    (q, m) with p1 < q <= N, |S(0) - c0 |X||K| W| <= |X| E_1/(p1^2 G) and |S(gamma)| <= |X| E_2/(p1^2 G).
    bound_R and bound_tw below are E_1 and E_2 of the lemma.

Method
    S(h) = sum over coprime (q, m), p1 < q <= N, of e(h q beta) |K cap J(q, m; tau X)|, with
    K = m1/p1 + sigma Y/(p1^2 G) and J(q, m; tau X) = m/q + (-1)^m tau X/(q^2 G).  G plays the role
    of ln N (G an integer, N = floor(e^G)); Lambda = 1/delta bounds X and Y.  Every interval length is
    an exact integer over the common denominator L = p1^2 q^2 G DEN; floats enter only when the
    lengths are accumulated (math.fsum) and in the twist e(h q beta).  The loop runs over q and over all
    m with J(q, m) near K.  It does not use the lattice parametrization (n, l) of the proof, so it
    checks the statement independently.

Usage
    python3 -I lemmaA_exact.py [G] [first last]     G defaults to 12; first:last selects cases
    The saved log was made with G = 9, 11, 13 (G = 13 for the first five cases only) and 12, in that order.

Output
    For each case: the number of pairs, S(0), the main term c0 |X||Y| W/(p1^2 G), their ratio, the
    difference and the bound with 'ok=True' or 'ok=False'; then for h = 1, 2, 3 the twisted sum and
    its bound.  Saved log: lemmaA_exact.log (four runs).

Runtime
    Seconds for G = 9; minutes for G = 13.

Dependencies
    Python 3.8+ (standard library only).

Reproducibility
    Deterministic: no random input.

References
    Dolgopyat and Sarig (2020). Quenched and annealed temporal limit theorems for
        circle rotations. Asterisque 415.

Notes
    Written in session S13 as controls for the proof of the uniform-phase input (finding F1).
"""
import sys, math
from math import gcd
DEN = 2  # endpoints of X and Y are given as integers over DEN

def brute(p1, m1, sigma, Y, tau, X, G, N, hs, beta):
    """S(0) and |S(h)| by direct enumeration of the coprime pairs (q, m).

    Parameters
    ----------
    p1 : int
        Denominator of the first resonance.
    m1 : int
        Numerator, coprime to p1.
    sigma : int
        Sign +1 or -1 of the window K.
    Y : tuple(int, int)
        Interval Y as integers over DEN.
    tau : int
        Sign +1 or -1 of the windows J.
    X : tuple(int, int)
        Interval X as integers over DEN.
    G : int
        Plays ln N.
    N : int
        Largest q.
    hs : tuple of int
        Twists h for S(h).
    beta : float
        The phase beta of the twist e(h q beta).

    Returns
    -------
    tuple
        (S(0), dict h -> |S(h)|, number of pairs).
    """
    ya, yb = Y; xa, xb = X          # integers over DEN
    ws = []; tw = {h: [0.0, 0.0] for h in hs}; npairs = 0
    p2 = p1*p1
    for q in range(p1+1, N+1):
        q2 = q*q
        L = p2*q2*G*DEN
        # endpoints of K, times the common denominator L
        k1 = m1*p1*q2*G*DEN + sigma*ya*q2
        k2 = m1*p1*q2*G*DEN + sigma*yb*q2
        Klo, Khi = (k1, k2) if k1 <= k2 else (k2, k1)
        rad = xb*p2
        base = q*p2*G*DEN            # (m/q)*L = m*base
        # range of m with J(q, m) within reach of K
        mlo = -((-(Klo - rad))//base); mhi = (Khi + rad)//base
        for m in range(mlo, mhi+1):
            if gcd(m, q) != 1: continue
            # J(q, m; tau X) = m/q + (-1)^m tau X/(q^2 G): the sign alternates with m
            s = tau if m % 2 == 0 else -tau
            a1 = m*base + s*xa*p2; a2 = m*base + s*xb*p2
            if a1 > a2: a1, a2 = a2, a1
            lo = a1 if a1 > Klo else Klo
            hi = a2 if a2 < Khi else Khi
            if hi > lo:
                # |K cap J|, exact over L
                w = (hi - lo)/L
                ws.append(w); npairs += 1
                for h in hs:
                    ang = 2*math.pi*((h*q*beta) % 1.0)
                    tw[h][0] += w*math.cos(ang); tw[h][1] += w*math.sin(ang)
    return math.fsum(ws), {h: math.hypot(*tw[h]) for h in hs}, npairs

def bound_R(p1, G, Lam, absX, D):
    """The bound |X| E_1/(p1^2 G) of Lemma S1.2(i), for one D.

    Parameters
    ----------
    p1 : int
        Denominator of the first resonance.
    G : int
        Plays ln N; G >= 4 Lambda.
    Lam : float
        Lambda >= 1.
    absX : float
        Length |X|.
    D : int
        Integer D >= 1.

    Returns
    -------
    float
        The bound.
    """
    pre = absX/(p1*p1*G)
    return pre*(20*Lam**2/G**2 + (2*Lam**2/G**2 + 3*Lam)/D
                + 2*(Lam*(1 + math.log(D) + math.log(G)) + 2 + Lam*math.log(Lam))/G)

def bound_tw(p1, G, Lam, absX, D, theta):
    """The bound |X| E_2/(p1^2 G) of Lemma S1.2(ii), for one D.

    Parameters
    ----------
    p1 : int
        Denominator of the first resonance.
    G : int
        Plays ln N.
    Lam : float
        Lambda >= 1.
    absX : float
        Length |X|.
    D : int
        Integer D >= 1.
    theta : float
        min_{d <= D} ||d p1 gamma|| > 0.

    Returns
    -------
    float
        The bound.
    """
    return absX/(p1*p1*G)*(16*Lam**2/G**2 + 2*Lam**2/(G**2*theta) + (2*Lam**2/G**2 + 2*Lam)/D)

def nd(x):
    """Distance to the nearest integer.

    Parameters
    ----------
    x : float
        Real number.

    Returns
    -------
    float
        ||x||.
    """
    return abs(x - round(x))

if __name__ == "__main__":
    G = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    N = int(math.floor(math.exp(G)))
    assert G >= 8, "G must be at least 8 (Lemma S1.2 needs G > 4 Lambda, Lambda = 2)"
    # Lambda = 2 (delta = 1/2); c0 = 6/pi^2
    Lam = 2; c0 = 6/math.pi**2; b2 = math.log10(2.0)
    cases = [  # p1, m1, sigma, Y*DEN, tau, X*DEN
        (29, 12, +1, (1, 4), +1, (0, 4)),
        (29, 12, -1, (0, 4), -1, (2, 4)),
        (31, 7, +1, (2, 3), -1, (0, 2)),
        (93, 40, -1, (0, 2), +1, (0, 4)),
        (196, 75, +1, (1, 4), +1, (0, 4)),
        (485, 222, +1, (1, 4), +1, (0, 4)),
    ]
    if len(sys.argv) > 2: cases = cases[int(sys.argv[2]):int(sys.argv[3])]
    print(f"G={G} N={N} Lambda={Lam}", flush=True)
    hs = (1, 2, 3)
    for (p1, m1, sigma, Y, tau, X) in cases:
        assert gcd(p1, m1) == 1
        S0, tw, npairs = brute(p1, m1, sigma, Y, tau, X, G, N, hs, b2)
        absX = (X[1]-X[0])/DEN; absY = (Y[1]-Y[0])/DEN; W = 1 - math.log(p1)/G
        # main term c0 |X||K| W of Lemma S1.2(i), with |K| = |Y|/(p1^2 G)
        main = c0*absX*absY/(p1*p1*G)*W
        Ds = range(1, 300)
        # best D for the bound E_1
        bR = min(bound_R(p1, G, Lam, absX, D) for D in Ds)
        print(f"p1={p1:4d} m1={m1:4d} sg={sigma:+d} tau={tau:+d} Y={Y[0]/DEN}-{Y[1]/DEN} X={X[0]/DEN}-{X[1]/DEN} pairs={npairs:8d} "
              f"S0={S0:.6e} main={main:.6e} S0/main={S0/main:.4f} |S0-main|={abs(S0-main):.3e} bound={bR:.3e} ok={abs(S0-main) <= bR}", flush=True)
        for h in hs:
            best = None; run = 1.0
            for D in Ds:
                # theta = min_{d <= D} ||d h p1 beta||, the quantity of Lemma S1.2(ii)
                run = min(run, nd(h*D*p1*b2))
                bt = bound_tw(p1, G, Lam, absX, D, run)
                if best is None or bt < best[0]: best = (bt, D, run)
            print(f"      h={h}: |S(h)|/S0={tw[h]/S0:.4f}  |S(h)|={tw[h]:.3e} bound={best[0]:.3e} (D={best[1]}, theta={best[2]:.4f}) ok={tw[h] <= best[0]}  ||h p1 beta||={nd(h*p1*b2):.4f}", flush=True)
