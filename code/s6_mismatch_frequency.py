#!/usr/bin/env python3
"""s6_mismatch_frequency.py -- numerical controls for the mismatch lemma (Lemma 3.2).

Paper anchor (hyman2026quantitative v2_5_5)
    Lemma 3.2 (mismatched denominators) and its use in Theorem 3.1.  Under Lebesgue measure on a
    continued-fraction cylinder, the phases ||q_k beta|| are rarely small; the proof bounds the
    expected number of bad indices by a constant plus a fraction of n (eq. (bad-count)) and controls
    the growth of the denominators through the sum in eq. (denominator-tail).  Remark 3.4 quotes the
    frequencies of part 2 (800,000 = 4000 x 200 convergent denominators).

Method
    1. Constant M(s) = sum_a sqrt(a+1) P_s(a), where P_s(a) = (1+s)/((a+s)(a+1+s)) is the conditional law
       of the next partial quotient in a cylinder with q_{k-1}/q_k = s.  For 0 <= s <= 1,
       P_s(a) <= 2/(a(a+1)), so M(s) <= sum_a 2/(a sqrt(a+1)), the sum that the proof of Lemma 3.2
       bounds by 4.42 < 4.5 (eq. (denominator-tail)).  The script evaluates M on a grid of s.
    2. Frequency of mismatch.  For Lebesgue-random alpha (partial quotients sampled from the exact
       conditional law) and beta = log10 2, the frequency of ||q_k beta|| < c over all k, and over the
       indices with a_{k+1} >= 50.  Uniform phases would give 2c.
    3. Joint phases.  The frequency of the box ||q_k log10 d|| < c for d = 2, 3, 7 together
       ((2c)^3 if the three phases were independent and uniform).
    q_k is an exact integer; beta is scaled by 10^400, so the phase error is below q_k 10^-400 < 10^-90
    for the q_k reached here.

Usage
    python3 -I s6_mismatch_frequency.py

Output
    Line 1: sup_s M(s) on the grid s = 0, 0.05, ..., 1.  Lines 2-3, for c = 0.05, 0.01, 0.002: the two
    frequencies of part 2 and the joint box frequency of part 3.  Saved log:
    s6_mismatch_frequency_output.txt.

Runtime
    About 5 to 30 s, depending on the machine.

Dependencies
    Python 3.8+, mpmath.

Reproducibility
    Seed fixed: random.Random(20261115) inside main().

References
    Khinchin (1964). Continued Fractions. University of Chicago Press.
    The conditional law P_s follows from the measure of cylinder sets (Khinchin 1964, Ch. III).

Notes
    The printed target 'needed: < 5.657' (= 2^(5/2)) is the threshold of the draft the script was
    written for (v1_x, session S6).  The current proof of Lemma 3.2 uses the bound 4.5 and
    4.5/2^(5/2) < 0.8; the printed value 2.72 meets both.
"""
import math
import random
from mpmath import mp, log10, floor as mpfloor

mp.dps = 420
SC = 10 ** 400
B = {d: int(mpfloor(log10(d) * SC)) for d in (2, 3, 7)}


def M_of_s(s, terms=200000):
    """M(s) = sum over a >= 1 of sqrt(a+1) P_s(a), with a rigorous tail bound.

    Parameters
    ----------
    s : float
        Ratio q_{k-1}/q_k in [0, 1] that labels the cylinder.
    terms : int, optional
        Number of terms summed exactly (default 200000).

    Returns
    -------
    float
        An upper estimate of M(s): the partial sum plus the tail bound 2(1+s)/sqrt(terms).
    """
    tot = 0.0
    for a in range(1, terms):
        # sqrt(a+1) times the conditional probability P_s(a) of the next partial quotient
        tot += math.sqrt(a + 1) * (1 + s) / ((a + s) * (a + 1 + s))
    tot += 2 * (1 + s) / math.sqrt(terms)       # tail bound: sum_{a>=T} a^{-3/2} <= 2/sqrt(T-1)
    return tot


def sample_a(s, rng):
    """Sample the next partial quotient from its conditional law P(a >= m) = (1+s)/(m+s).

    Parameters
    ----------
    s : float
        Current ratio q_{k-1}/q_k.
    rng : random.Random
        Seeded generator.

    Returns
    -------
    int
        A partial quotient a >= 1, by inversion of the tail function.
    """
    # P(a_{k+1} >= m | cylinder) = (1+s)/(m+s);  invert the tail.
    u = rng.random()
    # invert the tail P(a >= m) = (1+s)/(m+s)
    m = int(((1 + s) / u) - s)                  # largest m with (1+s)/(m+s) >= u
    return max(1, m)


def phase_norm(q, d):
    """||q log10 d||, computed exactly from the scaled integer B[d].

    Parameters
    ----------
    q : int
        Convergent denominator.
    d : int
        Digit 2, 3 or 7.

    Returns
    -------
    float
        Distance from q log10 d to the nearest integer.
    """
    # q log10 d mod 1, in units of 10^-400
    r = (q * B[d]) % SC
    return min(r, SC - r) / SC


def main():
    """Run parts 1-3 and print the frequencies."""
    assert M_of_s(0.0) < 4.5, "M(0) must lie below the bound 4.5 of eq. (denominator-tail)"
    # part 1: the bound behind eq. (denominator-tail) in the proof of Lemma 3.2
    print("1. sup_s M(s):", max(round(M_of_s(i / 20), 4) for i in range(21)),
          " (needed: < 5.657)")

    rng = random.Random(20261115)
    n_alpha, K = 4000, 200
    for c in (0.05, 0.01, 0.002):
        tot = bad = big = bigbad = box = 0
        for _ in range(n_alpha):
            q0, q1 = 0, 1
            # first partial quotient a_1 from the law with s = q_{-1}/q_0 = 0
            a_next = sample_a(0.0, rng)
            for k in range(1, K + 1):
                # q_k = a_k q_{k-1} + q_{k-2}
                q0, q1 = q1, a_next * q1 + q0
                s = q0 / q1
                a_next = sample_a(s, rng)       # this is a_{k+1}
                nrm = phase_norm(q1, 2)
                tot += 1
                # a bad index: ||q_k beta|| < c (the event counted in eq. (bad-count))
                if nrm < c:
                    bad += 1
                    # part 3: the joint box for d = 2, 3, 7
                    if phase_norm(q1, 3) < c and phase_norm(q1, 7) < c:
                        box += 1
                # the same frequency restricted to large next quotients a_{k+1} >= 50
                if a_next >= 50:
                    big += 1
                    if nrm < c:
                        bigbad += 1
        print(f"2. c = {c}: freq(||q_k b||<c) = {bad / tot:.5f} (2c = {2 * c});"
              f" among a_(k+1)>=50: {bigbad / max(big, 1):.5f} ({big} indices)")
        print(f"3. c = {c}: joint box frequency = {box / tot:.2e} ((2c)^3 = {(2 * c) ** 3:.2e})")


if __name__ == "__main__":
    main()
