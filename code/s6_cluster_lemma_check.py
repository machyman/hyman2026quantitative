#!/usr/bin/env python3
"""s6_cluster_lemma_check.py -- exact check of the cluster identity, Lemma 2.5(c).

Paper anchor (hyman2026quantitative v2_5_5)
    Lemma 2.5(c): let p_k/q_k be a convergent of alpha, delta_k = q_k alpha - p_k, 0 < b < 1, and
    m >= 1 an integer with m <= ||q_k b|| q_{k+1}/q_k.  Then at N = m q_k
        #{1 <= n <= N : {n alpha} in [0, b)} - N b = m (1 - {q_k b} - 1[delta_k < 0]).
    The count 451 of Remark 3.4 is the number of identities this script checks.

Method
    alpha is a rational number with a long random continued fraction (its convergents of index below
    the length are those of any irrational extending it), and b is a 60-digit rational approximation
    of log10 d, d = 2, 3, 7.  For each case the identity is checked at m = 1, 2, m_max/2 and m_max.
    All counts are exact integer arithmetic, so there is no rounding.

Usage
    python3 -I s6_cluster_lemma_check.py

Output
    'cases (alpha, k, b): 116; identities checked: 451; failures: 0', preceded by one FAIL line per
    failure if any.  Saved log: s6_cluster_lemma_check_output.txt.

Runtime
    About 10 s.

Dependencies
    Python 3.8+, mpmath (only to produce 60 digits of log10 d).

Reproducibility
    Seed fixed: random.seed(20261115) inside main().

References
    Khinchin (1964). Continued Fractions. University of Chicago Press.
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.

Notes
    Written as a check of the cluster lemma (then Lemma 4.5(c)); numbers above are those of v2_5_5.
"""
import random
from fractions import Fraction
from mpmath import mp, log10, floor as mpfloor

mp.dps = 80
SCALE = 10 ** 60


def log10_fraction(d):
    """log10 d rounded down to 60 decimals, as an exact Fraction.

    Parameters
    ----------
    d : int
        Digit 2..9.

    Returns
    -------
    fractions.Fraction
        floor(10^60 log10 d)/10^60.
    """
    return Fraction(int(mpfloor(log10(d) * SCALE)), SCALE)


def convergents(digits):
    """Convergents (p_k, q_k) of [0; a_1, a_2, ...].

    Parameters
    ----------
    digits : list of int
        Partial quotients a_1, a_2, ...

    Returns
    -------
    list of tuple(int, int)
        out[k] = (p_k, q_k), k = 0, 1, ...
    """
    p0, q0, p1, q1 = 1, 0, 0, 1          # (p_{-1}, q_{-1}), (p_0, q_0) for [0; a1, ...]
    out = [(p1, q1)]
    for a in digits:
        p0, q0, p1, q1 = p1, q1, a * p1 + p0, a * q1 + q0
        out.append((p1, q1))
    return out                            # out[k] = (p_k, q_k)


def dist_to_int(x):
    """Distance to the nearest integer and fractional part of a positive Fraction.

    Parameters
    ----------
    x : fractions.Fraction
        Positive rational number.

    Returns
    -------
    tuple(Fraction, Fraction)
        (||x||, {x}).
    """
    f = x - (x.numerator // x.denominator)
    return min(f, 1 - f), f


def count_exact(alpha, b, N):
    """Exact count #{1 <= n <= N : {n alpha} in [0, b)} for rational alpha and b.

    Parameters
    ----------
    alpha : fractions.Fraction
        Rotation number P/Q.
    b : fractions.Fraction
        Right endpoint of [0, b).
    N : int
        Number of points.

    Returns
    -------
    int
        The count, by integer comparison r Bd < Bn Q with r = nP mod Q.
    """
    P, Q = alpha.numerator, alpha.denominator
    Bn, Bd = b.numerator, b.denominator
    c, r = 0, 0
    for _ in range(N):
        r += P
        if r >= Q:
            r -= Q
        if r * Bd < Bn * Q:
            c += 1
    return c


def main():
    """Draw 40 random continued fractions and check the identity for d = 2, 3, 7."""
    random.seed(20261115)
    trials = failures = checked = 0
    for trial in range(40):
        k = random.choice([3, 4, 5, 6])
        # small head, one large quotient a_{k+1}, random tail: q_{k+1}/q_k is large
        head = [random.choice([1, 1, 2, 3, 5]) for _ in range(k)]
        big = random.choice([40, 150, 600, 2500])
        tail = [random.choice([1, 2, 3, 4, 7]) for _ in range(25)]
        digits = head + [big] + tail
        conv = convergents(digits)
        # alpha := the last convergent, an exact rational
        alpha = Fraction(conv[-1][0], conv[-1][1])
        pk, qk = conv[k]
        qk1 = conv[k + 1][1]
        # delta_k = q_k alpha - p_k, whose sign enters Lemma 2.5(c)
        delta = qk * alpha - pk
        for d in (2, 3, 7):
            b = log10_fraction(d)
            nrm, frac = dist_to_int(qk * b)
            # m_max = floor(||q_k b|| q_{k+1}/q_k), the largest m that Lemma 2.5(c) allows
            m_max = int(nrm * qk1 / qk)   # floor
            # skip cases with no valid m, or too long to count
            if m_max < 1 or m_max * qk > 400000:
                continue
            trials += 1
            for m in sorted({1, 2, max(1, m_max // 2), m_max}):
                N = m * qk
                # left side of Lemma 2.5(c): count minus N b
                lhs = count_exact(alpha, b, N) - N * b
                # right side: m (1 - {q_k b} - 1[delta_k < 0])
                rhs = m * (1 - frac - (1 if delta < 0 else 0))
                checked += 1
                if lhs != rhs:
                    failures += 1
                    print("FAIL", digits[:k + 1], d, m, float(lhs), float(rhs))
    print(f"cases (alpha, k, b): {trials}; identities checked: {checked}; failures: {failures}")


if __name__ == "__main__":
    main()
