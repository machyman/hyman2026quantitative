#!/usr/bin/env python3
"""s6_survey_windows.py -- trapping windows of the integer bases 2 to 100.

Paper anchor (hyman2026quantitative v2_5_5)
    Supplement Section S7.3 (which integer bases are exceptional) and Table S2: among bases 2-100 only 7 and 49 (and 70, with the digits of 7)
    have a partial quotient a_{k+1} >= 1000 at a denominator q_k <= 10^9.  A partial quotient a_{k+1}
    traps the orbit for q_k <= N <= q_{k+1}/2 (Lemma 2.5(a)), so what matters is the pair
    (q_k, a_{k+1}), not the size of a_{k+1} alone.  Criterion (B) is the informal 'trapping base'
    criterion a_k > sqrt(q_k) of Definition S7.1.

Method
    The certified expansions of s6_survey_certified_cf.py.  For each n the script lists
      (A) the pairs with a_{k+1} >= 1000 and q_k <= 10^9 (the window starts below 10^9);
      (B) the pairs with q_k >= 100 and a_{k+1} > sqrt(q_k);
      (C) the pairs with a_{k+1} >= 1000 and q_k > 10^9 (late windows), as they are found.
    Bases n and 10n have the same fractional part of log10, hence the same data.

Usage
    python3 -I s6_survey_windows.py

Output
    The (C) lines, then the lists (A) and (B) as [n: (k, q_k, a_{k+1})].  Saved log:
    s6_survey_windows_output.txt.

Runtime
    Under 1 s.

Dependencies
    Python 3.8+, mpmath.

Reproducibility
    Deterministic: no random input.  Exact integer or interval arithmetic throughout.

References
    Khinchin (1964). Continued Fractions. University of Chicago Press.

Notes
    Written when the criterion was Definition 1.4; the statement numbers above are those of v2_5_5.
"""
import math
from mpmath import iv, mp

iv.dps = 400
TERMS = 100


def cert_cf(x, n):
    """Certified partial quotients of the number enclosed by an interval.

    Parameters
    ----------
    x : mpmath.iv.mpf
        Interval enclosing a positive irrational.
    n : int
        Maximum number of quotients, a_0 included.

    Returns
    -------
    list of int
        [a_0, a_1, ...]: every quotient is the same for all points of the interval.
    """
    out = []
    for _ in range(n):
        # floor of both interval endpoints: accept the quotient only if they agree
        a_lo, a_hi = int(mp.floor(x.a)), int(mp.floor(x.b))
        if a_lo != a_hi:
            break
        out.append(a_lo)
        x = x - a_lo
        if x.a <= 0:
            break
        x = 1 / x
    return out


def main():
    """Survey n = 2..100 and print the lists (A), (B) and (C)."""
    A, B = {}, {}
    for n in range(2, 101):
        if n in (10, 100):
            continue
        pq = cert_cf(iv.log(n) / iv.log(10), TERMS + 1)[1:]
        q0, q1 = 0, 1                       # q_{-1}, q_0
        # pq[k] = a_{k+1} and q1 = q_k: the window [q_k, q_{k+1}/2] of Lemma 2.5(a)
        for k in range(len(pq)):            # pq[k] = a_{k+1}; q1 = q_k
            a = pq[k]
            if a >= 1000 and q1 <= 10 ** 9:
                A.setdefault(n, []).append((k, q1, a))
            # criterion (B): a_{k+1} > sqrt(q_k) (Definition S7.1, informal)
            if q1 >= 100 and a > math.isqrt(q1):
                B.setdefault(n, []).append((k, q1, a))
            # (C): a large quotient whose window starts beyond 10^9
            if a >= 1000 and q1 > 10 ** 9:
                print(f"(C) late window: n = {n}, k = {k}, a_(k+1) = {a}, log10 q_k = {math.log10(q1):.1f}")
            q0, q1 = q1, a * q1 + q0
    assert set(A) == {7, 49, 70}, "the early-window bases must be 7, 49 and 70 (Table S2)"
    print("(A) a_{k+1} >= 1000 with q_k <= 1e9  [n: (k, q_k, a_{k+1})]:")
    for n, v in A.items():
        print("  ", n, v)
    print("(B) q_k >= 100 and a_{k+1} > sqrt(q_k):")
    for n, v in B.items():
        print("  ", n, v)


if __name__ == "__main__":
    main()
