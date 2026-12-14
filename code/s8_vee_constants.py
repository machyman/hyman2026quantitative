#!/usr/bin/env python3
"""s8_vee_constants.py -- verification of the numerical constants in the proofs of Sections 3 and 4.

Paper anchor (hyman2026quantitative v2_5_5)
    Proof of Lemma 3.2: sum_a 2/(a sqrt(a+1)) < 4.5 and 4.5/2^(5/2) < 0.8 (eq. (denominator-tail)),
    n 0.8^n <= 2 and the count 120 c (Step 3), the step from E[G] >= W/2 to P(G >= W/4) >= 1/3
    (Step 4), 1/3 - e^-3 > 1/4 and (1 - pi) e^pi <= 1 (Step 5).  Proof of Theorem 3.1:
    q_{k+1} < 2^(5(k+1)) gives log q_{k+1} <= 5k for k >= 3, and floor(x) >= x/2 for x >= 1.
    Corollary 4.2: 2/(1 + 1/kappa) = 2 kappa/(1 + kappa).

Method
    Each inequality is evaluated in mpmath at 30 digits (nsum for the infinite sum).

Usage
    python3 -I s8_vee_constants.py

Output
    One line per check: PASS or FAIL, the quantity, its value and the inequality needed; then
    'n of n checks pass'.  Saved log: s8_vee_constants_output.txt.

Runtime
    Under 1 s.

Dependencies
    Python 3.8+, mpmath.

Reproducibility
    Deterministic: no random input.

References
    Khinchin (1964). Continued Fractions. University of Chicago Press.

Notes
    Written for the VEE protocol against v1_5_1 (session S8), when these were Lemma 5.8, Theorem 5.7
    and Corollary 5.5.  The check '120 c <= 0.24' refers to the slope of that draft; the current
    Step 3 states the weaker bound A + n/4 (eq. (bad-count)).
"""
from mpmath import mp, mpf, nsum, sqrt, exp, log, inf, zeta

mp.dps = 30
checks = []


def check(name, value, ok, need):
    """Record one inequality check and print it.

    Parameters
    ----------
    name : str
        The quantity.
    value : object
        Its value, as printed.
    ok : bool
        Whether the inequality holds.
    need : str
        The inequality the proof needs.
    """
    checks.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name} = {value}   (needs {need})")


# (5.x) E_C[Q_n^{1/2}] per step: sum_{a>=1} 2/(a sqrt(a+1)) < 4.5
# eq. (denominator-tail): E_C[Q_n^(1/2)] <= (sum_a 2/(a sqrt(a+1)))^n
S = nsum(lambda a: 2 / (a * sqrt(a + 1)), [1, inf])
check("sum_a 2/(a sqrt(a+1))", mp.nstr(S, 8), S < 4.5, "< 4.5")
# Markov: P(Q_n >= 2^(5n)) <= (4.5/2^(5/2))^n < 0.8^n
r = mpf("4.5") / mpf(2) ** mpf("2.5")
check("4.5 / 2^(5/2)", mp.nstr(r, 8), r < mpf("0.8"), "< 0.8")
# Step 3: n (0.8)^n <= 2 for all n >= 1
m = max(n * mpf("0.8") ** n for n in range(1, 200))
check("max_n n (0.8)^n", mp.nstr(m, 8), m <= 2, "<= 2")
# Step 3: 120 c with c = 1/500
check("120 c", mp.nstr(mpf(120) / 500, 6), mpf(120) / 500 <= mpf("0.24"), "<= 0.24")
# Step 3: right side with R >= n0: (4/R^2) * R * 3c * 2R = 24 c, summed over 5n dyadic blocks = 120 c n
check("24 c * 5", mp.nstr(24 * 5 * mpf(1) / 500, 6), 24 * 5 * mpf(1) / 500 == mpf(120) / 500, "= 120 c")
# Step 4: E[G] >= W/2 and 0 <= G <= W give P(G >= W/4) >= 1/3: W/2 <= W p + (W/4)(1 - p)
p = mpf(1) / 3
check("W p + (W/4)(1-p) at p = 1/3 (W = 1)", mp.nstr(p + (1 - p) / 4, 6), p + (1 - p) / 4 >= mpf(1) / 2, ">= 1/2")
# Step 5: 1/3 - e^{-3} > 1/4
v = mpf(1) / 3 - exp(-3)
check("1/3 - e^-3", mp.nstr(v, 8), v > mpf(1) / 4, "> 1/4")
# Step 5: (1 - pi) e^pi <= 1 on [0, 1]
mx = max((1 - mpf(t) / 1000) * exp(mpf(t) / 1000) for t in range(0, 1001))
check("max_{0<=pi<=1} (1-pi) e^pi", mp.nstr(mx, 8), mx <= 1, "<= 1")
# Thm 5.7: q_{k+1} < 2^{5(k+1)} implies log q_{k+1} <= 5k for k >= 3
# proof of Theorem 3.1: denominators below 2^(5(k+1)) give log q_{k+1} <= 5k
ok = all(5 * (k + 1) * log(2) <= 5 * k for k in range(3, 1000))
check("5(k+1) log 2 <= 5k for 3 <= k < 1000", ok, ok, "true")
# Thm 5.7: floor(x) >= x/2 for x >= 1 (used with x = c a_{k+1} >= 2)
ok = all(int(mpf(x) / 100) >= mpf(x) / 200 for x in range(100, 100000))
check("floor(x) >= x/2 on [1, 1000)", ok, ok, "true")
# Cor 5.5: dim formula 2/tau with tau = 1 + 1/kappa equals 2 kappa / (1 + kappa)
# Corollary 4.2: 2/tau with tau = 1 + 1/kappa equals 2 kappa/(1 + kappa)
ok = all(abs(2 / (1 + 1 / mpf(k) * 10) - 2 * (mpf(k) / 10) / (1 + mpf(k) / 10)) < mpf(10) ** -25 for k in range(1, 11))
check("2/(1+1/kappa) = 2 kappa/(1+kappa), kappa = 0.1..1", ok, ok, "identity")
print(f"{sum(checks)} of {len(checks)} checks pass")
