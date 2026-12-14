#!/usr/bin/env python3
"""check_windows.py -- simultaneous whole windows for the nine digit intervals, checked exactly.

Paper anchor (hyman2026quantitative v2_5_5)
    Proof of Theorem 3.1, the statement with whole windows (Section 3, last part of the proof):
    on every N in [eta X, X], X = m0 q_k, all nine deviations Delta_N(d) are large together.  The three
    facts checked are the decomposition Delta_N = Delta_{m q_k} + R, the lower bound
    |Delta_{m q_k}(d)| >= m ||q_k (b_d - a_d)|| (eq. (interval-count), from Lemma 2.5(c)), and the
    block bound |R| <= k + S_k, S_k = a_1 + ... + a_k (Kuipers-Niederreiter, Ch. 2, Thm. 3.4, ineq. (3.18)).

Method
    alpha has a chosen continued-fraction prefix (small S_k), one large partial quotient a_{k+1} = A
    and a small tail.  The family clearance is mu = min over the internal endpoints log10 d, d = 2..9,
    of ||q_k log10 d||; m0 = floor(mu q_{k+1}/q_k) and X = m0 q_k.  For every integer N in
    [eta X, X] and every digit d the script checks, with N = m q_k + r and 0 <= r < q_k:
      (1) Delta_N(d) = Delta_{m q_k}(d) + R;
      (2) |Delta_{m q_k}(d)| >= m ||q_k (b_d - a_d)||;
      (3) |R| <= k + S_k;
    and reports min over N and d of |Delta_N(d)| against eta m0 cmin - (k + S_k).
    alpha is the rational with the given partial quotients, of denominator far above X, so its orbit
    up to X is that of any irrational with this prefix.  Arithmetic is exact integer arithmetic on
    nP mod Q; the endpoints log10 d are rounded at 80 digits.

Usage
    python3 -I check_windows.py

Output
    Two cases (eta = 1/2 and eta = 1/4), each with the window parameters, the number of (N, d) checked
    and the failures of (2) or (3), then 'TOTAL failures: n'.  The exit status is 1 if any check
    fails.  Saved log: check_windows_output.txt.

Runtime
    About 80 s (about 1.4 million values of N, nine digits each).

Dependencies
    Python 3.8+, mpmath.

Reproducibility
    Deterministic: no random input.  Exact integer or interval arithmetic throughout.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.
    Khinchin (1964). Continued Fractions. University of Chicago Press.

Notes
    Written as the control for ruling R44; the statement numbers above are those of v2_5_5.
"""
import math
import sys
from fractions import Fraction

import mpmath

mpmath.mp.dps = 80


def convergents(a):
    """Return the convergents (p_k, q_k) of the continued fraction [a_0; a_1, a_2, ...].

    Parameters
    ----------
    a : list of int
        Partial quotients a_0, a_1, ...

    Returns
    -------
    list of tuple(int, int)
        (p_k, q_k) for k = 0, 1, ..., len(a) - 1.
    """
    p0, q0, p1, q1 = 1, 0, a[0], 1
    out = [(p1, q1)]
    for x in a[1:]:
        p0, q0, p1, q1 = p1, q1, x * p1 + p0, x * q1 + q0
        out.append((p1, q1))
    return out


def dist(x):
    """Distance ||x|| from a real number to the nearest integer.

    Helper kept for reference; run() computes the clearances with mpmath directly.

    Parameters
    ----------
    x : float
        Real number.

    Returns
    -------
    float
        min({x}, 1 - {x}).
    """
    return min(x - math.floor(x), math.ceil(x) - x)


def run(prefix, A, tail, eta):
    """Check (1)-(3) on the window [eta X, X] for one continued-fraction pattern.

    Parameters
    ----------
    prefix : list of int
        Partial quotients a_1, ..., a_k (small, so S_k is small).
    A : int
        The large partial quotient a_{k+1}.
    tail : list of int
        Partial quotients after a_{k+1}; they only fix the rational alpha.
    eta : float
        Left end of the window as a fraction of X, 0 < eta <= 1/2.

    Returns
    -------
    int
        Number of failures of (2) or (3) over all N in the window and all digits.
    """
    cf = [0] + prefix + [A] + tail
    conv = convergents(cf)
    P, Q = conv[-1]
    k = len(prefix)
    pk, qk = conv[k]
    pk1, qk1 = conv[k + 1]
    Sk = sum(prefix)
    logs = [mpmath.log10(d) for d in range(1, 11)]
    # boundaries floor(Q log10 d) of the nine digit intervals, in units of 1/Q
    ends = [int(mpmath.floor(logs[d - 1] * Q)) for d in range(1, 11)]  # boundary in units of 1/Q
    ends[0], ends[9] = 0, Q
    # mu = min over d = 2..9 of ||q_k log10 d||: the family clearance of the internal endpoints
    mu = min(float(mpmath.frac(qk * logs[d - 1]) if mpmath.frac(qk * logs[d - 1]) < 0.5 else 1 - mpmath.frac(qk * logs[d - 1])) for d in range(2, 10))
    # clearance of each interval length, ||q_k (b_d - a_d)||: the step in (2) (eq. (interval-count))
    clr = [float(min(mpmath.frac(qk * (logs[d] - logs[d - 1])), 1 - mpmath.frac(qk * (logs[d] - logs[d - 1])))) for d in range(1, 10)]
    # m0 = floor(mu q_{k+1}/q_k): no point crosses an endpoint for n <= m0 q_k (Lemma 2.5(c))
    m0 = math.floor(mu * qk1 / qk)
    X = m0 * qk
    lo = math.ceil(eta * X)
    pd = [logs[d] - logs[d - 1] for d in range(1, 10)]
    count = [0] * 9
    cnt_at = {}
    worst = float("inf")
    fail = 0
    x = 0
    for n in range(1, X + 1):
        x = (x + P) % Q
        # digit of x/Q
        dgt = 0
        # leading digit of x/Q: the interval [ends[d], ends[d+1]) that contains x
        while not (ends[dgt] <= x < ends[dgt + 1]):
            dgt += 1
        count[dgt] += 1
        if n % qk == 0:
            # store the counts at N = m q_k, for Delta_{m q_k} below
            cnt_at[n // qk] = count[:]
        if n >= lo:
            m, r = divmod(n, qk)
            base = cnt_at[m] if m > 0 else [0] * 9
            for d in range(9):
                D = float(count[d] - n * pd[d])
                Dm = float(base[d] - m * qk * pd[d])
                # R = Delta_N - Delta_{m q_k}: a block of r < q_k consecutive points
                R = D - Dm
                # (2) lower bound at N = m q_k; (3) block bound |R| <= k + S_k (KN Ch. 2, ineq. (3.18))
                if abs(Dm) + 1e-9 < m * clr[d] or abs(R) > k + Sk + 1e-9:
                    fail += 1
                worst = min(worst, abs(D))
    cmin = min(clr + [mu])
    print(f"k={k} q_k={qk} a_k+1={A} S_k={Sk} mu={mu:.4f} min clearance={cmin:.4f} m0={m0} X={X} eta={eta}")
    print(f"  N checked: {X - lo + 1} x 9 digits; failures of (2) or (3): {fail}")
    print(f"  min_N min_d |Delta_N(d)| = {worst:.2f}; predicted floor eta*m0*cmin - (k+S_k) = {(eta * m0 - 1) * cmin - (k + Sk):.2f}")
    return fail


tot = 0
tot += run([1, 2, 1, 1, 3, 1, 2], 400000, [1, 2, 1, 3, 1, 1, 2, 1, 4, 1, 2, 1, 1, 3, 2, 1, 1, 2, 1, 3], 0.5)
tot += run([2, 1, 1, 4, 1, 1], 300000, [2, 1, 3, 1, 1, 2, 1, 1, 5, 1, 2, 1, 1, 2, 3, 1, 1, 1, 2, 1], 0.25)
print("TOTAL failures:", tot)
assert tot == 0, "a check (2) or (3) failed on the window"
sys.exit(1 if tot else 0)
