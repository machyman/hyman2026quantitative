#!/usr/bin/env python3
"""s11_window_control.py -- exact control for the window argument in the proof of Theorem 3.1(ii).

Paper anchor (hyman2026quantitative v2_5_5)
    Proof of Theorem 3.1(ii) (positive density of large deviations).  Let p_k/q_k be a convergent of
    alpha with a_{k+1} large, beta irrational with ||q_k beta|| >= c and m0 = floor(||q_k beta||
    q_{k+1}/q_k).  For every N = m q_k + r with eta m0 <= m <= m0 and 0 <= r < q_k (r = 0 when m = m0):
        |Delta_N - Delta_{m q_k}| <= 2 max_{r' < q_k} r' D_{r'}(alpha)     (remainder bound)
        |Delta_{m q_k}| >= m ||q_k beta||                                  (Lemma 2.5(c))
        |Delta_N - Delta_{m q_k}| <= k + a_1 + ... + a_k     (Kuipers-Niederreiter, Ch. 2, Thm. 3.4,
                                                              ineq. (3.18), on a block of r < q_k points)
    so |Delta_N| >= eta m0 ||q_k beta|| - 2 max r' D_{r'} on a proportion at least 1 - eta of [1, m0 q_k].
    The 8,434 window points of Remark 3.4 are the points this script checks.

Method
    alpha is a rational with a long continued fraction whose first k+1 quotients are prescribed
    (a_{k+1} large); beta = log10 d, d = 2, 3, 7, as a 60-digit rational; all counts are exact.  The
    quantity max_{r' < q_k} r' D_{r'} is bounded above by the exact maximum over r' < q_k of
    D^+ + D^-, computed from the sorted points.  The exact identity Delta_N = Delta_{m q_k} + R is
    checked at every sampled N, and the three bounds above with it.

Usage
    python3 -I s11_window_control.py           normal run
    python3 -I s11_window_control.py --plant   planted fault: the remainder sums over j = 0..r-1
                                               instead of 1..r, and the identity check must report a
                                               mismatch

Output
    One line per (a_{k+1}, d) with m0, max r'D_{r'} and the guaranteed lower bound on the window, then
    the number of window points checked, the worst identity residual and 'all bounds hold' or
    'MISMATCH reported'.  Saved logs: s11_window_control_output.txt and
    s11_window_control_planted_output.txt.

Runtime
    Several minutes (exact Fraction arithmetic; the slowest script in the repository).

Dependencies
    Python 3.8+, mpmath.

Reproducibility
    Deterministic: no random input.  Exact integer or interval arithmetic throughout.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.
    Khinchin (1964). Continued Fractions. University of Chicago Press.

Notes
    An earlier planted fault (starting point 0 instead of {m q_k alpha}) was not a fault in effect: the
    shift m delta_k is smaller than the distance to beta, so no count changes.  Written in session S11
    (then 'S11 note, Theorem 1'); the statement numbers above are those of v2_5_5.
"""
import sys
from fractions import Fraction
from mpmath import mp, log10, floor as mpfloor

mp.dps = 80
PLANT = "--plant" in sys.argv


assert set(sys.argv[1:]) <= {"--plant"}, "the only option is --plant"
def convergents(digits):
    """Convergents (p_k, q_k) of [0; a_1, a_2, ...].

    Parameters
    ----------
    digits : list of int
        Partial quotients a_1, a_2, ...

    Returns
    -------
    list of tuple(int, int)
        out[k] = (p_k, q_k).
    """
    p0, q0, p1, q1 = 1, 0, 0, 1
    out = [(p1, q1)]
    for a in digits:
        p0, q0, p1, q1 = p1, q1, a * p1 + p0, a * q1 + q0
        out.append((p1, q1))
    return out


def frac(x):
    """Fractional part of a nonnegative Fraction.

    Parameters
    ----------
    x : fractions.Fraction
        Nonnegative rational.

    Returns
    -------
    fractions.Fraction
        {x} in [0, 1).
    """
    return x - (x.numerator // x.denominator)


def max_rD(alpha, qk):
    """max over r < q_k of an upper bound for r D_r(alpha), exactly.

    Parameters
    ----------
    alpha : fractions.Fraction
        Rotation number.
    qk : int
        Convergent denominator q_k.

    Returns
    -------
    fractions.Fraction
        max over r of D^+ + D^-, which bounds r D_r from above.
    """
    best = Fraction(0)
    pts = []
    for r in range(1, qk):
        pts.append(frac(r * alpha))
        s = sorted(pts)
        # extreme discrepancy of r points: max over gaps and runs (exact formula for D_r)
        # D^+ = max_i ((i+1) - r x_(i)) and D^- = max_i (r x_(i) - i), in units of 1/r
        dplus = max(Fraction(i + 1) - r * s[i] for i in range(r))      # r*(i+1)/r - x_i
        dminus = max(r * s[i] - Fraction(i) for i in range(r))
        # r D_r <= D^+ + D^- (extreme discrepancy of r points)
        best = max(best, dplus + dminus)                                 # r*D_r <= dplus + dminus
    return best


def main():
    """Run the three cases and print the window bounds."""
    B = {d: Fraction(int(mpfloor(log10(d) * 10 ** 60)), 10 ** 60) for d in (2, 3, 7)}
    cases = [([2, 1, 3, 1, 2], 400), ([1, 2, 2, 1, 1, 3], 900), ([3, 1, 1, 2, 4], 1500)]
    eta = Fraction(1, 4)
    worst_identity = 0
    checked = 0
    ok_all = True
    for head, big in cases:
        digits = head + [big] + [1, 2, 1, 3, 1, 1, 2] * 4
        conv = convergents(digits)
        alpha = Fraction(*conv[-1])
        k = len(head)
        pk, qk = conv[k]
        qk1 = conv[k + 1][1]
        rD = max_rD(alpha, qk)
        for d, beta in B.items():
            x = frac(qk * beta)
            nrm = min(x, 1 - x)
            # m0 = floor(||q_k beta|| q_{k+1}/q_k): no point crosses beta for n <= m0 q_k
            m0 = int(nrm * qk1 / qk)
            if m0 < 8:
                continue
            # running counts over n = 1..m0*qk
            cnt = 0
            delta_at = {}
            for n in range(1, m0 * qk + 1):
                if frac(n * alpha) < beta:
                    cnt += 1
                if n % qk == 0:
                    # Delta_{m q_k}, stored at the block ends n = m q_k
                    delta_at[n // qk] = cnt - n * beta
            # sample N in the window: every m in [eta m0, m0], r in a spread of residues
            for m in range(max(1, int(eta * m0)), m0 + 1):
                for r in sorted({0, 1, qk // 3, qk // 2, qk - 1}) if m < m0 else [0]:
                    N = m * qk + r
                    c = sum(1 for n in range(1, N + 1) if frac(n * alpha) < beta)
                    dN = c - N * beta
                    xstart = frac(m * qk * alpha)
                    js = range(0, r) if PLANT else range(1, r + 1)
                    # R = count of the r points after m q_k, minus r beta: a block of r < q_k consecutive points
                    R = sum(1 for j in js if frac(xstart + j * alpha) < beta) - r * beta
                    # exact identity Delta_N = Delta_{m q_k} + R (its residual must be 0)
                    ident = dN - delta_at[m] - R
                    worst_identity = max(worst_identity, abs(ident))
                    checked += 1
                    # remainder bound, block bound k + S_k (KN Ch. 2, ineq. (3.18)) and Lemma 2.5(c)
                    ok = (ident == 0) and abs(dN - delta_at[m]) <= 2 * rD and abs(dN - delta_at[m]) <= k + sum(head) \
                        and abs(delta_at[m]) >= m * nrm
                    ok_all &= ok
                    if not ok and checked < 5:
                        print("MISMATCH at", head, big, d, m, r, float(ident))
            # guaranteed lower bound eta m0 ||q_k beta|| - 2 max r' D_{r'} on the window
            lower = eta * m0 * nrm - 2 * rD
            print(f"a_(k+1) = {big}, d = {d}: m0 = {m0}, max r'D_r' = {float(rD):.2f}, "
                  f"guaranteed |Delta_N| >= {float(lower):.2f} on the window")
    print(f"{checked} window points checked; worst |identity residual| = {float(worst_identity)}; "
          f"{'all bounds hold' if ok_all else 'MISMATCH reported'}")


if __name__ == "__main__":
    main()
