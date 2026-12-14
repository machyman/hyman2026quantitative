#!/usr/bin/env python3
"""s12_spectrum_control.py -- exact control for the lower bound on the MAD dimension spectrum.

Paper anchor (hyman2026quantitative v2_5_5)
    Corollary 4.2, the lower bound for kappa_MAD (Section 4).  Let p_k/q_k be a convergent of alpha
    with ||q_k beta|| >= c, beta = log10 2, and m = floor(||q_k beta|| q_{k+1}/q_k).  At N = m q_k
        9 N MAD(N) >= |Delta_N(alpha; beta)| >= m ||q_k beta||,  so  MAD(N) >= ||q_k beta||/(9 q_k),
    and when q_{k+1} >= q_k^(tau-1)/2 this gives log(1/MAD(N))/log N <= kappa + o(1), kappa = 1/(tau-1).
    The exact identity Delta_{m q_k} = m (1 - {q_k beta} - 1[delta_k < 0]) is Lemma 2.5(c).

Method
    alpha = P/Q is a rational with a long continued fraction whose first k+1 partial quotients are
    prescribed, with a_{k+1} = A of size q_k^(tau-2).  {n alpha} = (nP mod Q)/Q, so every digit
    count is an exact integer comparison against T_d = ceil(Q log10 d), with log10 d as a 60-digit
    rational.  MAD(N) = (1/9) sum_d |count_d/N - log10(1+1/d)| is evaluated in exact rational
    arithmetic.

Usage
    python3 -I s12_spectrum_control.py           normal run
    python3 -I s12_spectrum_control.py --plant   planted fault: the sign indicator in Lemma 2.5(c) is
                                                 flipped, and the check must report a violation

Output
    One line per (head, tau): q_k, ||q_k beta||, A, N, MAD against its bound, and the exponent
    log(1/MAD)/log N against kappa; then 'n cases checked; all bounds hold' or 'VIOLATION reported'.
    Saved logs: s12_spectrum_control_output.txt and s12_spectrum_control_planted_output.txt.

Runtime
    Under a minute.

Dependencies
    Python 3.8+, mpmath.

Reproducibility
    Deterministic: no random input.  Exact integer or interval arithmetic throughout.

References
    Khinchin (1964). Continued Fractions. University of Chicago Press.
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.

Notes
    A first planted fault, dropping the factor 9 in the MAD bound, was not caught: the bound is loose by
    more than a factor 9 in these cases, so it could not fail.  Written in session S12 (then
    'Corollary 5.5'); the statement numbers above are those of v2_5_5.
"""
import math
import sys
from fractions import Fraction
from mpmath import mp, log10, floor as mpfloor

mp.dps = 80
PLANT = "--plant" in sys.argv


assert set(sys.argv[1:]) <= {"--plant"}, "the only option is --plant"
def L(x):
    """log10 x rounded down to 60 decimals, as an exact Fraction.

    Parameters
    ----------
    x : int
        Positive integer 1..10.

    Returns
    -------
    fractions.Fraction
        floor(10^60 log10 x)/10^60.
    """
    return Fraction(int(mpfloor(log10(x) * 10 ** 60)), 10 ** 60)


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


def ceil_frac(x):
    """Ceiling of a Fraction, in integer arithmetic.

    Parameters
    ----------
    x : fractions.Fraction
        Rational number.

    Returns
    -------
    int
        ceil(x).
    """
    return -((-x.numerator) // x.denominator)


def main():
    """Run the nine cases (three heads, three values of tau) and print the bounds."""
    bounds = [L(d) for d in range(1, 11)]             # log10 1 = 0, ..., log10 10 = 1
    probs = [bounds[d] - bounds[d - 1] for d in range(1, 10)]
    beta = bounds[1]                                  # log10 2
    heads = [[3, 1, 2, 1, 1, 2], [1, 4, 1, 1, 3, 2], [2, 2, 1, 5, 1, 1]]
    taus = [2.5, 3.0, 3.5]
    ok_all, checked = True, 0
    for head in heads:
        k = len(head)
        qk = convergents(head)[k][1]
        x = qk * beta - (qk * beta).numerator // (qk * beta).denominator
        nrm = min(x, 1 - x)
        for tau in taus:
            # a_{k+1} = A of size q_k^(tau-2), so q_{k+1} is about q_k^(tau-1)
            A = max(2, math.ceil(qk ** (tau - 2)))
            digits = head + [A] + [1, 2, 1, 1, 3] * 6
            conv = convergents(digits)
            P, Q = conv[-1]
            qk1 = conv[k + 1][1]
            # m = floor(||q_k beta|| q_{k+1}/q_k), the largest m of Lemma 2.5(c)
            m = int(nrm * qk1 / qk)
            if m < 1:
                continue
            N = m * qk
            T = [ceil_frac(b * Q) for b in bounds]       # x/Q < b  <=>  x < ceil(bQ) (bQ not an integer)
            counts = [0] * 9
            r = 0
            for n in range(1, N + 1):
                r = (r + P) % Q
                d = 1
                while r >= T[d]:
                    d += 1
                counts[d - 1] += 1
            mad = sum(abs(Fraction(counts[i], N) - probs[i]) for i in range(9)) / 9
            delta1 = counts[0] - N * beta
            # the bound MAD(N) >= ||q_k beta||/(9 q_k) of the proof of Corollary 4.2
            claim = nrm / (9 * qk)
            pk = conv[k][0]
            neg = (Fraction(qk * P, Q) - pk) < 0           # sign of delta_k = q_k alpha - p_k
            ind = (not neg) if PLANT else neg
            # exact count of Lemma 2.5(c)
            exact = m * (1 - x - (1 if ind else 0))         # Lemma 4.5(c)
            # 9 N MAD >= |Delta_N(1)| >= m ||q_k beta||, and the identity itself
            ok = delta1 == exact and 9 * N * mad >= abs(delta1) >= m * nrm and mad >= claim
            ok_all &= ok
            checked += 1
            kappa = 1 / (tau - 1)
            # the exponent log(1/MAD)/log N, compared with kappa = 1/(tau-1)
            expo = math.log(1 / float(mad)) / math.log(N)
            print(f"q_k = {qk}, ||q_k beta|| = {float(nrm):.4f}, tau = {tau}, A = {A}, N = {N}: "
                  f"MAD = {float(mad):.3e} >= bound {float(claim):.3e}: {ok}; "
                  f"log(1/MAD)/log N = {expo:.3f} (kappa = {kappa:.3f})")
    print(f"{checked} cases checked; {'all bounds hold' if ok_all else 'VIOLATION reported'}")


if __name__ == "__main__":
    main()
