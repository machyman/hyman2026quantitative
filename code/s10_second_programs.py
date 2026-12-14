#!/usr/bin/env python3
"""s10_second_programs.py -- second programs, by different methods, for the central computed claims.

Paper anchor (hyman2026quantitative v2_5_5)
    A. Continued fractions: Supplement Table S2 (maxima of a_1..a_100 for bases 2, 3, 5, 6, 7, 49, 89, pi,
       e, phi), the survey of bases 2-100 in Supplement Section S7.3, and Corollary S7.14 (phi: a_36 = 106).
    B. Leading digits and MAD: Proposition S7.6 (base 7: MAD(510), the minimum 2.918e-4 at N = 1487,
       MAD(q_7)), Proposition S7.5 (base 2: 0.31), Corollary S7.14 (Fibonacci: 0.2301 at N = 256) and
       Supplement Table S4 (Q_N for 2, phi, e, pi, 7).
    C. E|A_4| and rho_4 (Supplement Section S3.9, Theorem 5.6), with the three values of Lemma 5.8 as
       positive controls.

Method
    Written without reading the first programs.  Each section uses a different library or algorithm
    from the original and compares with the value the manuscript states.
      A. Python's decimal module (correctly rounded log10, exp, sqrt) at 450 digits, an enclosing
         rational interval [x - w, x + w], and Euclid's algorithm on both exact endpoints; only the
         common prefix, minus its last term, is used.  (Original: mpmath interval arithmetic.)
      B. No logarithms.  The significand of r^n (or F_n) is carried as an integer interval [lo, hi] of
         about 45 digits, multiplied exactly and rounded outward; a leading digit is accepted only if
         lo and hi agree.  9 N MAD(N) 10^30 is computed in integers from p_d rounded to 30 digits, so
         the relative error of MAD is below 1e-25.  (Original: logarithms.)
      C. Monte Carlo (seeded) and a 4000 x 4000 midpoint grid.  (Original: one quadrature.)

Usage
    python3 -I s10_second_programs.py           normal run: every comparison must agree
    python3 -I s10_second_programs.py --plant   planted faults: every section must report MISMATCH

Output
    One line per comparison ('agree' or 'MISMATCH', computed and stated values), the number that
    agree and, under --plant, 'planted faults caught by section: ... -> PASS'.  Saved logs:
    s10_second_programs_output.txt and s10_second_programs_planted_output.txt.

Runtime
    About 15 s to 3 minutes, depending on the machine.

Dependencies
    Python 3.8+, NumPy.

Reproducibility
    Seed fixed: numpy default_rng(20261119) in section C; sections A and B are exact.

References
    Khinchin (1964). Continued Fractions. University of Chicago Press.
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.

Notes
    Written for Plan item M8.6 against v1_5_2 (session S10).  The 'stated' values come from that draft;
    each is still the value v2_5_5 prints, except a_62 = 1084 of log10 7, which v2_5_5 does not print.
    The comments in the code name the v1_5_2 labels (Table 5, Prop 4.6, Cor 4.8, Table 6, Lemma 6.7).
"""
import sys
from decimal import Decimal, getcontext, ROUND_FLOOR
from fractions import Fraction
import math

import numpy as np

PLANT = "--plant" in sys.argv
assert set(sys.argv[1:]) <= {"--plant"}, "the only option is --plant"
results = []          # (section, label, computed, expected, ok)


def record(section, label, computed, expected, ok):
    """Record one comparison and print it.

    Parameters
    ----------
    section : str
        'A', 'B' or 'C'.
    label : str
        What is compared.
    computed : object
        Value computed here.
    expected : object
        Value stated in the manuscript.
    ok : bool
        Whether they agree.
    """
    results.append((section, label, computed, expected, ok))
    print(f"[{section}] {'agree   ' if ok else 'MISMATCH'} {label}: computed {computed}; stated {expected}")


# ---------------------------------------------------------------------------------- A
def dec_pi(prec):
    """pi by Machin's formula in decimal arithmetic, with guard digits.

    Parameters
    ----------
    prec : int
        Number of significant digits wanted.

    Returns
    -------
    decimal.Decimal
        pi to about prec digits.
    """
    getcontext().prec = prec + 20

    def arctan_inv(x):
        """arctan(1/x) by its Taylor series in decimal arithmetic.

        Parameters
        ----------
        x : int
            Integer argument (5 or 239).

        Returns
        -------
        decimal.Decimal
            arctan(1/x).
        """
        x = Decimal(x)
        x2 = x * x
        term = 1 / x
        total = term
        k = 1
        while True:
            term /= -x2
            t = term / (2 * k + 1)
            if abs(t) < Decimal(10) ** (-(prec + 15)):
                break
            total += t
            k += 1
        return total

    return 4 * (4 * arctan_inv(5) - arctan_inv(239))


def cf_common_prefix(x_dec, w_dec, nterms):
    """Partial quotients shared by both endpoints of [x - w, x + w].

    Parameters
    ----------
    x_dec : decimal.Decimal
        Center of the enclosure.
    w_dec : decimal.Decimal
        Half-width, larger than every rounding error.
    nterms : int
        Number of quotients wanted.

    Returns
    -------
    list of int
        a_0..a_{j-1}: the common prefix with its last term dropped.
    """
    lo = Fraction(x_dec - w_dec)
    hi = Fraction(x_dec + w_dec)

    def cf(f, n):
        """Continued fraction of an exact Fraction by Euclid's algorithm.

        Parameters
        ----------
        f : fractions.Fraction
            Positive rational.
        n : int
            Maximum number of quotients.

        Returns
        -------
        list of int
            [a_0, a_1, ...].
        """
        out = []
        for _ in range(n):
            a = f.numerator // f.denominator
            out.append(a)
            f = f - a
            if f == 0:
                break
            f = 1 / f
        return out

    A, B = cf(lo, nterms + 3), cf(hi, nterms + 3)
    j = 0
    while j < min(len(A), len(B)) and A[j] == B[j]:
        j += 1
    return A[: max(0, j - 1)]


def section_A():
    """Section A: certified continued fractions by exact Euclid on an enclosure."""
    P = 450
    getcontext().prec = P
    # enclosure half-width 10^-430: far above the rounding errors of the 450-digit logarithm
    w = Decimal(10) ** (-(P - 20))      # enclosure half-width: far above the rounding errors

    def log10_of(value):
        """log10 of a Decimal at the working precision P.

        Parameters
        ----------
        value : decimal.Decimal
            Positive number.

        Returns
        -------
        decimal.Decimal
            log10(value).
        """
        getcontext().prec = P
        return value.log10()

    consts = {}
    getcontext().prec = P + 20
    consts["phi"] = (1 + Decimal(5).sqrt()) / 2
    consts["e"] = Decimal(1).exp()
    consts["pi"] = dec_pi(P + 20)

    def max_pos(pq):
        """Maximum of a_1..a_100 and its index.

        Parameters
        ----------
        pq : list of int
            Partial quotients a_0, a_1, ...

        Returns
        -------
        tuple(int, int)
            (max, k) with a_k the first maximum.
        """
        m = max(pq[1:101])
        return m, pq.index(m)          # index k of a_k (a_0 excluded from the max)

    # Table 5 of v1_5_2 (origin: hyman2026quantitative_v1_5_2.tex, Table 5 rows; Cor 4.8 text for phi)
    expected = {2: (42, 22), 3: (89, 50), 5: (42, 23), 89: (81, 40), 6: (278, 8), 7: (4813, 7), 49: (9628, 9),
                "pi": (141, 66), "e": (716, 31), "phi": (106, 36)}
    for key, exp in expected.items():
        if isinstance(key, int):
            x = log10_of(Decimal(key))
        else:
            x = log10_of(consts[key])
        x = x - int(x)                   # fractional part (a_0 = 0)
        if PLANT and key == 2:
            x = x + Decimal(10) ** -20    # planted fault: a wrong input
        # exact Euclid on both endpoints; the common prefix is certified
        pq = cf_common_prefix(x, w, 101)
        assert len(pq) >= 101, (key, len(pq))
        got = max_pos(pq)
        record("A", f"log10 {key}: max of a_1..a_100 and its index", got, exp, got == exp)
    # second large quotient of log10 7 (origin: S4 report / s4_e4 output: a_62 = 1084)
    x = log10_of(Decimal(7)); x -= int(x)
    pq7 = cf_common_prefix(x, w, 101)
    record("A", "log10 7: a_62", pq7[62], 1084, pq7[62] == 1084)

    # survey of n = 2..100 (origin: v1_5_2 Section 7 text and Table 5 footnote; s6_survey_windows output)
    early, late = set(), {}
    for n in range(2, 101):
        if n in (10, 100):
            continue
        x = log10_of(Decimal(n)); x -= int(x)
        pq = cf_common_prefix(x, w, 101)
        q0, q1 = 0, 1                     # q_{-1}, q_0
        for k in range(1, 101):           # pq[k] = a_k; before the update q1 = q_{k-1}
            a = pq[k]
            # a trapping quotient a_{k+1} >= 1000 (Supplement Section S7.3)
            if a >= 1000:
                if q1 <= 10 ** 9:
                    early.add(n)
                else:
                    late[n] = min(late.get(n, q1), q1)
            q0, q1 = q1, a * q1 + q0
    exp_early = {7, 49, 70}
    exp_late = {37, 47, 48, 91, 97}
    record("A", "bases with a_{k+1} >= 1000 at q_k <= 1e9", sorted(early), sorted(exp_early), early == exp_early)
    late_only = {n: v for n, v in late.items() if n not in early}     # the "five more bases" of Section 7
    ok_late = set(late_only) == exp_late and all(v > 10 ** 11 for v in late_only.values())
    record("A", "other bases with a_{k+1} >= 1000, all at q_k > 1e11 (smallest such q_k)",
           {n: f"{v:.2e}" for n, v in sorted(late_only.items())}, sorted(exp_late), ok_late)


# ---------------------------------------------------------------------------------- B
K = 45
T = 10 ** 30
getcontext().prec = 60
# p_d = log10(1 + 1/d) times 10^30, rounded down
PD = [int((Decimal(1) + Decimal(1) / d).log10().scaleb(30).to_integral_value(rounding=ROUND_FLOOR)) for d in range(1, 10)]


def mad_from_counts(c, N):
    """MAD(N) from integer counts, exact up to the 1e-30 rounding of p_d.

    Parameters
    ----------
    c : list of int
        Counts of the nine digits.
    N : int
        Number of terms.

    Returns
    -------
    float
        MAD(N).
    """
    # 9 N MAD(N) 10^30 in integers
    s = sum(abs(c[d] * T - N * PD[d]) for d in range(9))
    return s / (9 * N * T)


def digits_power(r_lo, r_hi, den, nmax):
    """Certified leading digits of r^n for r in [r_lo/den, r_hi/den].

    Parameters
    ----------
    r_lo : int
        Lower numerator of r.
    r_hi : int
        Upper numerator of r.
    den : int
        Common denominator.
    nmax : int
        Last exponent.

    Returns
    -------
    generator of tuple(int, int)
        (n, leading digit of r^n); RuntimeError if a digit is not certified.
    """
    lo = hi = 10 ** (K - 1)
    lim = 10 ** (K + 1)
    for n in range(1, nmax + 1):
        # outward rounding: lo rounds down, hi rounds up
        lo = lo * r_lo // den
        # outward rounding of the upper end: ceiling division
        hi = -(-hi * r_hi // den)
        while lo >= lim:
            lo //= 10
            hi = -(-hi // 10)
        sl, sh = str(lo), str(hi)
        # a leading digit is accepted only if both ends of the interval agree
        if len(sl) != len(sh) or sl[0] != sh[0]:
            raise RuntimeError(f"leading digit not certified at n = {n}")
        yield n, int(sl[0])


def digits_fibonacci(nmax, seed=(1, 1)):
    """Certified leading digits of the Fibonacci numbers by interval recursion.

    Parameters
    ----------
    nmax : int
        Last index.
    seed : tuple(int, int), optional
        (F_1, F_2); (1, 2) is the planted fault.

    Returns
    -------
    generator of tuple(int, int)
        (n, leading digit of F_n); RuntimeError if not certified.
    """
    a_lo = a_hi = seed[0]               # F_1
    b_lo = b_hi = seed[1]               # F_2
    yield 1, int(str(a_lo)[0])
    yield 2, int(str(b_lo)[0])
    lim = 10 ** (K + 1)
    for n in range(3, nmax + 1):
        # F_n = F_{n-1} + F_{n-2} on both ends of the interval
        a_lo, a_hi, b_lo, b_hi = b_lo, b_hi, a_lo + b_lo, a_hi + b_hi
        if b_lo >= lim:
            a_lo //= 10; b_lo //= 10
            a_hi = -(-a_hi // 10); b_hi = -(-b_hi // 10)
        sl, sh = str(b_lo), str(b_hi)
        if len(sl) != len(sh) or sl[0] != sh[0]:
            raise RuntimeError(f"Fibonacci leading digit not certified at n = {n}")
        yield n, int(sl[0])


def q_stat(c, N):
    """Q_N = N sum_d (count_d/N - p_d)^2/p_d in 40-digit decimal arithmetic.

    Parameters
    ----------
    c : list of int
        Counts of the nine digits.
    N : int
        Number of terms.

    Returns
    -------
    float
        Q_N (Supplement Table S4).
    """
    getcontext().prec = 40
    tot = Decimal(0)
    for d in range(9):
        p = (Decimal(1) + Decimal(1) / (d + 1)).log10()
        # Q_N = N sum_d (count_d/N - p_d)^2/p_d (Table S4)
        tot += (Decimal(c[d]) / N - p) ** 2 / p
    return float(N * tot)


def section_B():
    """Section B: leading digits without logarithms, MAD values and the Q_N table."""
    q7 = 2_455_069
    half = q7 // 2
    # base 7 (origin: v1_5_2 Prop 4.6 and S2 report: MAD(510) = 5.985e-4; MAD >= 2.9e-4 on [100, 1227534], minimum 2.918e-4 at N = 1487; MAD(q_7) = 1.6e-7)
    r = 7 if not PLANT else 7
    rl = rh = r * 10 ** 6 + (1 if PLANT else 0)      # planted fault: r = 7.000001
    c = [0] * 9
    mn, argmn, m510, mq7 = 1.0, 0, None, None
    Q7 = {}
    for n, d in digits_power(rl, rh, 10 ** 6, q7):
        c[d - 1] += 1
        if 100 <= n <= half:
            m = mad_from_counts(c, n)
            if m < mn:
                mn, argmn = m, n
        if n == 510:
            m510 = mad_from_counts(c, n)
        if n in (10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6):
            Q7[n] = q_stat(c, n)
    mq7 = mad_from_counts(c, q7)
    record("B", "base 7: MAD(510)", f"{m510:.4e}", "5.985e-4", f"{m510:.4e}" == "5.9854e-04" or abs(m510 - 5.985e-4) < 5e-8)
    record("B", "base 7: min MAD on [100, 1227534] and argmin", (f"{mn:.4e}", argmn), ("2.918e-4", 1487), abs(mn - 2.918e-4) < 5e-8 and argmn == 1487)
    record("B", "base 7: MAD(q_7)", f"{mq7:.2e}", "1.6e-7", abs(mq7 - 1.6e-7) < 5e-9)

    # base 2 (origin: v1_5_2 Theorem B box and Section 1.2: MAD(N) <= 0.31 (log10 N)^2/N on [100, 1e6])
    c = [0] * 9
    sup, argsup = 0.0, 0
    Q2 = {}
    rl = rh = 2 * 10 ** 6 + (3 if PLANT else 0)
    for n, d in digits_power(rl, rh, 10 ** 6, 10 ** 6):
        c[d - 1] += 1
        if n >= 100:
            v = mad_from_counts(c, n) * n / math.log10(n) ** 2
            if v > sup:
                sup, argsup = v, n
        if n in (10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6):
            Q2[n] = q_stat(c, n)
    record("B", "base 2: sup N MAD/(log10 N)^2 on [100, 1e6] (argmax)", (round(sup, 4), argsup), "<= 0.31", sup <= 0.31)

    # Fibonacci (origin: v1_5_2 Cor 4.8(ii): sup N MAD / ln N = 0.2301 at N = 256, <= 0.24 on [100, 1e6])
    c = [0] * 9
    sup, argsup = 0.0, 0
    for n, d in digits_fibonacci(10 ** 6, seed=(1, 2) if PLANT else (1, 1)):
        c[d - 1] += 1
        if n >= 100:
            v = mad_from_counts(c, n) * n / math.log(n)
            if v > sup:
                sup, argsup = v, n
    record("B", "Fibonacci: sup N MAD/ln N on [100, 1e6] (argmax)", (round(sup, 4), argsup), (0.2301, 256), abs(sup - 0.2301) < 5e-5 and argsup == 256)

    # Q_N table (origin: v1_5_2 Table 6, rounded to 3 decimals; 46.44 for base 7 at 1e6)
    getcontext().prec = 80
    phi = (1 + Decimal(5).sqrt()) / 2
    e = Decimal(1).exp()
    pi = dec_pi(70)
    stated = {"2": (0.159, 0.005, 0.002, 0.000), "phi": (0.018, 0.027, 0.001, 0.001),
              "e": (0.061, 0.010, 0.001, 0.000), "pi": (2.901, 0.005, 0.008, 0.007), "7": (0.083, 0.438, 4.338, 46.44)}
    Qs = {"2": Q2, "7": Q7}
    for name, val in (("phi", phi), ("e", e), ("pi", pi)):
        S = 10 ** 60
        r_lo = int((val * S).to_integral_value(rounding=ROUND_FLOOR))
        c = [0] * 9
        Q = {}
        for n, d in digits_power(r_lo, r_lo + 2, S, 10 ** 6):
            c[d - 1] += 1
            if n in (10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6):
                Q[n] = q_stat(c, n)
        Qs[name] = Q
    for name, exp in stated.items():
        got = tuple(Qs[name][10 ** k] for k in (3, 4, 5, 6))
        # tolerance: half a unit in the last printed digit
        ok = all(abs(g - x) <= (0.0051 if x >= 10 else 0.00051) for g, x in zip(got, exp))
        record("B", f"Q_N for base {name} at N = 1e3..1e6", tuple(round(g, 3) for g in got), exp, ok)


# ---------------------------------------------------------------------------------- C
def theta(y):
    """Theta(y) = ({y}^2 - {y})/2 + 1/12.

    Parameters
    ----------
    y : numpy.ndarray
        Argument.

    Returns
    -------
    numpy.ndarray
        Theta(y).
    """
    f = y - np.floor(y)
    return (f * f - f) / 2 + 1 / 12


def G(th, v):
    """G_theta(v) = Theta(theta + v) - Theta(v) (Lemma 5.8).

    Parameters
    ----------
    th : numpy.ndarray
        Resonance phase.
    v : numpy.ndarray
        Endpoint phase.

    Returns
    -------
    numpy.ndarray
        G_theta(v).
    """
    return theta(th + v) - theta(v)


def section_C():
    """Section C: E|A_4| and rho_4 by Monte Carlo and by a midpoint grid."""
    rng = np.random.default_rng(20261119)
    n = 20_000_000
    th = rng.random(n); s = rng.random(n); u = rng.random(n); u2 = rng.random(n)
    # positive controls (Lemma 6.7): 1/24, 1/18, 1/12
    for label, vals, exact in (("E|G(v)|", np.abs(G(th, u)), 1 / 24),
                               ("E|G(v)-G(v')|", np.abs(G(th, u) - G(th, u2)), 1 / 18),
                               ("E|G(v)-G(0)|", np.abs(G(th, u) - G(th, 0.0)), 1 / 12)):
        # Monte Carlo mean and its standard error
        m, se = vals.mean(), vals.std() / math.sqrt(n)
        record("C", f"control {label} (Monte Carlo, n = 2e7)", f"{m:.6f} +/- {se:.6f}", f"{exact:.6f}", abs(m - exact) < 5 * se)
    sign = 1.0 if PLANT else -1.0                     # planted fault: wrong sign between the two endpoint terms
    # A_4 = G(s) - G(-2s): digit 4, phases (s, -2s) (Supplement S3.9)
    A4 = np.abs(G(th, s) + sign * G(th, np.mod(-2 * s, 1.0)))
    m, se = A4.mean(), A4.std() / math.sqrt(n)
    exp = 0.0513442356          # origin: S4 report and code/s4_e1_benford_stable_law.py output (quadrature)
    record("C", "E|A_4| (Monte Carlo)", f"{m:.6f} +/- {se:.6f}", exp, abs(m - exp) < 5 * se)
    # midpoint grid, 4000 x 4000, in blocks
    M = 4000
    g = (np.arange(M) + 0.5) / M
    tot = 0.0
    for i0 in range(0, M, 500):
        TH = g[i0:i0 + 500][:, None]
        S_ = g[None, :]
        tot += np.abs(G(TH, S_) + sign * G(TH, np.mod(-2 * S_, 1.0))).sum()
    # midpoint rule on the 4000 x 4000 grid
    grid = tot / (M * M)
    record("C", "E|A_4| (midpoint grid 4000^2)", f"{grid:.7f}", exp, abs(grid - exp) < 2e-6)
    # rho_4 = (6/pi) E|A_4|
    rho4 = 6 / math.pi * grid
    record("C", "rho_4 = (6/pi) E|A_4|", f"{rho4:.7f}", 0.0980600, abs(rho4 - 0.0980600) < 5e-6)


def main():
    """Run sections A, B and C and print the summary."""
    print("PLANTED-FAULT RUN" if PLANT else "NORMAL RUN")
    section_A()
    section_B()
    section_C()
    bad = [r for r in results if not r[4]]
    by_section = {s: [r for r in results if r[0] == s] for s in "ABC"}
    print(f"\n{len(results) - len(bad)} of {len(results)} comparisons agree")
    if PLANT:
        caught = {s: any(not r[4] for r in rs) for s, rs in by_section.items()}
        print("planted faults caught by section:", caught, "->", "PASS" if all(caught.values()) else "FAIL")


if __name__ == "__main__":
    main()
