#!/usr/bin/env python3
"""c56_rho4_exact.py -- exact value E|A_4| = 2 ln 2 / 27 by computer algebra.

Paper anchor (hyman2026quantitative v2_5_5)
    Supplement Section S3.9 (The constants): E|A_4| = E|G_theta(a) - G_theta(-2a)| = 2 ln 2/27, so the
    Cauchy scale of digit 4 is rho_4 = (6/pi) E|A_4| = 0.0981 (Theorem 5.6; Table 1, digit 4).
    G_theta is the function of Lemma 5.8.  The control E|A_1| = 1/12 is the third value of Lemma 5.8.

Method
    G_theta(v) = theta (v - (1-theta)/2) on [0, 1-theta) and (theta-1)(v - (2-theta)/2) on [1-theta, 1).
    D(a) = G_theta(a) - G_theta({-2a}) is continuous in a and linear between the kinks
    0, theta/2, 1/2, (1+theta)/2, 1 and 1-theta.  The order of the kinks is constant for theta in each
    of (0,1/3), (1/3,1/2), (1/2,2/3), (2/3,1).  On an a-interval of length len with end values d0, d1,
    the integral of |D| is len (|d0|+|d1|)/2 if d0 d1 >= 0, and len (d0^2+d1^2)/(2(|d0|+|d1|))
    otherwise.  The theta-intervals are split again at the real roots of the end values, so that every
    sign is constant; each piece is then a rational function of theta, integrated exactly by SymPy.

Usage
    python3 -I c56_rho4_exact.py            normal run
    python3 -I c56_rho4_exact.py --plant    planted fault: the opposite-sign formula is replaced by the
                                            same-sign formula, and the check must report FAIL

Output
    Prints E|A_1|, E|A_4| (exact and to 15 digits), E|A_4| - 2 ln 2/27 and rho_4, then
    'RHO4 EXACT CHECK: PASS' or 'FAIL'.  Saved logs: c56_rho4_exact_out.txt (normal run) and
    c56_rho4_exact_out_plant.txt (planted fault, which prints FAIL).

Runtime
    About 2 s.

Dependencies
    Python 3.8+, SymPy (tested with 1.14).

Reproducibility
    Deterministic: no random input.  Exact integer or interval arithmetic throughout.  Exact symbolic arithmetic; no floating point in the result.

References
    Dolgopyat and Sarig (2020). Quenched and annealed temporal limit theorems for
        circle rotations. Asterisque 415.
    The amplitude G_theta and the scales rho_d: Lemma 5.8 and Theorem 5.6 of the paper.

Notes
    Written for check 5 of review round C56; the statement numbers above are those of v2_5_5.
"""
import sys
import sympy as sp

PLANT = "--plant" in sys.argv
assert set(sys.argv[1:]) <= {"--plant"}, "the only option is --plant"
t = sp.symbols("theta", positive=True)
half = sp.Rational(1, 2)


def Gsym(v_expr, t0):
    """Return G_theta(v) as a SymPy expression, with the branch chosen at theta = t0.

    Helper kept for reference; the integrals use the local function Gat of D4 and D1.

    Parameters
    ----------
    v_expr : sympy.Expr
        The argument v as an expression in theta.
    t0 : sympy.Rational
        Sample value of theta that fixes the branch and the integer shift.

    Returns
    -------
    sympy.Expr
        theta (v - (1-theta)/2) or (theta-1)(v - (2-theta)/2), as in Lemma 5.8.
    """
    v0 = v_expr.subs(t, t0)
    v0 = v0 - sp.floor(v0)
    shift = sp.floor(v_expr.subs(t, t0))
    v = v_expr - shift
    if v0 < 1 - t0:
        return t * (v - (1 - t) / 2)
    return (t - 1) * (v - (2 - t) / 2)


def expected_abs(Dfun, kinks, cuts):
    """Integrate |D(a)| over a in [0, 1) and theta in [0, 1), exactly.

    Parameters
    ----------
    Dfun : callable
        D4 or D1: maps (a_expr, a_mid, t0) to D(a) as an expression in theta.
    kinks : list of sympy.Expr
        Points in a (functions of theta) where D changes slope.
    cuts : list of sympy.Rational
        Endpoints of the theta-intervals on which the order of the kinks is fixed.

    Returns
    -------
    sympy.Expr
        The exact value of E|D| for theta and a independent and uniform.
    """
    total = sp.Integer(0)
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        mid = (lo + hi) / 2
        # kinks sorted by their value at the theta-midpoint; the order is fixed on the interval
        ks = sorted(set(kinks), key=lambda e: e.subs(t, mid))
        # end values of D on each a-interval, taken as limits from inside the interval
        pieces = []
        roots = set()
        for k0, k1 in zip(ks[:-1], ks[1:]):
            # skip a-intervals of zero length
            if sp.simplify(k0 - k1) == 0:
                continue
            am = (k0 + k1) / 2
            Dm = lambda a_expr: Dfun(a_expr, am, mid)
            # end values d0 = D(k0), d1 = D(k1); D is linear in a between kinks
            d0, d1 = sp.expand(Dm(k0)), sp.expand(Dm(k1))
            pieces.append((d0, d1, sp.expand(k1 - k0)))
            for d in (d0, d1):
                if d != 0:
                    # real roots in theta where an end value changes sign
                    for r in sp.real_roots(sp.Poly(d, t)):
                        if lo < r < hi:
                            roots.add(r)
        # split the theta-interval at the real roots of the end values: each sign is then constant
        sub = [lo] + sorted(roots) + [hi]
        for s0, s1 in zip(sub[:-1], sub[1:]):
            sm = (s0 + s1) / 2
            for d0, d1, ln in pieces:
                v0, v1 = d0.subs(t, sm), d1.subs(t, sm)
                a0 = d0 if v0 >= 0 else -d0
                a1 = d1 if v1 >= 0 else -d1
                # integral of |D| over a linear piece: trapezoid without a sign change, two triangles with one
                if v0 * v1 >= 0 or PLANT:
                    integrand = ln * (a0 + a1) / 2
                else:
                    integrand = ln * (d0 ** 2 + d1 ** 2) / (2 * (a0 + a1))
                total += sp.integrate(sp.cancel(integrand), (t, s0, s1))
    return sp.simplify(total)


def D4(a_expr, a_mid, t0):
    """D(a) = G_theta(a) - G_theta(-2a) on one a-interval: the amplitude A_4 of digit 4.

    Parameters
    ----------
    a_expr : sympy.Expr
        Point a at which D is evaluated (a kink, as a function of theta).
    a_mid : sympy.Expr
        Midpoint of the a-interval; it fixes the branches of G_theta.
    t0 : sympy.Rational
        Sample theta inside the current theta-interval.

    Returns
    -------
    sympy.Expr
        D(a) as a polynomial in theta, valid on the whole a-interval.
    """
    # branches fixed by the midpoint a_mid of the a-interval at theta = t0
    def Gat(v_expr, v_mid_expr):
        """G_theta(v), with the branch and the integer shift fixed at v_mid and theta = t0.

        Parameters
        ----------
        v_expr : sympy.Expr
            Argument v.
        v_mid_expr : sympy.Expr
            Value of v at the interval midpoint, used to choose the branch.

        Returns
        -------
        sympy.Expr
            G_theta(v) on the chosen branch.
        """
        v0 = v_mid_expr.subs(t, t0)
        shift = sp.floor(v0)
        v = v_expr - shift
        if (v0 - shift) < 1 - t0:
            return t * (v - (1 - t) / 2)
        return (t - 1) * (v - (2 - t) / 2)
    return Gat(a_expr, a_mid) - Gat(-2 * a_expr, -2 * a_mid)


def D1(a_expr, a_mid, t0):
    """Control: D(a) = G_theta({-a}) - G_theta(0), whose mean absolute value is 1/12 (Lemma 5.8).

    Parameters
    ----------
    a_expr : sympy.Expr
        Point a at which D is evaluated.
    a_mid : sympy.Expr
        Midpoint of the a-interval; it fixes the branch.
    t0 : sympy.Rational
        Sample theta inside the current theta-interval.

    Returns
    -------
    sympy.Expr
        D(a) as a polynomial in theta.
    """
    def Gat(v_expr, v_mid_expr):
        """G_theta(v), with the branch and the integer shift fixed at v_mid and theta = t0.

        Parameters
        ----------
        v_expr : sympy.Expr
            Argument v.
        v_mid_expr : sympy.Expr
            Value of v at the interval midpoint.

        Returns
        -------
        sympy.Expr
            G_theta(v) on the chosen branch.
        """
        v0 = v_mid_expr.subs(t, t0)
        shift = sp.floor(v0)
        v = v_expr - shift
        if (v0 - shift) < 1 - t0:
            return t * (v - (1 - t) / 2)
        return (t - 1) * (v - (2 - t) / 2)
    return Gat(-a_expr, -a_mid) - (-t * (1 - t) / 2)


Z, O = sp.Integer(0), sp.Integer(1)
# control: digit 1 must give exactly 1/12 (third value of Lemma 5.8)
E1 = expected_abs(D1, [Z, O, t], [Z, O])
# digit 4: endpoints log10 4 = 2 log10 2 and log10 5 = 1 - log10 2 give the phases (a, -2a)
# (Supplement S3.9); the cuts 1/3, 1/2, 2/3 are where the order of the kinks changes
E4 = expected_abs(D4, [Z, t / 2, half + 0 * t, (1 + t) / 2, O, 1 - t],
                  [Z, sp.Rational(1, 3), half, sp.Rational(2, 3), O])
print("plant =", PLANT)
print("E|A_1| =", E1, " (must be 1/12)")
print("E|A_4| =", E4, "=", sp.N(E4, 15))
print("E|A_4| - 2 ln(2)/27 =", sp.simplify(E4 - 2 * sp.log(2) / 27))
# rho_4 = (6/pi) E|A_4|, the digit-4 scale of Theorem 5.6 and Table 1
print("rho_4 = (6/pi) E|A_4| =", sp.simplify(6 / sp.pi * E4), "=", sp.N(6 / sp.pi * E4, 12))
# PASS needs E|A_1| = 1/12 and E|A_4| = 2 ln 2/27 exactly (Lemma 5.8, Supplement S3.9)
ok = (E1 == sp.Rational(1, 12)) and sp.simplify(E4 - 2 * sp.log(2) / 27) == 0
print("RHO4 EXACT CHECK:", "PASS" if ok else "FAIL")
