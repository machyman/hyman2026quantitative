#!/usr/bin/env python3
"""c56_rho4_exact.py -- exact value E|A_4| = 2 ln 2 / 27 by computer algebra.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Supplement Section S3.9 [SI:ab-sec:const] (The constants): E|A_4| = E|G_theta(a) - G_theta(-2a)| = 2
    ln 2/27, so the Cauchy scale of digit 4 is rho_4 = (6/pi) E|A_4| = 0.0981
    (Theorem 5.6 [thm:annealed]; Table 1 [tab:annealed], digit 4). G_theta is the function of
    Lemma 5.8 [lem:amplitude].  The control E|A_1| = 1/12 is the third value of
    Lemma 5.8 [lem:amplitude].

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
    Python 3.10+, SymPy (tested with 1.14).

Reproducibility
    Deterministic: no random input.  Exact integer or interval arithmetic throughout.  Exact symbolic
    arithmetic; no floating point in the result.

References
    Dolgopyat and Sarig (2020). Quenched and annealed temporal limit theorems for
        circle rotations. Asterisque 415.
    The amplitude G_theta and the scales rho_d: Lemma 5.8 [lem:amplitude] and Theorem 5.6 [thm:annealed]
    of the paper.

Notes
    Independent by design: it imports nothing from benford_rotations.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence

import sympy as sp

__all__ = ["digit1_amplitude", "digit4_amplitude", "expected_abs", "main"]

T = sp.symbols("theta", positive=True)
ZERO, ONE, HALF, THIRD = sp.Integer(0), sp.Integer(1), sp.Rational(1, 2), sp.Rational(1, 3)
E1_VALUE = sp.Rational(1, 12)
E4_VALUE = 2 * sp.log(2) / 27

# an amplitude takes (phase a, midpoint of its a-interval, sample theta) and returns D(a)
Amplitude = Callable[[sp.Expr, sp.Expr, sp.Rational], sp.Expr]


def _g(v: sp.Expr, v_mid: sp.Expr, t0: sp.Rational) -> sp.Expr:
    # G_theta(v) of Lemma 5.8 [lem:amplitude] on the branch that holds at theta = t0 and v = v_mid
    sample = v_mid.subs(T, t0)
    shift = sp.floor(sample)
    v = v - shift
    if sample - shift < 1 - t0:
        return T * (v - (1 - T) / 2)
    return (T - 1) * (v - (2 - T) / 2)


def digit4_amplitude(a: sp.Expr, a_mid: sp.Expr, t0: sp.Rational) -> sp.Expr:
    """G_theta(a) - G_theta(-2a), the amplitude of digit 4 (phases of log10 4 and log10 5).

    Parameters
    ----------
    a : sympy.Expr
        Phase, linear in theta.
    a_mid : sympy.Expr
        Midpoint of the a-interval, which fixes the branches.
    t0 : sympy.Rational
        Sample theta, which fixes them too.

    Returns
    -------
    sympy.Expr
        Polynomial in theta.

    Examples
    --------
    >>> sp.expand(digit4_amplitude(THIRD, THIRD, HALF))        # -2/3 = 1/3 mod 1: the terms cancel
    0
    >>> sp.expand(digit4_amplitude(HALF, HALF, sp.Rational(1, 4)))      # G(1/2) - G(0)
    theta/2
    """
    return _g(a, a_mid, t0) - _g(-2 * a, -2 * a_mid, t0)


def digit1_amplitude(a: sp.Expr, a_mid: sp.Expr, t0: sp.Rational) -> sp.Expr:
    """G_theta(-a) - G_theta(0), the amplitude of digit 1, whose left endpoint is 0.

    Parameters
    ----------
    a, a_mid, t0
        As in ``digit4_amplitude``.

    Returns
    -------
    sympy.Expr
        Polynomial in theta.

    Examples
    --------
    >>> sp.expand(digit1_amplitude(ONE, sp.Rational(99, 100), HALF))
    0
    >>> sp.expand(digit1_amplitude(HALF, HALF, sp.Rational(1, 4)))
    theta/2
    """
    return _g(-a, -a_mid, t0) + T * (1 - T) / 2


def expected_abs(
    amplitude: Amplitude, kinks: Sequence[sp.Expr], cuts: Sequence[sp.Rational], plant: bool = False
) -> sp.Expr:
    """Exact integral of |D(a)| over a and theta in [0, 1].

    Parameters
    ----------
    amplitude : callable
        D, linear in a between consecutive kinks.
    kinks : sequence of sympy.Expr
        The kinks in a, 0 and 1 included, as functions of theta.
    cuts : sequence of sympy.Rational
        Values of theta, 0 and 1 included, between which the order of the kinks is fixed.
    plant : bool, optional
        Use the same-sign formula everywhere, a fault that the control must catch.

    Returns
    -------
    sympy.Expr
        The value in closed form.

    Raises
    ------
    ValueError
        If fewer than two cuts are given.

    Examples
    --------
    >>> expected_abs(digit1_amplitude, [ZERO, ONE, T], [ZERO, ONE])
    1/12
    >>> expected_abs(digit1_amplitude, [ZERO, ONE, T], [ZERO])
    Traceback (most recent call last):
        ...
    ValueError: need at least the cuts 0 and 1
    """
    if len(cuts) < 2:
        raise ValueError("need at least the cuts 0 and 1")
    total = ZERO
    for low, high in zip(cuts[:-1], cuts[1:], strict=True):
        middle = (low + high) / 2
        ordered = sorted(set(kinks), key=lambda e, at=middle: sp.sympify(e).subs(T, at))
        pieces, roots = [], set()
        for k0, k1 in zip(ordered[:-1], ordered[1:], strict=True):
            if sp.simplify(k0 - k1) == 0:
                continue
            a_mid = (k0 + k1) / 2
            d0, d1 = (sp.expand(amplitude(k, a_mid, middle)) for k in (k0, k1))
            pieces.append((d0, d1, sp.expand(k1 - k0)))
            for d in (d0, d1):
                if d != 0:
                    roots.update(r for r in sp.real_roots(sp.Poly(d, T)) if low < r < high)
        # between consecutive roots every end value keeps its sign
        points = [low, *sorted(roots), high]
        for s0, s1 in zip(points[:-1], points[1:], strict=True):
            sample = (s0 + s1) / 2
            for d0, d1, length in pieces:
                v0, v1 = d0.subs(T, sample), d1.subs(T, sample)
                size = (d0 if v0 >= 0 else -d0) + (d1 if v1 >= 0 else -d1)
                if v0 * v1 >= 0 or plant:
                    area = length * size / 2  # one trapezoid
                else:
                    area = length * (d0**2 + d1**2) / (2 * size)  # two triangles
                total += sp.integrate(sp.cancel(area), (T, s0, s1))
    return sp.simplify(total)


def main(argv: list[str] | None = None) -> int:
    """Print both values in closed form; exit 1 if the check does not come out as required."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plant", action="store_true", help="use a wrong area formula; the check must report FAIL")
    plant = p.parse_args(argv).plant
    # control: digit 1 has the value of Lemma 5.8 [lem:amplitude]
    e1 = expected_abs(digit1_amplitude, [ZERO, ONE, T], [ZERO, ONE], plant)
    # digit 4, Supplement Section S3.9 [SI:ab-sec:const]: the order of the kinks changes at 1/3, 1/2 and 2/3
    e4 = expected_abs(digit4_amplitude, [ZERO, T / 2, HALF, (1 + T) / 2, ONE, 1 - T],
                      [ZERO, THIRD, HALF, 2 * THIRD, ONE], plant)
    difference = sp.simplify(e4 - E4_VALUE)
    rho4 = 6 / sp.pi * e4  # the scale of digit 4 in Theorem 5.6 [thm:annealed] and Table 1 [tab:annealed]
    print("plant =", plant)
    print("E|A_1| =", e1, " (must be 1/12)")
    print("E|A_4| =", e4, "=", sp.N(e4, 15))
    print("E|A_4| - 2 ln(2)/27 =", difference)
    print("rho_4 = (6/pi) E|A_4| =", sp.simplify(rho4), "=", sp.N(rho4, 12))
    passed = e1 == E1_VALUE and difference == 0
    print("RHO4 EXACT CHECK:", "PASS" if passed else "FAIL")
    return 0 if passed != plant else 1  # a planted fault must be caught


if __name__ == "__main__":
    sys.exit(main())
