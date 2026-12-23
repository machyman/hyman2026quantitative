#!/usr/bin/env python3
"""lemmaA_refined.py -- the intermediate main term in the proof of Lemma S1.2 [SI:lem:S-lattice].

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Proof of Supplement Lemma S1.2 [SI:lem:S-lattice](i), steps (a) and (b): the brute-force S(0) of
    lemmaA_exact.py against the refined main term
      M_ref = (|X|/(p1^2 G^2)) sum_{d >= 1} mu(d)/d^2 sum_{n'' >= 1} (1/n'') |Y cap [d n'' p1 G/Qb, d
      n'' p1 G/Qa]|,
    whose distance from S(0) the proof bounds by 20 |X| Lambda^2/(p1^2 G^3).  Qa = p1 + 1, Qb = N.

Method
    Rational arithmetic (Fractions) for M_ref; no truncation in d.

Usage
    python3 -I lemmaA_refined.py [G ...]     default 8 9; the saved log used G = 8 9 10 11 12

Output
    One line per (G, case): the number of pairs, S(0), M_ref, their ratio, the difference and the
    bound with 'ok=True' or 'ok=False'.  Saved log: lemmaA_refined.log.

Runtime
    Seconds for G <= 10; longer for G = 12.

Dependencies
    Python 3.10+ (standard library only); lemmaA_exact.py in the same folder; the package
    benford_rotations in code/.

Reproducibility
    Deterministic: no random input.

References
    Dolgopyat and Sarig (2020). Quenched and annealed temporal limit theorems for
        circle rotations. Asterisque 415.

Notes
    A control, not a proof: the statements are proved in Supplement
    Section S1 [SI:sec:S-uniform-phases].
"""

from __future__ import annotations

import math
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the folder that holds benford_rotations
sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.cli import at_least, exit_status, parser
from lemmaA_exact import CASES, DEN, G_MIN, LAMBDA, Case, one_step_sum

__all__ = ["main", "moebius", "refined_main_term"]


def moebius(n: int) -> list[int]:
    """Moebius function mu(0..n) by a sieve (mu(0) is a placeholder).

    Parameters
    ----------
    n : int
        Limit, at least 1.

    Returns
    -------
    list of int
        Entry d is mu(d).

    Raises
    ------
    ValueError
        If ``n`` is less than 1.

    Examples
    --------
    >>> moebius(10)[1:]
    [1, -1, -1, 0, -1, 1, -1, 0, 0, 1]
    >>> moebius(0)
    Traceback (most recent call last):
        ...
    ValueError: n must be at least 1, got 0
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    mu, prime = [1] * (n + 1), [True] * (n + 1)
    for p in range(2, n + 1):
        if not prime[p]:
            continue
        for k in range(p, n + 1, p):
            if k > p:
                prime[k] = False
            mu[k] = -mu[k]  # one sign change per prime factor
        for k in range(p * p, n + 1, p * p):
            mu[k] = 0  # not squarefree
    return mu


def refined_main_term(case: Case, g: int, n: int) -> Fraction:
    """Main term M_ref in the proof of Lemma S1.2 [SI:lem:S-lattice](i), before the sum over d is completed.

    Parameters
    ----------
    case : Case
        One case of ``lemmaA_exact.CASES``.
    g : int
        Stands for log N.
    n : int
        Largest q.

    Returns
    -------
    fractions.Fraction
        (|X|/(p1^2 G^2)) sum_d mu(d)/d^2 sum_l (1/l) |Y cap [d l p1 G/n, d l p1 G/(p1 + 1)]|.

    Raises
    ------
    ValueError
        If ``g`` is less than 1 or n <= p1.

    Examples
    --------
    >>> total, _, _ = one_step_sum(CASES[0], 8, 2980)
    >>> abs(total / float(refined_main_term(CASES[0], 8, 2980)) - 1) < 0.05
    True
    >>> refined_main_term(CASES[0], 8, 20)
    Traceback (most recent call last):
        ...
    ValueError: need g >= 1 and n > p1 = 29, got g = 8, n = 20
    """
    if g < 1 or n <= case.p1:
        raise ValueError(f"need g >= 1 and n > p1 = {case.p1}, got g = {g}, n = {n}")
    y_low, y_high = (Fraction(y, DEN) for y in case.y)
    length_x = Fraction(case.x[1] - case.x[0], DEN)
    top = int(y_high * n / (case.p1 * g)) + 1  # beyond this every window is empty
    mu = moebius(top)
    total = Fraction(0)
    for d in range(1, top + 1):
        if mu[d] == 0:
            continue
        inner = Fraction(0)
        for l2 in range(1, top // d + 1):
            low = max(y_low, Fraction(d * l2 * case.p1 * g, n))
            high = min(y_high, Fraction(d * l2 * case.p1 * g, case.p1 + 1))
            if high > low:
                inner += (high - low) / l2
        total += Fraction(mu[d], d * d) * inner  # Moebius inversion of the coprimality condition
    return length_x * total / (case.p1**2 * g * g)


def main(argv: list[str] | None = None) -> int:
    """Compare S(0) with M_ref for each G; exit 1 if the bound of steps (a) and (b) fails."""
    p = parser(__doc__)
    p.add_argument("g", nargs="*", type=at_least(G_MIN), default=[8, 9])
    args = p.parse_args(argv)
    clean = True
    for g in args.g:
        n = math.floor(math.exp(g))
        for case in CASES[:5]:
            total, _, pairs = one_step_sum(case, g, n)
            reference = float(refined_main_term(case, g, n))
            bound = 20 * (case.x[1] - case.x[0]) / DEN * LAMBDA**2 / (case.p1**2 * g**3)  # steps (a) and (b)
            error = abs(total - reference)
            clean &= error <= bound
            print(f"G={g} N={n} p1={case.p1} sg={case.sigma:+d} tau={case.tau:+d} pairs={pairs} "
                  f"S0={total:.8e} M_ref={reference:.8e} S0/M_ref={total / reference:.5f} "
                  f"|diff|={error:.3e} bound(a)+(b)={bound:.3e} ok={error <= bound}", flush=True)
    return exit_status(clean)


if __name__ == "__main__":
    sys.exit(main())
