#!/usr/bin/env python3
"""s12_spectrum_control.py -- exact control for the lower bound on the MAD dimension spectrum.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Corollary 4.2 [cor:spectrum], the lower bound for kappa_MAD (Section 4 [sec:metric-theory]).  Let
    p_k/q_k be a convergent of alpha with ||q_k beta|| >= c, beta = log10 2, and m = floor(||q_k beta||
    q_{k+1}/q_k).  At N = m q_k
        9 N MAD(N) >= |Delta_N(alpha; beta)| >= m ||q_k beta||,  so  MAD(N) >= ||q_k beta||/(9 q_k),
    and when q_{k+1} >= q_k^(tau-1)/2 this gives log(1/MAD(N))/log N <= kappa + o(1), kappa = 1/(tau-1).
    The exact identity Delta_{m q_k} = m (1 - {q_k beta} - 1[delta_k < 0]) is
    Lemma 2.5 [lem:lattice-lower](c).

Method
    alpha = P/Q is a rational with a long continued fraction whose first k+1 partial quotients are
    prescribed, with a_{k+1} = A of size q_k^(tau-2).  {n alpha} = (nP mod Q)/Q, so every digit
    count is an exact integer comparison against T_d = ceil(Q log10 d), with log10 d as a 60-digit
    rational.  MAD(N) = (1/9) sum_d |count_d/N - log10(1+1/d)| is evaluated in exact rational
    arithmetic.

Usage
    python3 -I s12_spectrum_control.py           normal run
    python3 -I s12_spectrum_control.py --plant   planted fault: the sign test on delta_k is
                                                 flipped, and the check must report a violation

Output
    One line per (head, tau): q_k, ||q_k beta||, A, N, MAD against its bound, and the exponent
    log(1/MAD)/log N against kappa; then 'n cases checked; all bounds hold' or 'VIOLATION reported'.
    Saved logs: s12_spectrum_control_output.txt and s12_spectrum_control_planted_output.txt.

Runtime
    Under a minute.

Dependencies
    Python 3.10+, mpmath; the package benford_rotations in code/.

Reproducibility
    Deterministic: no random input.  Exact integer or interval arithmetic throughout.

References
    Khinchin (1964). Continued Fractions. University of Chicago Press.
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.

Notes
    A planted fault that drops the factor 9 in the MAD bound would not be caught: the bound is loose by
    more than a factor 9 in these cases.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.cli import exit_status, parser
from benford_rotations.continued import convergents, distance_to_integer, fractional_part, log10_fraction

__all__ = ["SpectrumCase", "exact_case", "main"]

HEADS = ([3, 1, 2, 1, 1, 2], [1, 4, 1, 1, 3, 2], [2, 2, 1, 5, 1, 1])
TAUS = (2.5, 3.0, 3.5)  # approximation exponents
TAIL = [1, 2, 1, 1, 3] * 6
BOUNDS = [log10_fraction(d) for d in range(1, 11)]  # log10 1 = 0, ..., log10 10 = 1


@dataclass(frozen=True)
class SpectrumCase:
    """One exact case: the size of MAD(N) at N = m q_k beside the bound of Corollary 4.2 [cor:spectrum]."""

    qk: int
    norm: Fraction
    big: int
    n: int
    mad: Fraction
    bound: Fraction
    holds: bool


def _digit_counts(p: int, q: int, n: int) -> list[int]:
    # leading digits of the orbit k p/q: x/q < b exactly when x < ceil(b q), b q not an integer
    cut = [math.ceil(b * q) for b in BOUNDS]
    counts, r = [0] * 9, 0
    for _ in range(n):
        r = (r + p) % q
        d = 1
        while r >= cut[d]:
            d += 1
        counts[d - 1] += 1
    return counts


def exact_case(head: list[int], tau: float, plant: bool = False) -> SpectrumCase | None:
    """Compute MAD(N) exactly at the largest N = m q_k that Lemma 2.5 [lem:lattice-lower](c) allows.

    Parameters
    ----------
    head : list of int
        a_1, ..., a_k.
    tau : float
        Approximation exponent, tau > 2; a_{k+1} is about q_k^(tau - 2).
    plant : bool, optional
        Reverse the sign test on delta_k, a fault that the identity must catch.

    Returns
    -------
    SpectrumCase or None
        The case, or None when no m >= 1 is allowed.

    Raises
    ------
    ValueError
        If ``tau`` is not above 2.

    Examples
    --------
    >>> case = exact_case([3, 1, 2, 1, 1, 2], 2.5)
    >>> case.holds, case.mad >= case.bound
    (True, True)
    >>> exact_case([3, 1, 2, 1, 1, 2], 2.5, plant=True).holds
    False
    """
    if tau <= 2:
        raise ValueError(f"tau must exceed 2, got {tau}")
    k, beta = len(head), BOUNDS[1]
    pk, qk = convergents(head)[k]
    phase = fractional_part(qk * beta)
    norm = distance_to_integer(qk * beta)
    big = max(2, math.ceil(qk ** (tau - 2)))
    chain = convergents([*head, big, *TAIL])
    p, q = chain[-1]
    m = int(norm * chain[k + 1][1] / qk)  # the largest m of Lemma 2.5 [lem:lattice-lower](c)
    if m < 1:
        return None
    n = m * qk
    counts = _digit_counts(p, q, n)
    mad = sum(abs(Fraction(counts[i], n) - (BOUNDS[i + 1] - BOUNDS[i])) for i in range(9)) / 9
    delta = counts[0] - n * beta
    below = Fraction(qk * p, q) - pk < 0  # sign of delta_k = q_k alpha - p_k
    if plant:
        below = not below
    bound = norm / (9 * qk)  # MAD(N) >= ||q_k beta||/(9 q_k), proof of Corollary 4.2 [cor:spectrum]
    identity = delta == m * (1 - phase - (1 if below else 0))  # Lemma 2.5 [lem:lattice-lower](c)
    holds = identity and 9 * n * mad >= abs(delta) >= m * norm and mad >= bound
    return SpectrumCase(qk, norm, big, n, mad, bound, holds)


def main(argv: list[str] | None = None) -> int:
    """Print the nine cases; exit 1 if a bound fails (with --plant: if none does)."""
    args = parser(__doc__, plant=True).parse_args(argv)
    cases = [(tau, exact_case(head, tau, args.plant)) for head in HEADS for tau in TAUS]
    cases = [(tau, case) for tau, case in cases if case is not None]
    for tau, c in cases:
        # the decay exponent of MAD, which tends to kappa = 1/(tau - 1) along such N
        exponent = math.log(1 / float(c.mad)) / math.log(c.n)
        print(f"q_k = {c.qk}, ||q_k beta|| = {float(c.norm):.4f}, tau = {tau}, A = {c.big}, N = {c.n}: "
              f"MAD = {float(c.mad):.3e} >= bound {float(c.bound):.3e}: {c.holds}; "
              f"log(1/MAD)/log N = {exponent:.3f} (kappa = {1 / (tau - 1):.3f})")
    clean = all(case.holds for _, case in cases)
    print(f"{len(cases)} cases checked; {'all bounds hold' if clean else 'VIOLATION reported'}")
    return exit_status(clean, args.plant)


if __name__ == "__main__":
    sys.exit(main())
