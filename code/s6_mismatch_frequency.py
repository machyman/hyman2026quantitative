#!/usr/bin/env python3
"""s6_mismatch_frequency.py -- numerical controls for the mismatch lemma (Lemma 3.2 [lem:mismatch]).

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Lemma 3.2 [lem:mismatch] (mismatched denominators) and its use in Theorem 3.1 [thm:zero-one].  Under
    Lebesgue measure on a continued-fraction cylinder, the phases ||q_k beta|| are rarely small; the
    proof bounds the expected number of bad indices by a constant plus a fraction of n (eq. (bad-count))
    and controls the growth of the denominators through the sum in eq. (denominator-tail).
    Remark 3.4 [rem:zero-one-scope] quotes the frequencies of part 2 (800,000 = 4000 x 200 convergent
    denominators).

Method
    1. Constant M(s) = sum_a sqrt(a+1) P_s(a), where P_s(a) = (1+s)/((a+s)(a+1+s)) is the conditional
       law of the next partial quotient in a cylinder with q_{k-1}/q_k = s.  For 0 <= s <= 1, P_s(a) <=
       2/(a(a+1)), so M(s) <= sum_a 2/(a sqrt(a+1)), the sum that the proof of Lemma 3.2 [lem:mismatch]
       bounds by 4.42 < 4.5 (eq. (denominator-tail)).  The script evaluates M on a grid of s.
    2. Frequency of mismatch.  For Lebesgue-random alpha (partial quotients sampled from the exact
       conditional law) and beta = log10 2, the frequency of ||q_k beta|| < c over all k, and over the
       indices with a_{k+1} >= 50.  Uniform phases would give 2c.
    3. Joint phases.  The frequency of the box ||q_k log10 d|| < c for d = 2, 3, 7 together
       ((2c)^3 if the three phases were independent and uniform).
    q_k is an exact integer; beta is scaled by 10^400, so the phase error is below q_k 10^-400 < 10^-90
    for the q_k reached here.

Usage
    python3 -I s6_mismatch_frequency.py

Output
    Line 1: sup_s M(s) on the grid s = 0, 0.05, ..., 1.  Lines 2-3, for c = 0.05, 0.01, 0.002: the two
    frequencies of part 2 and the joint box frequency of part 3.  Saved log:
    s6_mismatch_frequency_output.txt.

Runtime
    About 5 to 30 s, depending on the machine.

Dependencies
    Python 3.10+, mpmath; the package benford_rotations in code/.

Reproducibility
    Seed fixed: random.Random(20261115) inside main().

References
    Khinchin (1964). Continued Fractions. University of Chicago Press.
    The conditional law P_s follows from the measure of cylinder sets (Khinchin 1964, Ch. III).

Notes
    The printed supremum, 2.72, is far below the bound 4.5 used in the proof: the proof bounds P_s(a)
    uniformly in s.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.cli import exit_status, parser
from benford_rotations.continued import log10_scaled, sample_quotient

__all__ = ["conditional_moment", "main", "mismatch_counts", "phase_norm"]

SEED = 20261115
SCALE = 10**400  # q_k stays below 10^310 here, so a phase is exact to 90 decimals
BETA = {d: log10_scaled(d, SCALE) for d in (2, 3, 7)}
ALPHAS, STEPS = 4000, 200
LARGE_QUOTIENT = 50
LEVELS = (0.05, 0.01, 0.002)
MOMENT_BOUND = 4.5  # eq. (denominator-tail)


def conditional_moment(s: float, terms: int = 200_000) -> float:
    """M(s) = sum_a sqrt(a+1) P_s(a), P_s the law of the next partial quotient.

    Parameters
    ----------
    s : float
        Ratio q_{k-1}/q_k in [0, 1].
    terms : int, optional
        Terms summed; the tail is replaced by its upper bound.

    Returns
    -------
    float
        An upper estimate of M(s).

    Raises
    ------
    ValueError
        If ``s`` is outside [0, 1].

    Examples
    --------
    >>> conditional_moment(0.0) < 4.5
    True
    >>> conditional_moment(1.5)
    Traceback (most recent call last):
        ...
    ValueError: s must lie in [0, 1], got 1.5
    """
    if not 0 <= s <= 1:
        raise ValueError(f"s must lie in [0, 1], got {s}")
    total = sum(math.sqrt(a + 1) * (1 + s) / ((a + s) * (a + 1 + s)) for a in range(1, terms))
    return total + 2 * (1 + s) / math.sqrt(terms)  # tail: sum_{a >= T} a^(-3/2) <= 2/sqrt(T - 1)


def phase_norm(q: int, d: int) -> float:
    """||q log10 d|| for d = 2, 3 or 7, from 400 decimals of log10 d.

    Parameters
    ----------
    q : int
        Integer below about 10^380.
    d : int
        2, 3 or 7.

    Returns
    -------
    float
        Distance to the nearest integer.

    Examples
    --------
    >>> round(phase_norm(10, 2), 6)
    0.0103
    >>> phase_norm(0, 7)
    0.0
    """
    r = (q * BETA[d]) % SCALE
    return min(r, SCALE - r) / SCALE


def mismatch_counts(c: float, alphas: int, steps: int, rng: random.Random) -> dict[str, int]:
    """Count the indices k with ||q_k log10 2|| < c along random continued fractions.

    Parameters
    ----------
    c : float
        Threshold in (0, 1/2).
    alphas, steps : int
        Number of random alpha and of indices k for each.
    rng : random.Random
        Seeded generator.

    Returns
    -------
    dict of str to int
        ``total`` indices; ``bad`` with a small phase; ``large`` with a_{k+1} >= 50; ``large_bad``
        with both; ``box`` with small phases for the digits 2, 3 and 7 together.

    Raises
    ------
    ValueError
        If ``c`` is outside (0, 1/2).

    Examples
    --------
    >>> out = mismatch_counts(0.05, 20, 50, random.Random(1))
    >>> out["total"], 0 < out["bad"] < 200
    (1000, True)
    >>> mismatch_counts(0.7, 1, 1, random.Random(1))
    Traceback (most recent call last):
        ...
    ValueError: c must lie in (0, 1/2), got 0.7
    """
    if not 0 < c < 0.5:
        raise ValueError(f"c must lie in (0, 1/2), got {c}")
    out = dict.fromkeys(("total", "bad", "large", "large_bad", "box"), 0)
    for _ in range(alphas):
        q0, q1 = 0, 1
        quotient = sample_quotient(0.0, rng)
        for _ in range(steps):
            q0, q1 = q1, quotient * q1 + q0
            quotient = sample_quotient(q0 / q1, rng)  # a_{k+1}, given q_{k-1}/q_k
            bad = phase_norm(q1, 2) < c  # the event counted in eq. (bad-count)
            out["total"] += 1
            out["bad"] += bad
            if bad and phase_norm(q1, 3) < c and phase_norm(q1, 7) < c:
                out["box"] += 1
            if quotient >= LARGE_QUOTIENT:
                out["large"] += 1
                out["large_bad"] += bad
    return out


def main(argv: list[str] | None = None) -> int:
    """Print the constant and the frequencies; exit 1 if M(0) reaches 4.5."""
    parser(__doc__).parse_args(argv)
    moments = [conditional_moment(i / 20) for i in range(21)]
    print("1. sup_s M(s):", max(round(m, 4) for m in moments), " (needed: < 4.5)")
    rng = random.Random(SEED)
    for c in LEVELS:
        n = mismatch_counts(c, ALPHAS, STEPS, rng)
        print(f"2. c = {c}: freq(||q_k b||<c) = {n['bad'] / n['total']:.5f} (2c = {2 * c}) "
              f"over {n['total']} indices; "
              f"among a_(k+1)>=50: {n['large_bad'] / max(n['large'], 1):.5f} ({n['large']} indices)")
        print(f"3. c = {c}: joint box frequency = {n['box'] / n['total']:.2e} ((2c)^3 = {(2 * c) ** 3:.2e})")
    return exit_status(max(moments) < MOMENT_BOUND)


if __name__ == "__main__":
    sys.exit(main())
