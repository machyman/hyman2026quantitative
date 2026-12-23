#!/usr/bin/env python3
"""s7_lemma58_controls.py -- step-by-step Monte Carlo controls for the proof of Lemma 3.2 [lem:mismatch].

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Proof of Lemma 3.2 [lem:mismatch] (mismatched denominators), beta = log10 2: Step 3 (the
    first-moment bound E_C[B_n] <= A + n/4, eq. (bad-count)), the denominator tail P_C(Q_n >= 2^(5n)) <
    0.8^n (from eq. (denominator-tail) and Markov's inequality) and Step 5 (E_C[1{none of E_{k+1..k+n}}
    exp(pi_1 + ... + pi_n)] <= 1).  Remark 3.4 [rem:zero-one-scope] reports that each value is within
    its bound in all three cylinders.

Method
    The proof works inside a continued-fraction cylinder C with (q_{k-1}, q_k) = (q', q).  Under
    normalized Lebesgue measure on C the tail [0; a_{k+1}, a_{k+2}, ...] has
    P(a_{k+1} >= m) = (1+s)/(m+s), s = q'/q, and the same law holds at every later step with the
    current ratio s.  The script samples the tail from this exact law and reports, with c = 1/500:
      Step 3  the Monte Carlo mean of B_n (the number of j <= n with ||q_{k+j} beta|| < c) at
              n = 10, 50, 150, and the slope between n = 50 and n = 150 (uniform phases: 2c = 0.004);
      tail    the frequency of q_{k+5} >= 2^25 q_k, against 0.8^5;
      Step 5  the mean of 1{no success} exp(sum pi) at n = 40, with m_i = i + 2 and pi_j the conditional
              probability of E_{k+j}; the estimator is heavy-tailed, so its standard error is printed.
    Cylinders: a generic one and two adversarial ones whose pair (q', q) consists of consecutive
    convergent denominators of beta itself, so that both starting phases are very close to 0.
    Phases are exact: q is a Python integer and beta is scaled by 10^400.

Usage
    python3 -I s7_lemma58_controls.py

Output
    For each cylinder: the starting phases, the Step 3 means and slope, the tail frequency and the
    Step 5 mean with its standard error.  Saved log: s7_lemma58_controls_output.txt.

Runtime
    About 10 s to 3 minutes, depending on the machine.

Dependencies
    Python 3.10+, mpmath; the package benford_rotations in code/.

Reproducibility
    Seed fixed: random.Random(20261115) inside main().

References
    Khinchin (1964). Continued Fractions. University of Chicago Press.

Notes
    The first printed line names the slope 0.24 = 120 c.  The current Step 3 states E_C[B_n] <= A + n/4,
    a weaker bound, so the printed slopes test it as well.  The file name keeps an old lemma number.
"""

from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.cli import exit_status, parser
from benford_rotations.continued import log10_scaled, sample_quotient

__all__ = ["CylinderStatistics", "cylinder_statistics", "main", "phase_norm"]

SEED = 20261115
SCALE = 10**400
BETA = log10_scaled(2, SCALE)
C = 1 / 500  # the constant c of the proof of Lemma 3.2 [lem:mismatch]
STEPS, SAMPLES = 150, 12_000
TAIL_STEP, SURVIVAL_STEP = 5, 40
TAIL_BOUND = 0.8**TAIL_STEP
STANDARD_ERRORS = 5  # a Monte Carlo mean may exceed its bound by this many standard errors


@dataclass(frozen=True)
class CylinderStatistics:
    """Monte Carlo means of the quantities bounded in the steps of the proof of Lemma 3.2 [lem:mismatch]."""

    mean_bad: dict[int, float]
    tail: float
    survival: float
    survival_error: float


def phase_norm(q: int) -> float:
    """||q log10 2||, from 400 decimals of log10 2.

    Parameters
    ----------
    q : int
        Integer below about 10^380.

    Returns
    -------
    float
        Distance to the nearest integer.

    Examples
    --------
    >>> round(phase_norm(10), 6)
    0.0103
    >>> phase_norm(0)
    0.0
    """
    r = (q * BETA) % SCALE
    return min(r, SCALE - r) / SCALE


def cylinder_statistics(
    q_prev: int, q: int, steps: int, samples: int, rng: random.Random
) -> CylinderStatistics:
    """Simulate continuations of the cylinder with consecutive denominators (q_prev, q).

    Parameters
    ----------
    q_prev, q : int
        q_{k-1} and q_k: coprime, 0 < q_prev <= q.
    steps : int
        Number of further denominators, at least 50.
    samples : int
        Number of random continuations.
    rng : random.Random
        Seeded generator.

    Returns
    -------
    CylinderStatistics
        Mean number of bad indices after 10, 50 and ``steps`` steps; frequency of
        q_{k+5} >= 2^25 q_k; mean and standard error of 1{no event} exp(sum pi) after 40 steps.

    Raises
    ------
    ValueError
        If the denominators are not coprime or not in order.

    Examples
    --------
    >>> stats = cylinder_statistics(1, 3, 50, 200, random.Random(1))
    >>> stats.tail <= 0.8**5
    True
    >>> cylinder_statistics(2, 4, 50, 10, random.Random(1))
    Traceback (most recent call last):
        ...
    ValueError: need coprime 0 < q_prev <= q, got 2 and 4
    """
    if not 0 < q_prev <= q or math.gcd(q_prev, q) != 1:
        raise ValueError(f"need coprime 0 < q_prev <= q, got {q_prev} and {q}")
    totals = dict.fromkeys((10, 50, steps), 0)
    tail, first, second = 0, 0.0, 0.0
    for _ in range(samples):
        q0, q1, bad, alive, pi_sum, survival = q_prev, q, 0, True, 0.0, 0.0
        quotient = sample_quotient(q0 / q1, rng)
        for j in range(1, steps + 1):
            q0, q1 = q1, quotient * q1 + q0  # q_{k+j}
            s = q0 / q1
            quotient = sample_quotient(s, rng)  # a_{k+j+1}
            good = phase_norm(q1) >= C  # Step 3 bounds the number of indices that are not good
            bad += not good
            threshold = j + 2  # a slowly growing threshold m_{k+j} for the events of Step 5
            if good:
                pi_sum += (1 + s) / (threshold + s)  # P(a_{k+j+1} >= threshold | past), Step 1(b)
                alive &= quotient < threshold
            if j in totals:
                totals[j] += bad
            if j == TAIL_STEP and q1 >= q * 2 ** (5 * TAIL_STEP):  # eq. (denominator-tail); over-counts slightly
                tail += 1
            if j == SURVIVAL_STEP:
                survival = math.exp(pi_sum) if alive else 0.0  # Step 5: its mean is at most 1
        first += survival
        second += survival * survival
    mean = first / samples
    error = math.sqrt(max(second / samples - mean**2, 0.0) / samples)
    return CylinderStatistics({j: totals[j] / samples for j in totals}, tail / samples, mean, error)


def main(argv: list[str] | None = None) -> int:
    """Print the controls for three cylinders; exit 1 if a bound of the proof is exceeded."""
    parser(__doc__).parse_args(argv)
    rng = random.Random(SEED)
    cylinders = (("generic (q', q) = (1, 3)", 1, 3),
                 ("adversarial (2136, 13301)", 2136, 13301),
                 ("adversarial (325147, 6107016)", 325147, 6107016))
    print(f"c = 1/500; bound slope 0.24; uniform-phase slope {2 * C}")
    clean = True
    for name, q_prev, q in cylinders:
        s = cylinder_statistics(q_prev, q, STEPS, SAMPLES, rng)
        slope = (s.mean_bad[STEPS] - s.mean_bad[50]) / (STEPS - 50)
        clean &= (s.tail <= TAIL_BOUND and slope <= 120 * C
                  and s.survival <= 1 + STANDARD_ERRORS * s.survival_error)
        print(f"{name}: starting phases {phase_norm(q_prev):.2e}, {phase_norm(q):.2e}")
        print("   Step 3  mean B_n:", ", ".join(f"n={m}: {v:.3f}" for m, v in s.mean_bad.items()),
              f"| slope between n=50 and n={STEPS}: {slope:.4f}")
        print(f"   tail    P(Q_5 >= 2^25) ~ {s.tail:.4f}  (bound 0.8^5 = {TAIL_BOUND:.4f})")
        print(f"   Step 5  E[1{{none}} exp(sum pi)] at n = 40 ~ {s.survival:.3f} +/- {s.survival_error:.3f} "
              "(one standard error; bound 1)")
    return exit_status(clean)


if __name__ == "__main__":
    sys.exit(main())
