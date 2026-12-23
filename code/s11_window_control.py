#!/usr/bin/env python3
"""s11_window_control.py -- exact control for the window argument in the proof of Theorem 3.1 [thm:zero-one](ii).

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Proof of Theorem 3.1 [thm:zero-one](ii) (positive density of large deviations).  Let p_k/q_k be a
    convergent of alpha with a_{k+1} large, beta irrational with ||q_k beta|| >= c and m0 = floor(||q_k
    beta|| q_{k+1}/q_k).  For every N = m q_k + r with eta m0 <= m <= m0 and 0 <= r < q_k (r = 0 when m
    = m0):
        |Delta_N - Delta_{m q_k}| <= 2 max_{r' < q_k} r' D_{r'}(alpha)     (remainder bound) |Delta_{m
        q_k}| >= m ||q_k beta||                                  (Lemma 2.5 [lem:lattice-lower](c))
        |Delta_N - Delta_{m q_k}| <= k + a_1 + ... + a_k     (Kuipers-Niederreiter, Ch. 2,
                                                              ineq. (3.18), on a block of r < q_k
                                                              points)
    so |Delta_N| >= eta m0 ||q_k beta|| - 2 max r' D_{r'} on a proportion at least 1 - eta of [1, m0
    q_k]. The 8,434 window points of Remark 3.4 [rem:zero-one-scope] are the points this script checks.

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
    Python 3.10+, mpmath; the package benford_rotations in code/.

Reproducibility
    Deterministic: no random input.  Exact integer or interval arithmetic throughout.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.
    Khinchin (1964). Continued Fractions. University of Chicago Press.

Notes
    A planted fault that starts at 0 instead of {m q_k alpha} would not be a fault in effect: the shift
    m delta_k is smaller than the distance to beta, so no count changes.
"""

from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.cli import exit_status, parser
from benford_rotations.continued import convergents, distance_to_integer, fractional_part, log10_fraction

__all__ = ["check_case", "largest_block_discrepancy", "main"]

CASES = (([2, 1, 3, 1, 2], 400), ([1, 2, 2, 1, 1, 3], 900), ([3, 1, 1, 2, 4], 1500))  # (head, a_{k+1})
TAIL = [1, 2, 1, 3, 1, 1, 2] * 4
DIGITS = (2, 3, 7)
ETA = Fraction(1, 4)  # the window is eta m_0 <= m <= m_0
SMALLEST_M0 = 8  # shorter windows have no room for a sample
MISMATCHES_SHOWN = 5


def largest_block_discrepancy(alpha: Fraction, qk: int) -> Fraction:
    """Largest r D_r over 1 <= r < q_k, D_r the extreme discrepancy of {alpha}, ..., {r alpha}.

    Parameters
    ----------
    alpha : fractions.Fraction
        Rotation number.
    qk : int
        Exclusive upper limit for r, at least 2.

    Returns
    -------
    fractions.Fraction
        max_r (D_r^+ + D_r^-) in units of points.

    Raises
    ------
    ValueError
        If ``qk`` is less than 2.

    Examples
    --------
    >>> largest_block_discrepancy(Fraction(2, 5), 3)
    Fraction(6, 5)
    >>> largest_block_discrepancy(Fraction(2, 5), 1)
    Traceback (most recent call last):
        ...
    ValueError: qk must be at least 2, got 1
    """
    if qk < 2:
        raise ValueError(f"qk must be at least 2, got {qk}")
    best, points = Fraction(0), []
    for r in range(1, qk):
        points.append(fractional_part(r * alpha))
        x = sorted(points)
        above = max(Fraction(i + 1) - r * x[i] for i in range(r))  # r D^+ over the sorted points
        below = max(r * x[i] - Fraction(i) for i in range(r))  # r D^-
        best = max(best, above + below)
    return best


def _block_ends(alpha: Fraction, beta: Fraction, qk: int, m0: int) -> dict[int, Fraction]:
    # Delta_{m q_k} for m = 1..m0, by running counts
    count, ends = 0, {}
    for n in range(1, m0 * qk + 1):
        if fractional_part(n * alpha) < beta:
            count += 1
        if n % qk == 0:
            ends[n // qk] = count - n * beta
    return ends


def check_case(
    head: list[int], big: int, d: int, block: Fraction, plant: bool = False
) -> tuple[int, int, Fraction, list[tuple]]:
    """Check Delta_N = Delta_{m q_k} + R and the bounds on both terms over one window.

    Parameters
    ----------
    head : list of int
        a_1, ..., a_k.
    big : int
        The large quotient a_{k+1}.
    d : int
        The interval is [0, log10 d).
    block : fractions.Fraction
        Value of ``largest_block_discrepancy`` for this alpha and q_k.
    plant : bool, optional
        Shift the remainder block by one point, a fault that the identity must catch.

    Returns
    -------
    (int, int, Fraction, list of tuple)
        m_0, the number of N checked, the largest residual of the identity, and the failures
        (m, r, residual).

    Examples
    --------
    >>> alpha = Fraction(*convergents([2, 1, 3, 40, *TAIL])[-1])
    >>> block = largest_block_discrepancy(alpha, 11)
    >>> m0, checked, residual, failures = check_case([2, 1, 3], 40, 2, block)
    >>> checked > 0, residual, failures
    (True, Fraction(0, 1), [])
    >>> len(check_case([2, 1, 3], 40, 2, block, plant=True)[3]) > 0
    True
    """
    chain = convergents([*head, big, *TAIL])
    alpha, k = Fraction(*chain[-1]), len(head)
    qk, qk1 = chain[k][1], chain[k + 1][1]
    beta = log10_fraction(d)
    norm = distance_to_integer(qk * beta)
    m0 = int(norm * qk1 / qk)  # no point crosses beta for n <= m0 q_k, Lemma 2.5 [lem:lattice-lower](c)
    if m0 < SMALLEST_M0:
        return m0, 0, Fraction(0), []
    ends = _block_ends(alpha, beta, qk, m0)
    checked, residual, failures = 0, Fraction(0), []
    for m in range(max(1, int(ETA * m0)), m0 + 1):
        for r in sorted({0, 1, qk // 3, qk // 2, qk - 1}) if m < m0 else [0]:
            n = m * qk + r
            delta = sum(1 for i in range(1, n + 1) if fractional_part(i * alpha) < beta) - n * beta
            start = fractional_part(m * qk * alpha)
            steps = range(0, r) if plant else range(1, r + 1)
            remainder = sum(1 for j in steps if fractional_part(start + j * alpha) < beta) - r * beta
            identity = delta - ends[m] - remainder
            residual = max(residual, abs(identity))
            checked += 1
            gap = abs(delta - ends[m])
            # remainder bound; block bound k + S_k (Kuipers-Niederreiter, Ch. 2, (3.18));
            # Lemma 2.5 [lem:lattice-lower](c)
            if not (identity == 0 and gap <= 2 * block and gap <= k + sum(head) and abs(ends[m]) >= m * norm):
                failures.append((m, r, identity))
    return m0, checked, residual, failures


def main(argv: list[str] | None = None) -> int:
    """Check every window; exit 1 if a bound fails (with --plant: if none does)."""
    args = parser(__doc__, plant=True).parse_args(argv)
    checked, residual, shown, clean = 0, Fraction(0), 0, True
    for head, big in CASES:
        chain = convergents([*head, big, *TAIL])
        qk = chain[len(head)][1]
        block = largest_block_discrepancy(Fraction(*chain[-1]), qk)
        for d in DIGITS:
            m0, count, worst, failures = check_case(head, big, d, block, args.plant)
            if not count:
                continue
            for m, r, identity in failures[: max(0, MISMATCHES_SHOWN - 1 - shown) if checked == 0 else 0]:
                print("MISMATCH at", head, big, d, m, r, float(identity))
                shown += 1
            checked, residual = checked + count, max(residual, worst)
            clean &= not failures
            lower = ETA * m0 * distance_to_integer(qk * log10_fraction(d)) - 2 * block
            print(f"a_(k+1) = {big}, d = {d}: m0 = {m0}, max r'D_r' = {float(block):.2f}, "
                  f"guaranteed |Delta_N| >= {float(lower):.2f} on the window")
    print(f"{checked} window points checked; worst |identity residual| = {float(residual)}; "
          f"{'all bounds hold' if clean else 'MISMATCH reported'}")
    return exit_status(clean, args.plant)


if __name__ == "__main__":
    sys.exit(main())
