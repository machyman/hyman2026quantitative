#!/usr/bin/env python3
"""check_windows.py -- simultaneous whole windows for the nine digit intervals, checked exactly.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Proof of Theorem 3.1 [thm:zero-one], the statement with whole windows (Section 3 [sec:zero-one],
    last part of the proof): on every N in [eta X, X], X = m0 q_k, all nine deviations Delta_N(d) are
    large together.  The three facts checked are the decomposition Delta_N = Delta_{m q_k} + R, the
    lower bound |Delta_{m q_k}(d)| >= m ||q_k (b_d - a_d)|| (eq. (interval-count), from
    Lemma 2.5 [lem:lattice-lower](c)), and the block bound |R| <= k + S_k, S_k = a_1 + ... + a_k
    (Kuipers-Niederreiter, Ch. 2, ineq. (3.18)).

Method
    alpha has a chosen continued-fraction prefix (small S_k), one large partial quotient a_{k+1} = A
    and a small tail.  The family clearance is mu = min over the internal endpoints log10 d, d = 2..9,
    of ||q_k log10 d||; m0 = floor(mu q_{k+1}/q_k) and X = m0 q_k.  For every integer N in
    [eta X, X] and every digit d the script checks, with N = m q_k + r and 0 <= r < q_k:
      (1) Delta_N(d) = Delta_{m q_k}(d) + R;
      (2) |Delta_{m q_k}(d)| >= m ||q_k (b_d - a_d)||;
      (3) |R| <= k + S_k;
    and reports min over N and d of |Delta_N(d)| against eta m0 cmin - (k + S_k).
    alpha is the rational with the given partial quotients, of denominator far above X, so its orbit
    up to X is that of any irrational with this prefix.  Arithmetic is exact integer arithmetic on
    nP mod Q; the endpoints log10 d are rounded at 80 digits.

Usage
    python3 -I check_windows.py

Output
    Two cases (eta = 1/2 and eta = 1/4), each with the window parameters, the number of (N, d) checked
    and the failures of (2) or (3), then 'TOTAL failures: n'.  The exit status is 1 if any check
    fails.  Saved log: check_windows_output.txt.

Runtime
    About 80 s (about 1.4 million values of N, nine digits each).

Dependencies
    Python 3.10+, mpmath; the package benford_rotations in code/.

Reproducibility
    Deterministic: no random input.  Exact integer or interval arithmetic throughout.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.
    Khinchin (1964). Continued Fractions. University of Chicago Press.
"""

from __future__ import annotations

import bisect
import math
import sys
from pathlib import Path
from typing import NamedTuple

from mpmath import floor, frac, log10, mp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the folder that holds benford_rotations

from benford_rotations.cli import exit_status, parser
from benford_rotations.continued import convergents

__all__ = ["Window", "check_window", "main", "window_parameters"]

DIGITS = 80
ROUNDING = 1e-9  # the deviations are formed in double precision; the counts are exact
CASES = (
    ([1, 2, 1, 1, 3, 1, 2], 400_000, [1, 2, 1, 3, 1, 1, 2, 1, 4, 1, 2, 1, 1, 3, 2, 1, 1, 2, 1, 3], 0.5),
    ([2, 1, 1, 4, 1, 1], 300_000, [2, 1, 3, 1, 1, 2, 1, 1, 5, 1, 2, 1, 1, 2, 3, 1, 1, 1, 2, 1], 0.25),
)


class Window(NamedTuple):
    """Parameters of one window: alpha = p/q, the block length q_k, S_k, and the clearances."""

    p: int
    q: int
    qk: int
    partial_sum: int
    clearance: float
    steps: list[float]
    m0: int


def _norm(x) -> float:
    return float(min(frac(x), 1 - frac(x)))


def window_parameters(prefix: list[int], big: int, tail: list[int]) -> Window:
    """Window for the nine digit intervals after the large quotient a_{k+1} = big.

    Parameters
    ----------
    prefix : list of int
        a_1, ..., a_k.
    big : int
        a_{k+1}.
    tail : list of int
        Further quotients; alpha is the rational with all of them.

    Returns
    -------
    Window
        ``clearance`` is the least ||q_k log10 d||, d = 2..9; ``steps`` holds
        ||q_k (b_d - a_d)|| for the nine intervals; m0 = floor(clearance q_{k+1}/q_k).

    Raises
    ------
    ValueError
        If the prefix is empty.

    Examples
    --------
    >>> w = window_parameters([2, 1, 1, 4, 1, 1], 300_000, [2, 1, 3])
    >>> w.qk, w.partial_sum, len(w.steps)
    (51, 10, 9)
    >>> window_parameters([], 10, [1])
    Traceback (most recent call last):
        ...
    ValueError: the prefix must not be empty
    """
    if not prefix:
        raise ValueError("the prefix must not be empty")
    chain = convergents([*prefix, big, *tail])
    (p, q), (_, qk), (_, qk1) = chain[-1], chain[len(prefix)], chain[len(prefix) + 1]
    logs = [log10(d) for d in range(1, 11)]
    clearance = min(_norm(qk * logs[d - 1]) for d in range(2, 10))
    steps = [_norm(qk * (logs[d] - logs[d - 1])) for d in range(1, 10)]
    return Window(p, q, qk, sum(prefix), clearance, steps, math.floor(clearance * qk1 / qk))


def check_window(w: Window, k: int, eta: float) -> tuple[int, float]:
    """Check facts (2) and (3) of the header for every N in [eta X, X], X = m0 q_k.

    Parameters
    ----------
    w : Window
        The window.
    k : int
        Its index.
    eta : float
        Fraction of the window, in (0, 1).

    Returns
    -------
    (int, float)
        Number of failures over all N and digits, and the least |Delta_N(d)|.

    Raises
    ------
    ValueError
        If ``eta`` is outside (0, 1).

    Examples
    --------
    >>> w = window_parameters([2, 1, 1, 4, 1, 1], 2000, [2, 1, 3, 1, 1, 2])
    >>> check_window(w, 6, 0.5)[0]
    0
    >>> check_window(w, 6, 1.5)
    Traceback (most recent call last):
        ...
    ValueError: eta must lie in (0, 1), got 1.5
    """
    if not 0 < eta < 1:
        raise ValueError(f"eta must lie in (0, 1), got {eta}")
    width = [log10(d + 1) - log10(d) for d in range(1, 10)]
    ends = [int(floor(log10(d) * w.q)) for d in range(2, 10)]  # interior boundaries in units of 1/q
    top = w.m0 * w.qk
    first = math.ceil(eta * top)
    counts, block_counts = [0] * 9, {0: [0] * 9}
    failures, least, x = 0, math.inf, 0
    for n in range(1, top + 1):
        x = (x + w.p) % w.q
        counts[bisect.bisect_right(ends, x)] += 1
        if n % w.qk == 0:
            block_counts[n // w.qk] = counts[:]
        if n < first:
            continue
        m = n // w.qk
        base = block_counts[m]
        for i in range(9):
            delta = float(counts[i] - n * width[i])
            at_block = float(base[i] - m * w.qk * width[i])
            # (2) |Delta_{m q_k}| >= m ||q_k (b_d - a_d)||; (3) a block of r < q_k points: |R| <= k + S_k
            if abs(at_block) + ROUNDING < m * w.steps[i] or abs(delta - at_block) > k + w.partial_sum + ROUNDING:
                failures += 1
            least = min(least, abs(delta))
    return failures, least


def main(argv: list[str] | None = None) -> int:
    """Check both windows; exit 1 if any N fails."""
    parser(__doc__).parse_args(argv)
    mp.dps = DIGITS
    total = 0
    for prefix, big, tail, eta in CASES:
        k, w = len(prefix), window_parameters(prefix, big, tail)
        failures, least = check_window(w, k, eta)
        total += failures
        top, smallest, slack = w.m0 * w.qk, min([*w.steps, w.clearance]), k + w.partial_sum
        print(f"k={k} q_k={w.qk} a_k+1={big} S_k={w.partial_sum} mu={w.clearance:.4f} "
              f"min clearance={smallest:.4f} m0={w.m0} X={top} eta={eta}")
        print(f"  N checked: {top - math.ceil(eta * top) + 1} x 9 digits; failures of (2) or (3): {failures}")
        print(f"  min_N min_d |Delta_N(d)| = {least:.2f}; predicted floor eta*m0*cmin - (k+S_k) = "
              f"{(eta * w.m0 - 1) * smallest - slack:.2f}")
    print("TOTAL failures:", total)
    return exit_status(total == 0)


if __name__ == "__main__":
    sys.exit(main())
