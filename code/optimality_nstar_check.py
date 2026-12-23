"""optimality_nstar_check.py -- numerical evidence on Problem S7.7 [SI:thm:optimality]: MAD along N* =
q_K + q_{K-2} + ...

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Supplement Problem S7.7 [SI:thm:optimality] (Lower bound for MAD at bounded type) and
    Remark S7.8 [SI:rem:open-optimality]; the evidence is reported in Supplement
    Section S9 [SI:sec:S-figures] (bounded type: dimensions and evidence), where N*_K = q_K + q_{K-2} +
    q_{K-4} + ... uses alternate convergent levels.

Method
    For alpha = log10 r (r = golden ratio, 2, 3): the continued fraction, the convergent denominators
    q_k, the integers N*_K and MAD(N*_K) for every N*_K <= Nmax.  Reports MAD(N*) N*/log N*.
    alpha and the digit boundaries log10 d are integers scaled by 10^P (P = 60 digits, from mpmath at
    80 digits).  {n alpha} is computed exactly as (n A) mod 10^P, with accumulated error below
    (n + 2) 10^-P.  The script records the smallest distance from any {n alpha} to a digit boundary;
    when it exceeds the error bound, every leading digit is certified.  MAD(N) =
    (1/9) sum_d |P_N(d) - log10(1 + 1/d)| is then exact up to float rounding of the final sums
    (relative error about 1e-15).
    For integer r the digits of r^n, n <= 64, are taken from the exact integer, since small powers can
    sit on a boundary.

Usage
    python3 -I optimality_nstar_check.py [Nmax]     default Nmax = 1000000

Output
    For each r: the first partial quotients, whether the digits are certified, one line per K with
    N*, MAD and MAD N*/log N*, and the minimum ratio over N* >= 100.  Saved log:
    optimality_nstar_check_output.txt.

Runtime
    About 1 s.

Dependencies
    Python 3.10+, mpmath; the package benford_rotations in code/.

Reproducibility
    Deterministic: no random input.  Exact integer or interval arithmetic throughout.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.
    Drmota and Tichy (1997). Sequences, Discrepancies and Applications. Springer.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

from mpmath import log10, mp, mpf, sqrt

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.cli import at_least, exit_status, parser
from benford_rotations.continued import convergents, gauss_quotients
from benford_rotations.digits import DigitStream, mad

__all__ = ["alternate_level_sums", "main"]

RATIO_FROM = 100  # the minimum ratio is taken over N* >= 100


def alternate_level_sums(denominators: list[int], nmax: int) -> list[int]:
    """The integers N*_K = q_K + q_{K-2} + ... up to a limit (Supplement Section S9 [SI:sec:S-figures]).

    Parameters
    ----------
    denominators : list of int
        q_0, q_1, q_2, ...
    nmax : int
        Largest value kept.

    Returns
    -------
    list of int
        N*_1, N*_2, ... while they do not exceed ``nmax``.

    Raises
    ------
    ValueError
        If ``nmax`` is less than 1.

    Examples
    --------
    >>> alternate_level_sums([1, 1, 2, 3, 5, 8], 10)
    [1, 3, 4, 8]
    >>> alternate_level_sums([1, 1], 0)
    Traceback (most recent call last):
        ...
    ValueError: nmax must be at least 1, got 0
    """
    if nmax < 1:
        raise ValueError(f"nmax must be at least 1, got {nmax}")
    out = []
    for top in range(1, len(denominators)):
        total = sum(denominators[j] for j in range(top, -1, -2))
        if total > nmax:
            break
        out.append(total)
    return out


def _report(name: str, base, nmax: int) -> bool:
    # one base: MAD(N*_K) and the ratio MAD(N*) N*/log N* that Problem S7.7 [SI:thm:optimality] asks to
    # bound below
    alpha = log10(base)
    quotients = gauss_quotients(alpha)
    levels = {n: k for k, n in enumerate(alternate_level_sums([q for _, q in convergents(quotients[1:])], nmax), 1)}
    stream = DigitStream(base)
    rows = []
    for n, _ in stream.run(max(levels)):
        if n in levels:
            value = mad(stream.counts, n)
            rows.append((levels[n], n, value, value * n / math.log(n) if n > 1 else float("nan")))
    print(f"== {name}: alpha = {mp.nstr(alpha % 1, 12)}, partial quotients a_1..a_15 = {quotients[1:16]}")
    print(f"   digits certified: {stream.certified} (min boundary gap {stream.min_gap / stream.scale:.2e})")
    for k, n, value, ratio in rows:
        print(f"   K={k:2d} N*={n:8d} MAD={value:.3e}  MAD*N/log N={ratio:.4f}")
    print(f"   min ratio over N* >= 100: {min(r for _, n, _, r in rows if n >= RATIO_FROM):.4f}")
    return stream.certified


def main(argv: list[str] | None = None) -> int:
    """Print the ratios for the golden ratio and the bases 2 and 3; exit 1 if not certified."""
    p = parser(__doc__)
    p.add_argument("nmax", nargs="?", type=at_least(1000), default=1_000_000)
    args = p.parse_args(argv)
    mp.dps = 80
    cases = (("golden ratio", (1 + sqrt(mpf(5))) / 2), ("r = 2", 2), ("r = 3", 3))
    return exit_status(all([_report(name, base, args.nmax) for name, base in cases]))


if __name__ == "__main__":
    sys.exit(main())
