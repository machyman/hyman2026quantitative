"""powers7_mad_profile.py -- MAD(N) for the leading digits of 7^n across the trapping window [q_6, q_7].

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Supplement Proposition S7.6 [SI:thm:powers7](iii) and the sentence after it: MAD(N) >= 2.9e-4 for
    100 <= N <= 1,227,534 = floor(q_7/2), with minimum 2.918e-4 at N = 1487; MAD(q_7) = 1.6e-7 and
    MAD(N) < 1e-4 already at N = 0.9 q_7.

Method
    alpha = log10 7 = [0; 1, 5, 2, 5, 6, 1, 4813, ...]; q_6 = 510, q_7 = 2455069.  The arithmetic is
    that of powers2_certified_mad.py.
    alpha and the digit boundaries log10 d are integers scaled by 10^P (P = 60 digits, from mpmath at
    80 digits).  {n alpha} is computed exactly as (n A) mod 10^P, with accumulated error below
    (n + 2) 10^-P.  The script records the smallest distance from any {n alpha} to a digit boundary;
    when it exceeds the error bound, every leading digit is certified.  MAD(N) =
    (1/9) sum_d |P_N(d) - log10(1 + 1/d)| is then exact up to float rounding of the final sums
    (relative error about 1e-15).
    The only exact boundary hit is n = 1 ({alpha} = log10 7, digit 7, which the integer comparison
    classifies correctly since A = B[6] exactly), so the gap check starts at n = 2.

Usage
    python3 -I powers7_mad_profile.py [Nmax] [Nmin]     defaults Nmax = 3000000, Nmin = 100

Output
    Whether the digits are certified, the minimum of MAD(N) over [Nmin, Nmax] and over [Nmin, f q_7]
    for f = 1/4, 1/2, 3/4, 4/5, and MAD at q_6, q_7, q_7 + q_6 and selected fractions of q_7.
    Saved log: powers7_mad_profile_output.txt.

Runtime
    About 6 s.

Dependencies
    Python 3.10+, mpmath; the package benford_rotations in code/.

Reproducibility
    Deterministic: no random input.  Exact integer or interval arithmetic throughout.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.
"""

from __future__ import annotations

import sys
from collections.abc import Collection, Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.cli import at_least, exit_status, parser
from benford_rotations.digits import DigitStream, mad

__all__ = ["mad_profile", "main"]

# convergent denominators of log10 7 around a_7 = 4813 (Proposition S7.6 [SI:thm:powers7])
Q6, Q7 = 510, 2_455_069
FRACTIONS = (0.25, 0.5, 0.75, 0.8)  # windows [nmin, f q_7]; f = 1/2 is Proposition S7.6 [SI:thm:powers7](iii)
MARKS = frozenset({Q6, Q7, Q7 + Q6, Q7 // 2, Q7 // 10, Q7 // 100, 9 * Q7 // 10, 99 * Q7 // 100})


def mad_profile(
    stream: DigitStream, nmin: int, nmax: int, ends: Sequence[float], marks: Collection[int]
) -> tuple[list[tuple[float, int | None]], dict[int, float]]:
    """Minima of MAD(N) over the windows [nmin, end], and MAD at chosen N.

    Parameters
    ----------
    stream : DigitStream
        Digit source.
    nmin, nmax : int
        Range of N that is scanned, 1 <= nmin <= nmax.
    ends : sequence of float
        Right ends of the windows.
    marks : collection of int
        Values of N at which MAD(N) is returned.

    Returns
    -------
    (list of (float, int or None), dict)
        For each window the minimum and its argument (1.0 and None if the window is empty), and
        the marked values in increasing order of N.

    Raises
    ------
    ValueError
        If the range is empty.

    Examples
    --------
    >>> minima, at = mad_profile(DigitStream(7), 100, 600, [600], {510})
    >>> f"{at[510]:.3e}"                      # Proposition S7.6 [SI:thm:powers7]: MAD(510) = 5.985e-4
    '5.985e-04'
    >>> minima[0][1]
    464
    """
    if not 1 <= nmin <= nmax:
        raise ValueError(f"need 1 <= nmin <= nmax, got {nmin} and {nmax}")
    minima: list[tuple[float, int | None]] = [(1.0, None)] * len(ends)
    marked: dict[int, float] = {}
    # from n = 2: log10 7 is itself a digit boundary, met exactly at n = 1
    for n, _ in stream.run(nmax, gap_from=2):
        if n < nmin:
            continue
        value = mad(stream.counts, n)
        for i, end in enumerate(ends):
            if n <= end and value < minima[i][0]:
                minima[i] = (value, n)
        if n in marks:
            marked[n] = value
    return minima, marked


def main(argv: list[str] | None = None) -> int:
    """Print the certificate, the minima and the marked values; exit 1 if not certified."""
    p = parser(__doc__)
    p.add_argument("nmax", nargs="?", type=at_least(2), default=3_000_000)
    p.add_argument("nmin", nargs="?", type=at_least(2), default=100)
    args = p.parse_args(argv)
    stream = DigitStream(7, exact_powers=0)
    ends = [float(args.nmax)] + [f * Q7 for f in FRACTIONS]
    minima, marked = mad_profile(stream, args.nmin, args.nmax, ends, MARKS)
    print(f"range {args.nmin} <= N <= {args.nmax}")
    print(f"digits certified: {stream.certified} (min boundary gap {stream.min_gap / stream.scale:.3e})")
    print(f"min MAD(N) over the range: {minima[0][0]:.3e} at N = {minima[0][1]}")
    for f, (value, n) in zip(FRACTIONS, minima[1:], strict=True):
        print(f"min MAD(N) over [{args.nmin}, {f} q7]: {value:.3e} at N = {n}")
    for n, value in marked.items():
        print(f"MAD({n}) = {value:.3e}   (N/q7 = {n / Q7:.4f})")
    return exit_status(stream.certified)


if __name__ == "__main__":
    sys.exit(main())
