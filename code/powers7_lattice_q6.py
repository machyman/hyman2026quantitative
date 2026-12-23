"""powers7_lattice_q6.py -- exact MAD(510) for 7^n from the lattice lemma, against a direct count.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Supplement Proposition S7.6 [SI:thm:powers7](i)-(ii) (Powers of 7: certified trapping window):
    MAD(510) = 5.985e-4 computed exactly from Lemma 2.5 [lem:lattice-lower](b) with k = 6, q_6 = 510,
    q_7 = 2,455,069, and the lower bound D_N >= (1 - N/q_7)/510 of Lemma 2.5 [lem:lattice-lower](a).
    The script also prints the coefficient 1/log phi + M/log(M+1) of Niederreiter's bound (Supplement
    Theorem S7.4 [SI:thm:main]): 13.25 for M = 42, the value quoted in Example S7.3 [SI:ex:two-vs-seven]
    and Proposition S7.5 [SI:thm:powers2].

Method
    Lemma 2.5 [lem:lattice-lower](b) gives the count at N = q_6 for each digit boundary b = log10(d+1)
    with ||q_6 b|| > q_6/q_7; the script checks this hypothesis for every boundary except d = 6, forms
    the nine deviations and MAD(510), and compares with a direct count of {n alpha}, n <= 510, at 60
    digits. For d = 6 the boundary b = log10 7 equals alpha, so the point {alpha} sits exactly at b,
    outside [0, b); the script corrects that one count.

Usage
    python3 -I powers7_lattice_q6.py

Output
    delta_6, the eight boundary checks, MAD(510) from the lemma and directly, the lower bound at
    N = q_7/2, the Niederreiter coefficients for M = 1, 2, 42, 278, 4813, the first N with
    (3 + 13.25 log N)/N < 0.01 and that bound at N = 10^6.  Saved log: powers7_lattice_q6_output.txt.

Runtime
    About 1 s.

Dependencies
    Python 3.10+, mpmath; the package benford_rotations in code/.

Reproducibility
    Deterministic: no random input.  mpmath at 60 digits.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.
    Khinchin (1964). Continued Fractions. University of Chicago Press.
"""

from __future__ import annotations

import sys
from pathlib import Path

from mpmath import floor, frac, log, log10, mp, mpf, sqrt

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.cli import exit_status, parser

__all__ = ["bound_coefficient", "direct_mad", "lattice_deviations", "main"]

P6, Q6, Q7 = 431, 510, 2_455_069  # p_6/q_6 and q_7 of log10 7
TARGET = mpf("0.01")  # the MAD level of Example S7.3 [SI:ex:two-vs-seven]
AGREEMENT = mpf(10) ** -30  # both values of MAD(510) carry 60 digits; far above their rounding error
DIGITS = 60


def lattice_deviations() -> list[tuple[mpf, mpf, mpf]]:
    """Deviations of the counts of [0, log10(d+1)) at N = q_6 for base 7, from Lemma 2.5 [lem:lattice-lower](b).

    Returns
    -------
    list of (mpf, mpf, mpf)
        For d = 1..8 the phase {q_6 b}, the distance ||q_6 b|| and the deviation count - q_6 b,
        b = log10(d+1).

    Raises
    ------
    ValueError
        If a boundary other than alpha violates the hypothesis ||q_6 b|| > q_6/q_7 of the lemma.

    Examples
    --------
    >>> rows = lattice_deviations()
    >>> [d for d, (_, dist, _) in enumerate(rows, 1) if dist <= mpf(510) / 2455069]   # b = alpha
    [6]
    >>> mp.nstr(rows[0][2], 4)
    '0.4747'
    """
    alpha = log10(mpf(7))
    # sign of delta_6 = q_6 alpha - p_6, which enters Lemma 2.5 [lem:lattice-lower](b)
    below = Q6 * alpha - P6 < 0
    rows = []
    for d in range(1, 9):
        phase = frac(Q6 * log10(mpf(d + 1)))
        distance = min(phase, 1 - phase)
        if distance <= mpf(Q6) / Q7 and d != 6:
            raise ValueError(f"Lemma 2.5 [lem:lattice-lower](b) does not apply to the boundary log10 {d + 1}")
        # at d = 6 the boundary is alpha itself, and ||q_6 alpha|| < q_6/q_7: the lemma's count would
        # include the one point {alpha}, which sits on the boundary and so lies outside [0, b)
        rows.append((phase, distance, 1 - phase - (1 if below else 0) - (1 if d == 6 else 0)))
    return rows


def direct_mad(n_terms: int = Q6) -> mpf:
    """MAD(n) of the leading digits of 7, ..., 7^n, by placing every {k log10 7}.

    Parameters
    ----------
    n_terms : int, optional
        Number of terms.

    Returns
    -------
    mpf
        MAD at the working precision.

    Raises
    ------
    ValueError
        If ``n_terms`` is less than 1.

    Examples
    --------
    >>> mp.nstr(direct_mad(510), 4)
    '0.0005985'
    >>> direct_mad(0)
    Traceback (most recent call last):
        ...
    ValueError: n_terms must be at least 1, got 0
    """
    if n_terms < 1:
        raise ValueError(f"n_terms must be at least 1, got {n_terms}")
    bounds = [log10(mpf(d)) for d in range(1, 11)]
    counts = [0] * 9
    for k in range(1, n_terms + 1):
        x = frac(k * log10(mpf(7)))
        for i in range(9):
            if bounds[i] <= x < bounds[i + 1]:
                counts[i] += 1
    return sum(abs(mpf(counts[i]) / n_terms - log10(1 + mpf(1) / (i + 1))) for i in range(9)) / 9


def bound_coefficient(m: int) -> mpf:
    """Coefficient 1/log phi + M/log(M+1) of Theorem S7.4 [SI:thm:main], at the working precision.

    Parameters
    ----------
    m : int
        Bound M >= 1 on the partial quotients.

    Returns
    -------
    mpf
        The coefficient; rounded up it is 13.25 for M = 42.

    Raises
    ------
    ValueError
        If ``m`` is less than 1.

    Examples
    --------
    >>> mp.nstr(bound_coefficient(42), 6)
    '13.2447'
    >>> mp.nstr(bound_coefficient(1), 6)
    '3.52078'
    """
    if m < 1:
        raise ValueError(f"M must be at least 1, got {m}")
    return 1 / log((1 + sqrt(5)) / 2) + mpf(m) / log(m + 1)


def main(argv: list[str] | None = None) -> int:
    """Print both values of MAD(510) and the bounds; exit 1 if the values disagree."""
    parser(__doc__).parse_args(argv)
    mp.dps = DIGITS
    print("delta_6 =", mp.nstr(Q6 * log10(mpf(7)) - P6, 8), "(positive: even-order convergent below alpha)")
    rows = lattice_deviations()
    threshold = mp.nstr(mpf(Q6) / Q7, 6)
    for d, (phase, distance, _) in enumerate(rows, start=1):
        print(f"d={d}: {{510 log10({d + 1})}} = {mp.nstr(phase, 8)}, ||.|| = {mp.nstr(distance, 6)} "
              f"> q6/q7 = {threshold}: {distance > mpf(Q6) / Q7}")
    ends = [mpf(0), *(row[2] for row in rows), mpf(0)]
    # Delta(d) is the difference of the deviations at the two ends of the digit interval
    from_lemma = sum(abs(ends[d] - ends[d - 1]) for d in range(1, 10)) / 9 / Q6
    direct = direct_mad()
    print("MAD(510) from lemma :", mp.nstr(from_lemma, 10))
    print("MAD(510) direct     :", mp.nstr(direct, 10))
    # Lemma 2.5 [lem:lattice-lower](a): D_N >= (1 - N/q_7)/q_6, the bound of
    # Proposition S7.6 [SI:thm:powers7](i)
    print("lower bound D_N >= (1 - N/q7)/q6 at N = q7/2:", mp.nstr((1 - floor(mpf(Q7) / 2) / Q7) / Q6, 6))
    c42 = bound_coefficient(42)
    print("coefficient M=42:", mp.nstr(c42, 8), " M=1:", mp.nstr(bound_coefficient(1), 6),
          " M=2:", mp.nstr(bound_coefficient(2), 6))
    for m in (42, 278, 4813):
        print(m, mp.nstr(bound_coefficient(m), 6))
    n = 2
    while (3 + c42 * log(n)) / n >= TARGET:  # the bound decreases for n >= 2, so the loop ends
        n += 1
    print("(3 + c42 log N)/N < 0.01 from N =", n)
    print("bound at N=1e6, M=42:", mp.nstr((3 + c42 * log(10**6)) / 10**6, 5))
    return exit_status(abs(from_lemma - direct) < AGREEMENT)


if __name__ == "__main__":
    sys.exit(main())
