#!/usr/bin/env python3
"""s15_recompute_constants.py -- recompute the numerical constants of Section 5 [sec:fluctuations] from
their definitions.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    Lemma 5.8 [lem:amplitude] (E|G| = 1/24, 1/18, 1/12), Supplement Section S3.9 [SI:ab-sec:const]
    (E|A_4| = 0.0513442, rho_4 = 0.0980600), Table 1 [tab:annealed] (relative deviations of the rows M =
    10^18 and 10^100 from the scales) and the evidence paragraph (at most 7.3 percent, for d = 9, and
    within 3 percent for seven digits at 10^18; at most 2.3 percent at 10^100; the standard error of a
    median; the quartile ratios: Cauchy 2.41, Gaussian 1.71).

Method
    Monte Carlo with 4,000,000 samples for the four expectations, each against the paper's value
    with a stated tolerance; exact formulas for 1/(2 pi), the Cauchy ratio tan(3 pi/8) and the
    Gaussian ratio Phi^{-1}(0.875)/Phi^{-1}(0.75).  Each check prints 'ok' or 'FAIL', and the last
    line lists the faults.

Usage
    python3 -I s15_recompute_constants.py           normal run
    python3 -I s15_recompute_constants.py --plant   planted fault: G_theta multiplied by 1.1, and the
                                                    Monte Carlo checks must report FAIL

Output
    One line per check, the relative deviations of two rows of Table 1 [tab:annealed], the standard
    error of a median, the quartile ratios and 'FAULTS: ...'.  Saved logs:
    s15_recompute_constants_output.txt and s15_recompute_constants_planted_output.txt.

Runtime
    About 2 s.

Dependencies
    Python 3.10+, NumPy, SciPy (scipy.stats.norm); the package benford_rotations in code/.

Reproducibility
    Seed fixed: numpy default_rng(20261122).

References
    Dolgopyat and Sarig (2020). Quenched and annealed temporal limit theorems for
        circle rotations. Asterisque 415.

Notes
    Two rows of Table 1 [tab:annealed] are copied into OBSERVED; tests/test_ledger.py checks them
    against the saved logs of s3_temporal_laws.py and table1_m100.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.amplitude import CAUCHY_QUARTILE_RATIO, DIGIT_SCALES, g_theta, theta
from benford_rotations.cli import exit_status, parser

__all__ = ["expectation_checks", "main", "relative_deviations"]

SEED = 20261122
SAMPLES = 4_000_000  # standard error of each mean about 2e-5
PLANTED_FACTOR = 1.1
# the rows 'Observed' of Table 1 [tab:annealed]: M = 10^18 (s3_temporal_laws.py) and M = 10^100
# (table1_m100.py)
OBSERVED = {
    "10^18": (0.1549, 0.1104, 0.1092, 0.0999, 0.1082, 0.1090, 0.1085, 0.1075, 0.1476),
    "10^100": (0.1561, 0.1068, 0.1071, 0.0982, 0.1071, 0.1057, 0.1066, 0.1063, 0.1555),
}
TABLE_PAIRS = 40_000
PRINTED_RATIOS = {"Cauchy": 2.41, "Gaussian": 1.71}


def expectation_checks(samples: int, plant: bool = False) -> list[tuple[str, float, float, float]]:
    """Monte Carlo values of the expectations in Lemma 5.8 [lem:amplitude] and Supplement
    Section S3.9 [SI:ab-sec:const].

    Parameters
    ----------
    samples : int
        Number of draws, at least 1.
    plant : bool, optional
        Multiply G_theta by 1.1, a fault that the checks must catch.

    Returns
    -------
    list of (str, float, float, float)
        Name, computed value, value in the paper, and tolerance.

    Raises
    ------
    ValueError
        If ``samples`` is less than 1.

    Examples
    --------
    >>> rows = expectation_checks(200_000)
    >>> all(abs(got - want) < 10 * tol for _, got, want, tol in rows)
    True
    >>> expectation_checks(0)
    Traceback (most recent call last):
        ...
    ValueError: samples must be at least 1, got 0
    """
    if samples < 1:
        raise ValueError(f"samples must be at least 1, got {samples}")
    factor = PLANTED_FACTOR if plant else 1.0
    rng = np.random.default_rng(SEED)
    th, v, w, s = (rng.random(samples) for _ in range(4))

    def g(phase: np.ndarray) -> np.ndarray:
        return factor * g_theta(th, phase)

    # digit 4: the endpoints 2 log10 2 and 1 - log10 2 have phases (-2s, s) mod 1
    e_a4 = float(np.mean(np.abs(g(s) - g(-2 * s))))
    return [
        ("E|G(v)| = 1/24", float(np.mean(np.abs(g(v)))), 1 / 24, 3e-4),
        ("E|G(v)-G(v')| = 1/18", float(np.mean(np.abs(g(v) - g(w)))), 1 / 18, 3e-4),
        ("E|G(v)-G(0)| = 1/12", float(np.mean(np.abs(g(v) - g(0 * v)))), 1 / 12, 3e-4),
        ("E|A_4| = 0.0513442", e_a4, 0.0513442, 3e-4),
        ("rho_4 = (6/pi) E|A_4| = 0.0980600", 6 / np.pi * e_a4, 0.0980600, 6e-4),
        ("1/(2pi) = (6/pi) Theta(0)", 6 / np.pi * float(theta(0.0)), 1 / (2 * np.pi), 1e-12),
    ]


def relative_deviations(row: str) -> np.ndarray:
    """Relative deviations of an observed row of Table 1 [tab:annealed] from the scales rho_d.

    Parameters
    ----------
    row : str
        '10^18' or '10^100'.

    Returns
    -------
    numpy.ndarray
        observed/rho_d - 1 for d = 1..9.

    Raises
    ------
    KeyError
        If the row is not in the table.

    Examples
    --------
    >>> round(100 * float(np.max(np.abs(relative_deviations("10^18")))), 1)
    7.3
    >>> round(100 * float(np.max(np.abs(relative_deviations("10^100")))), 1)
    2.3
    """
    return np.array(OBSERVED[row]) / np.array(DIGIT_SCALES) - 1


def main(argv: list[str] | None = None) -> int:
    """Print every check; exit 1 if one fails (with --plant: if none does)."""
    args = parser(__doc__, plant=True).parse_args(argv)
    faults = []
    for name, got, want, tolerance in expectation_checks(SAMPLES, args.plant):
        passed = abs(got - want) <= tolerance
        print(f"{'ok  ' if passed else 'FAIL'} {name}: computed {got:.6f}, paper {want:.6f}, tol {tolerance:g}")
        if not passed:
            faults.append(name)
    for row in OBSERVED:
        relative = relative_deviations(row)
        print(f"M = {row}: observed/rho_d - 1, digits 1..9:", " ".join(f"{100 * r:+.1f}%" for r in relative))
        print(f"  max |dev| = {100 * np.max(np.abs(relative)):.1f}% (digit {1 + np.argmax(np.abs(relative))}); "
              f"digits within 3%: {int(np.sum(np.abs(relative) <= 0.03))} of 9")
    # the median of |X|, X Cauchy with scale rho, has density 1/(pi rho) there: s.e. = pi rho/(2 sqrt n)
    print(f"relative s.e. of the sample median, n = 40,000: {100 * np.pi / (2 * np.sqrt(TABLE_PAIRS)):.2f}%")
    ratios = {"Cauchy": CAUCHY_QUARTILE_RATIO, "Gaussian": float(norm.ppf(0.875) / norm.ppf(0.75))}
    for law, ratio in ratios.items():
        passed = round(ratio, 2) == PRINTED_RATIOS[law]
        print(f"{'ok  ' if passed else 'FAIL'} Q3/median of |X|, {law}: {ratio:.4f} (paper {PRINTED_RATIOS[law]})")
        if not passed:
            faults.append(f"{law} quartile ratio")
    print("FAULTS:", faults if faults else "none")
    return exit_status(not faults, args.plant)


if __name__ == "__main__":
    sys.exit(main())
