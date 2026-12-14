#!/usr/bin/env python3
"""s15_recompute_constants.py -- recompute the numerical constants of Section 5 from their definitions.

Paper anchor (hyman2026quantitative v2_5_5)
    Lemma 5.8 (E|G| = 1/24, 1/18, 1/12), Supplement Section S3.9 (E|A_4| = 0.0513442, rho_4 =
    0.0980600), Table 1 (relative deviations of the M = 10^18 row from the scales) and the paragraph
    before Table 1 (at most 7.3 percent, for d = 9; within 3 percent for seven digits; the standard
    error of a median; the quartile ratios: Cauchy 2.41, Gaussian 1.71).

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
    One line per check, the relative deviations of Table 1, the standard error of a median, the
    quartile ratios and 'FAULTS: ...'.  Saved logs: s15_recompute_constants_output.txt and
    s15_recompute_constants_planted_output.txt.

Runtime
    About 2 s.

Dependencies
    Python 3.8+, NumPy, SciPy (scipy.stats.norm).

Reproducibility
    Seed fixed: numpy default_rng(20261122).

References
    Dolgopyat and Sarig (2020). Quenched and annealed temporal limit theorems for
        circle rotations. Asterisque 415.

Notes
    Written against v2_0_1 (session S15).  The saved log reports one FAIL: the Gaussian ratio rounds to
    1.71, while v2_0_1 printed 1.70.  The paragraph before Table 1 in v2_5_5 prints 1.71, so the
    finding has been applied; the check text still quotes 1.70.
"""
import sys
import numpy as np
from scipy.stats import norm

PLANT = "--plant" in sys.argv


assert set(sys.argv[1:]) <= {"--plant"}, "the only option is --plant"
def frac(y):
    """Fractional part y - floor(y), vectorized.

    Parameters
    ----------
    y : numpy.ndarray
        Argument.

    Returns
    -------
    numpy.ndarray
        {y}.
    """
    return y - np.floor(y)


def Theta(y):
    """Theta(y) = ({y}^2 - {y})/2 + 1/12 (Dolgopyat and Sarig 2020, (2.4)).

    Parameters
    ----------
    y : numpy.ndarray or float
        Argument.

    Returns
    -------
    numpy.ndarray or float
        Theta(y).
    """
    f = frac(y)
    return (f * f - f) / 2 + 1 / 12


def G(theta, v):
    """G_theta(v) = Theta(theta + v) - Theta(v), the amplitude of Lemma 5.8.

    Parameters
    ----------
    theta : numpy.ndarray
        Resonance phase.
    v : numpy.ndarray
        Endpoint phase.

    Returns
    -------
    numpy.ndarray
        G_theta(v); times 1.1 under --plant.
    """
    g = Theta(theta + v) - Theta(v)
    return g * 1.1 if PLANT else g


rng = np.random.default_rng(20261122)
n = 4_000_000
th, v, w, s = (rng.random(n) for _ in range(4))
fails = []


def check(name, got, want, tol):
    """Compare a computed value with the paper's and record a fault if they differ.

    Parameters
    ----------
    name : str
        Label printed.
    got : float
        Computed value.
    want : float
        Value stated in the paper.
    tol : float
        Allowed absolute difference.
    """
    ok = abs(got - want) <= tol
    print(f"{'ok  ' if ok else 'FAIL'} {name}: computed {got:.6f}, paper {want:.6f}, tol {tol:g}")
    if not ok:
        fails.append(name)


check("E|G(v)| = 1/24", np.mean(np.abs(G(th, v))), 1 / 24, 3e-4)
check("E|G(v)-G(v')| = 1/18", np.mean(np.abs(G(th, v) - G(th, w))), 1 / 18, 3e-4)
check("E|G(v)-G(0)| = 1/12", np.mean(np.abs(G(th, v) - G(th, 0 * v))), 1 / 12, 3e-4)
# digit 4: endpoints log10 4 = 2 log10 2 and log10 5 = 1 - log10 2; phases -p*beta are (-2s, s) mod 1
# E|A_4| = E|G(s) - G(-2s)|, the value of Supplement S3.9
EA4 = np.mean(np.abs(G(th, s) - G(th, -2 * s)))
check("E|A_4| = 0.0513442", EA4, 0.0513442, 3e-4)
check("rho_4 = (6/pi) E|A_4| = 0.0980600", 6 / np.pi * EA4, 0.0980600, 6e-4)
check("1/(2pi) = (6/pi) Theta(0)", 6 / np.pi * Theta(0.0), 1 / (2 * np.pi), 1e-12)

# Table tab:annealed, v2_0_1 lines 646-648
# the row rho_d of Table 1
conj = np.array([1/(2*np.pi)] + [1/(3*np.pi)]*2 + [0.0980600] + [1/(3*np.pi)]*4 + [1/(2*np.pi)])
# the row 'Observed, M = 10^18' of Table 1 (from s3_temporal_laws.py)
obs = np.array([0.1549, 0.1104, 0.1092, 0.0999, 0.1082, 0.1090, 0.1085, 0.1075, 0.1476])
rel = obs / conj - 1
print("relative deviation obs/conj - 1, digits 1..9:", " ".join(f"{100*r:+.1f}%" for r in rel))
print(f"max |dev| = {100*np.max(np.abs(rel)):.1f}% (digit {1+np.argmax(np.abs(rel))}); "
      f"digits within 3%: {int(np.sum(np.abs(rel) <= 0.03))} of 9")
# sampling error of a median of |X| for Cauchy(scale g), 40,000 samples: f(g) = 1/(pi g), se = 1/(2 f sqrt(n))
print(f"relative s.e. of the sample median, n = 40,000: {100*np.pi/(2*np.sqrt(40000)):.2f}%")

# quartile ratios Q3/median of |X|
cauchy = np.tan(3 * np.pi / 8)
gauss = norm.ppf(0.875) / norm.ppf(0.75)
print(f"Q3/median of |X|: Cauchy {cauchy:.4f} (paper 2.41); Gaussian {gauss:.4f} (paper 1.70)")
if round(gauss, 2) != 1.70:
    fails.append("Gaussian quartile ratio rounds to %.2f, paper 1.70" % gauss)
    print("FAIL Gaussian ratio: paper 1.70, two-decimal rounding gives %.2f" % gauss)
print("FAULTS:", fails if fails else "none")
