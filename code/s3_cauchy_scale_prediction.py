"""s3_cauchy_scale_prediction.py -- annealed Cauchy scales predicted by the resonance heuristic.

Paper anchor (hyman2026quantitative v2_5_5)
    Theorem 5.6 and Table 1 (the row rho_d: 0.1592, 0.1061, 0.0981), Corollary 5.7 (scale 1/(2 pi)
    from x = 0) and Lemma 5.8.  The script is the Monte Carlo prediction that preceded the proofs.

Method
    Resonance heuristic (after Dolgopyat and Sarig 2020): near a resonance q (||q alpha|| small) the
    Birkhoff sum of f picks up (1/(q delta)) A(theta), with theta the resonance phase (uniform), and the
    scale of the limiting symmetric Cauchy law of S_N/ln N is rho = (6/pi) E|A|.  With
    Theta(y) = sum_{j != 0} e(j y)/(4 pi^2 j^2) = ({y}^2 - {y} + 1/6)/2:
      sawtooth, start x:  A = Theta(qx + theta) - Theta(qx);
      digit d (x = 0):    A = Theta(theta - u1) - Theta(-u1) - Theta(theta - u2) + Theta(-u2),
                          u1 = q log10 d, u2 = q log10(d+1) (mod 1), with their rational relations kept.
    Monte Carlo over theta and the q-phases, 2,000,000 samples per case.

Usage
    python3 -I s3_cauchy_scale_prediction.py

Output
    rho for the sawtooth (x = 0, generic x, and the centred value of Dolgopyat and Sarig), for the nine
    digits and for the centred digit statistics.  Saved log: s3_cauchy_scale_prediction_output.txt.

Runtime
    About 30 s.

Dependencies
    Python 3.8+ (standard library only).

Reproducibility
    Seed fixed: random.Random(7).

References
    Dolgopyat and Sarig (2020). Quenched and annealed temporal limit theorems for
        circle rotations. Asterisque 415.

Notes
    Written in session S3, before Theorem 5.6 was proved.
"""
import math, random
rng = random.Random(7)
# Theta(y) = ({y}^2 - {y} + 1/6)/2, the function of Dolgopyat and Sarig (2020, (2.4))
T = lambda y: ((y % 1) ** 2 - (y % 1) + 1 / 6) / 2
# rho = (6/pi) E|A|: the factor of Theorem 5.6
c_pi = 6 / math.pi
assert abs(T(0.0) - 1 / 12) < 1e-15, "Theta(0) must equal 1/12"
K = 2_000_000
def est(fn):
    """Monte Carlo estimate of (6/pi) E|A| over K samples.

    Parameters
    ----------
    fn : callable
        Draws one sample of the amplitude A.

    Returns
    -------
    float
        The estimated Cauchy scale rho.
    """
    # Monte Carlo mean of |A| over K samples, times 6/pi (Theorem 5.6)
    return c_pi * sum(abs(fn()) for _ in range(K)) / K
print("sawtooth, x = 0       :", round(est(lambda: (lambda th: T(th) - T(0))(rng.random())), 4), " exact 1/(2 pi) =", round(1 / (2 * math.pi), 4))
print("sawtooth, generic x   :", round(est(lambda: (lambda th, u: T(u + th) - T(u))(rng.random(), rng.random())), 4), " (uncentred)")
print("sawtooth, DS centred  :", round(1 / (3 * math.pi * math.sqrt(3)), 4), " (Dolgopyat-Sarig rho_2)")
# phases: s = q log10 2, t = q log10 3, w = q log10 7, independent uniform
def phases():
    """Random phases q log10 d mod 1 for d = 1..10, with their rational relations.

    Returns
    -------
    dict
        d -> phase; s, t, w = q log10 2, q log10 3, q log10 7 are independent uniform.
    """
    s, t, w = rng.random(), rng.random(), rng.random()
    # log10 4 = 2 log10 2, log10 5 = 1 - log10 2, log10 6, 8, 9 likewise: the rational relations
    L = {1: 0.0, 2: s, 3: t, 4: 2 * s, 5: -s, 6: s + t, 7: w, 8: 3 * s, 9: 2 * t, 10: 0.0}
    return L
def digit(d):
    """Sampler of the amplitude A_d of digit d, from x = 0.

    Parameters
    ----------
    d : int
        Digit 1..9.

    Returns
    -------
    callable
        A function with no arguments that returns one sample of A_d.
    """
    def f():
        """One sample of A_d = Theta(th - u1) - Theta(-u1) - Theta(th - u2) + Theta(-u2).

        Returns
        -------
        float
            The sample.
        """
        L = phases(); th = rng.random(); u1, u2 = L[d], L[d + 1]
        return T(th - u1) - T(-u1) - T(th - u2) + T(-u2)
    return f
for d in range(1, 10):
    print(f"digit {d}               :", round(est(digit(d)), 4))
print("centred digit statistic (subtract the average over n <= N, as in Dolgopyat-Sarig):")
def digit_c(d):
    """Sampler of the centred amplitude of digit d (the average over n <= N removed).

    Parameters
    ----------
    d : int
        Digit 1..9.

    Returns
    -------
    callable
        A function with no arguments that returns one sample.
    """
    def f():
        """One sample of the centred amplitude Theta(th - u1) - Theta(th - u2).

        Returns
        -------
        float
            The sample.
        """
        L = phases(); th = rng.random(); u1, u2 = L[d], L[d + 1]
        return T(th - u1) - T(th - u2)
    return f
for d in range(1, 10):
    print(f"digit {d} (centred)      :", round(est(digit_c(d)), 4))
print("check: centred sawtooth A = Theta(u + theta), E|Theta| = 1/(18 sqrt 3):", round(est(lambda: T(rng.random())), 4))
