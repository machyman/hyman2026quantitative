"""s4_e1_benford_stable_law.py -- the joint annealed law of the nine digit deviations.

Paper anchor (hyman2026quantitative v2_5_5)
    Theorem 5.6 (the joint symmetric 1-stable law, eq. (joint-law)) and Lemma 5.8.  Part 1 gives the
    scales rho_d of Table 1 (E|A| = 1/12, 1/18 and 0.051344 for digit 4).  Part 2 gives the
    quartiles 0.074, 0.133, 0.290 of the limit law of N MAD(N)/log M, and part 3 the simulation
    values 0.078, 0.132, 0.275 at M = 10^18, both quoted in the paragraph before Table 1.

Method
    With r random (with a density) and N uniform on {1..M}, (Delta_N(1), ..., Delta_N(9))/ln M
    converges to a symmetric 1-stable vector X whose projections have scale (6/pi) E|<t, A>|, where
      A_d = Theta(theta - u_d) - Theta(-u_d) - Theta(theta - u_{d+1}) + Theta(-u_{d+1}),
    Theta(y) = ({y}^2 - {y} + 1/6)/2, theta uniform, u_d = q log10 d mod 1 with the rational relations
    among log10 2, log10 3, log10 5 = 1 - log10 2 and log10 7 kept.
    Part 1. E|A_d| by midpoint quadrature at two resolutions; rho_d = (6/pi) E|A_d|.
    Part 2. X by the LePage series X = sum_k Gamma_k^{-1} eps_k W_k, W = (12/pi^2) A (K = 400 terms;
            scale (pi/2) E|<t, W>| = (6/pi) E|<t, A>|), and the law of (1/9) sum_d |X_d|.
    Part 3. Direct annealed simulation of N MAD(N)/ln M at M = 10^12 and 10^18 with the exact floor
            sums of s3_temporal_laws.py (read from that file).

Usage
    python3 -I s4_e1_benford_stable_law.py [series_samples] [direct_samples]     defaults 20000, 20000

Output
    Part 1: E|A_d| and rho_d for digits 1, 9, 4, 2 with the references 1/12 and 1/18.  Part 2: the
    median of |X_d| for each digit and the quantiles of the MAD limit.  Part 3: the quantiles of the
    direct simulation.  Saved log: s4_e1_benford_stable_law_output.txt.

Runtime
    About 20 s.

Dependencies
    Python 3.8+, NumPy, mpmath (through s3_temporal_laws.py).

Reproducibility
    Seeds fixed: numpy default_rng(20261112) for part 2, random.Random(5) for part 3.

References
    Dolgopyat and Sarig (2020). Quenched and annealed temporal limit theorems for
        circle rotations. Asterisque 415.
    LePage, Woodroofe and Zinn (1981). Convergence to a stable distribution via
        order statistics. Ann. Probab. 9, 624-632.

Notes
    Written in session S4 (experiment E1), when the law was a conjecture; Theorem 5.6 now proves it.
"""
import math, random, sys, os
import numpy as np

S_series = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
S_direct = int(sys.argv[2]) if len(sys.argv) > 2 else 20000

assert S_series >= 1 and S_direct >= 1, "both sample sizes must be positive integers"
def Th(y):
    """Theta(y) = ({y}^2 - {y} + 1/6)/2, vectorized.

    Parameters
    ----------
    y : numpy.ndarray or float
        Argument.

    Returns
    -------
    numpy.ndarray or float
        Theta(y).
    """
    y = np.mod(y, 1.0)
    return (y * y - y + 1.0 / 6.0) / 2.0

# ---- Part 1: quadrature of E|A_d| ----
def phases(s, t, w):
    """Phases u_d = q log10 d mod 1 for d = 1..10 from three independent phases.

    Parameters
    ----------
    s : array
        q log10 2 mod 1.
    t : array
        q log10 3 mod 1.
    w : array
        q log10 7 mod 1.

    Returns
    -------
    dict
        d -> u_d, with the rational relations kept.
    """
    return {1: 0 * s, 2: s, 3: t, 4: 2 * s, 5: -s, 6: s + t, 7: w, 8: 3 * s, 9: 2 * t, 10: 0 * s}

def EabsA(d, n):
    """E|A_d| by midpoint quadrature on a grid of n points per variable.

    Parameters
    ----------
    d : int
        Digit 1, 2, 4 or 9 (the cases printed).
    n : int
        Grid size per variable.

    Returns
    -------
    float
        The quadrature value of E|A_d|.
    """
    g = (np.arange(n) + 0.5) / n
    th = g[:, None]
    vals = []
    # integrate over theta and the needed phases (dimension depends on digit)
    if d in (1, 9):
        u = g[None, :]
        L = {1: (0 * u, u), 9: (u, 0 * u)}[d]          # one free phase
        A = Th(th - L[0]) - Th(-L[0]) - Th(th - L[1]) + Th(-L[1])
        return float(np.mean(np.abs(A)))
    if d == 4:
        s = g[None, :]
        # digit 4: phases (2s, -s), one free phase (Supplement S3.9)
        A = Th(th - 2 * s) - Th(-2 * s) - Th(th + s) + Th(s)
        return float(np.mean(np.abs(A)))
    # two independent phases: average over a 3-D grid in chunks
    tot = 0.0
    for i in range(n):
        u1 = g[i]
        u2 = g[None, None, :]
        A = Th(th[:, :, None] - u1) - Th(-u1) - Th(th[:, :, None] - u2) + Th(-u2)
        tot += float(np.mean(np.abs(A[:, 0, :])))
    return tot / n

print("Part 1: rho_d = (6/pi) E|A_d| (midpoint quadrature, two resolutions)")
for d, n in ((1, 4000), (9, 4000), (4, 4000), (2, 600)):
    # two resolutions: their agreement checks the quadrature; rho_d = (6/pi) E|A_d| (Theorem 5.6)
    a1, a2 = EabsA(d, n // 2), EabsA(d, n)
    print(f"  digit {d}: E|A| = {a1:.6f} (n={n//2}), {a2:.6f} (n={n});  rho = {6 / math.pi * a2:.6f}")
print(f"  references: 1/12 = {1/12:.6f} -> 1/(2 pi) = {1/(2*math.pi):.6f};  1/18 = {1/18:.6f} -> 1/(3 pi) = {1/(3*math.pi):.6f}")

# ---- Part 2: LePage series for the joint law ----
rng = np.random.default_rng(20261112)
def sample_A(m):
    """m independent samples of the amplitude vector A = (A_1, ..., A_9).

    Parameters
    ----------
    m : int
        Number of samples.

    Returns
    -------
    numpy.ndarray
        Array of shape (m, 9).
    """
    s, t, w, th = rng.random(m), rng.random(m), rng.random(m), rng.random(m)
    U = [0 * s, s, t, 2 * s, -s, s + t, w, 3 * s, 2 * t, 0 * s]   # u_1..u_10
    return np.stack([Th(th - U[d]) - Th(-U[d]) - Th(th - U[d + 1]) + Th(-U[d + 1]) for d in range(9)], axis=1)

K = 400
X = np.zeros((S_series, 9))
for i in range(S_series):
    # LePage series: Gamma_k are the arrival times of a unit Poisson process
    G = np.cumsum(rng.exponential(size=K))
    eps = rng.choice([-1.0, 1.0], size=K)
    W = (12 / math.pi ** 2) * sample_A(K)
    # X = sum_k Gamma_k^{-1} eps_k W_k, a symmetric 1-stable vector
    X[i] = (eps / G) @ W
# (1/9) sum_d |X_d|: the limit of N MAD(N)/ln M
mad_model = np.mean(np.abs(X), axis=1)
print("\nPart 2: LePage model (K = 400 terms per sample)")
for d in range(9):
    print(f"  digit {d+1}: median|X_d| = {np.median(np.abs(X[:, d])):.4f}")
print(f"  MAD* = (1/9) sum |X_d|: quantiles 25/50/75/90% = " + ", ".join(f"{np.quantile(mad_model, q):.4f}" for q in (.25, .5, .75, .9)))

# ---- Part 3: direct annealed simulation of N MAD / ln M ----
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "s3_temporal_laws.py")).read().split("rng = random.Random(seed)")[0]
argv_save = sys.argv; sys.argv = [sys.argv[0], "1"]
ns = {}
exec(src, ns)
sys.argv = argv_save
r2 = random.Random(5)
print("\nPart 3: direct annealed N MAD(N)/ln M (r with a density, N uniform)")
for M in (10 ** 12, 10 ** 18):
    L = math.log(M)
    v = []
    for _ in range(S_direct):
        p = r2.randrange(1, ns["Q"]); N = r2.randrange(1, M + 1)
        dd = ns["digit_dev"](p, N)
        # N MAD(N)/ln M = (1/9) sum_d |Delta_N(d)|/ln M
        v.append(sum(abs(x) for x in dd) / 9 / L)
    v = np.array(v)
    print(f"  M = 1e{round(math.log10(M))}: quantiles 25/50/75/90% = " + ", ".join(f"{np.quantile(v, q):.4f}" for q in (.25, .5, .75, .9)))
