"""s3_quenched_logsampling.py -- quenched log-sampling test for a fixed base.

Paper anchor (hyman2026quantitative v2_5_5)
    Section 5.2, the discussion of Theorem 5.4 and Remark 5.5: for a fixed base the deviations have no
    temporal limit law.  The test asks whether sampling ln N uniformly restores a universal law; it
    does not (median |X| differs across alpha and from the annealed scale 1/(3 pi) of digit 2).

Method
    For fixed alpha, sample N with ln N uniform on [ln 10^3, ln M] and record Delta_N(d)/ln N for
    d = 2 and 4.  Bases: log10 2, log10 3, 1/phi and four random alpha.  The exact floor-sum counts of
    s3_temporal_laws.py are used (that file is read and executed up to its sampling loop).

Usage
    python3 -I s3_quenched_logsampling.py [samples]     default 20000 (s3_temporal_laws.py alongside)

Output
    For M = 10^9 and 10^18, one line per alpha with median |X|, q75/median and the median, for d = 2
    and d = 4.  Saved log: s3_quenched_logsampling_output.txt.

Runtime
    About 25 s.

Dependencies
    Python 3.8+, mpmath.

Reproducibility
    Seeds fixed: random.Random(99) for N, random.Random(1000 + i) for the random alpha.

References
    Dolgopyat and Sarig (2020). Quenched and annealed temporal limit theorems for
        circle rotations. Asterisque 415.
    Fruhwirth and Hauke (2024). On Birkhoff sums that satisfy no temporal
        distributional limit theorem for almost every irrational. Ann. Henri Lebesgue.

Notes
    Written in session S3 (the 'crux' test).
"""
import math, random, sys
# pass samples = 1 to s3_temporal_laws.py; only its routines run (sampling loop cut below)
sys.argv = [sys.argv[0], "1"] + sys.argv[1:]
src = open(__file__.replace("s3_quenched_logsampling.py", "s3_temporal_laws.py")).read().split("rng = random.Random(seed)")[0]
exec(src)
S2 = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
assert S2 >= 1, "samples must be a positive integer"
rng = random.Random(99)
def q_(v, t):
    """Empirical quantile of a list (lower order statistic).

    Parameters
    ----------
    v : list of float
        Sample.
    t : float
        Level in [0, 1].

    Returns
    -------
    float
        The value at position floor(t len) of the sorted sample.
    """
    v = sorted(v); return v[min(len(v) - 1, int(t * len(v)))]
# bounded type 1/phi and random alpha as controls (Theorem 5.4 concerns almost every alpha)
alphas = [("log10 2", int(mfloor(log10(mpf(2)) * Q))), ("log10 3", int(mfloor(log10(mpf(3)) * Q))),
          ("1/phi (bounded type)", int(mfloor((msqrt(5) - 1) / 2 * Q)))] + \
         [(f"random #{i}", random.Random(1000 + i).randrange(1, Q)) for i in range(1, 5)]
for M in (10 ** 9, 10 ** 18):
    print(f"M = 1e{round(math.log10(M))}: ln N uniform on [ln 1e3, ln M]; statistic Delta_N(2)/ln N and Delta_N(4)/ln N")
    for name, p in alphas:
        v2, v4 = [], []
        for _ in range(S2):
            # ln N uniform on [ln 1e3, ln M]: logarithmic sampling of the time
            N = int(math.exp(rng.uniform(math.log(1e3), math.log(M))))
            # Delta_N(d) normalized by ln N, not by ln M
            dd = digit_dev(p, N); L = math.log(N)
            v2.append(dd[1] / L); v4.append(dd[3] / L)
        a2 = [abs(x) for x in v2]; a4 = [abs(x) for x in v4]
        print(f"   {name:22s} d=2 median|X| {q_(a2, .5):.4f} q75/med {q_(a2, .75) / q_(a2, .5):.2f} median {q_(v2, .5):+.4f} | d=4 median|X| {q_(a4, .5):.4f} median {q_(v4, .5):+.4f}")
