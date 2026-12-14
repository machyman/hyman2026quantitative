"""optimality_nstar_check.py -- numerical evidence on Problem S7.7: MAD along N* = q_K + q_{K-2} + ...

Paper anchor (hyman2026quantitative v2_5_5)
    Supplement Problem S7.7 (Lower bound for MAD at bounded type) and Remark S7.8; the evidence is
    reported in Supplement Section S9 (bounded type: dimensions and evidence), where N*_K =
    q_K + q_{K-2} + q_{K-4} + ... uses alternate convergent levels.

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
    Python 3.8+, mpmath.

Reproducibility
    Deterministic: no random input.  Exact integer or interval arithmetic throughout.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.
    Drmota and Tichy (1997). Sequences, Discrepancies and Applications. Springer.

Notes
    Written when the question was Problem 4.9; the statement numbers above are those of v2_5_5.
"""
import math
import sys
from mpmath import mp, mpf, log10, floor, sqrt

Nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
assert Nmax >= 100, "Nmax must be at least 100"
P = 60
mp.dps = 80
SCALE = 10 ** P
B = [int(floor(log10(mpf(d)) * SCALE)) for d in range(1, 11)]
B[9] = SCALE
p = [math.log10(1 + 1 / d) for d in range(1, 10)]


def cf(x, n=40):
    """First n partial quotients of x by the Gauss map, at the working precision.

    Parameters
    ----------
    x : mpmath.mpf
        Positive real number.
    n : int, optional
        Number of quotients (default 40).

    Returns
    -------
    list of int
        [a_0, a_1, ...]; shorter if x is rational at this precision.
    """
    a = []
    for _ in range(n):
        # Gauss map: a_i = floor(x), then x -> 1/(x - a_i)
        ai = int(floor(x))
        a.append(ai)
        x = x - ai
        if x == 0:
            break
        x = 1 / x
    return a


def run(name, alpha, r_int=None):
    """Compute MAD(N*_K) for every N*_K <= Nmax and print the ratios.

    Parameters
    ----------
    name : str
        Label printed in the header.
    alpha : mpmath.mpf
        log10 r.
    r_int : int or None, optional
        r when it is an integer, for exact small powers.
    """
    a = cf(alpha)
    # q_0 = 1, q_1 = a_1
    q = [1, a[1]]
    for k in range(2, len(a)):
        # q_k = a_k q_{k-1} + q_{k-2}
        q.append(a[k] * q[-1] + q[-2])
    nstars = []
    for K in range(1, len(q)):
        # N*_K = q_K + q_{K-2} + ...: alternate convergent levels (Supplement S9)
        N = sum(q[j] for j in range(K, -1, -2))
        if N > Nmax:
            break
        nstars.append((K, N))
    # {alpha} scaled by 10^P
    A = int(floor((alpha % 1) * SCALE))
    targets = {N: K for K, N in nstars}
    counts = [0] * 9
    x = 0
    gap = SCALE
    res = []
    for n in range(1, max(targets) + 1):
        # {n alpha} = n A mod 10^P, exactly
        x = (x + A) % SCALE
        lo, hi = 0, 9
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if x >= B[mid]:
                lo = mid
            else:
                hi = mid
        if r_int is not None and n <= 64:
            lo = int(str(r_int ** n)[0]) - 1   # exact digit; small powers can sit on a boundary
        else:
            # distance to the nearest boundary: the certificate
            gap = min(gap, x - B[lo], B[lo + 1] - x)
        counts[lo] += 1
        if n in targets:
            # MAD(N) at N = N*_K
            mad = sum(abs(counts[d] / n - p[d]) for d in range(9)) / 9
            # the ratio MAD(N*) N*/log N* that Problem S7.7 asks to bound below
            res.append((targets[n], n, mad, mad * n / math.log(n) if n > 1 else float("nan")))
    print(f"== {name}: alpha = {mp.nstr(alpha % 1, 12)}, partial quotients a_1..a_15 = {a[1:16]}")
    print(f"   digits certified: {gap > max(targets) + 2} (min boundary gap {gap / SCALE:.2e})")
    for K, N, mad, ratio in res:
        print(f"   K={K:2d} N*={N:8d} MAD={mad:.3e}  MAD*N/log N={ratio:.4f}")
    rs = [r for K, N, m, r in res if N >= 100]
    # the minimum ratio over N* >= 100: the evidence on Problem S7.7
    print(f"   min ratio over N* >= 100: {min(rs):.4f}")


phi = (1 + sqrt(5)) / 2
run("golden ratio", log10(phi))
run("r = 2", log10(mpf(2)), 2)
run("r = 3", log10(mpf(3)), 3)
