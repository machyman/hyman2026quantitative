"""powers2_certified_mad.py -- certified MAD(N) for the leading digits of 2^n, every N in a range.

Paper anchor (hyman2026quantitative v2_5_5)
    Supplement Proposition S7.5 (Powers of 2: certified finite range): MAD(N) <= 0.31 (log10 N)^2/N for
    100 <= N <= 10^6, with maximum 0.3007 of MAD(N) N/(log10 N)^2 at N = 146.

Method
    alpha and the digit boundaries log10 d are integers scaled by 10^P (P = 60 digits, from mpmath at
    80 digits).  {n alpha} is computed exactly as (n A) mod 10^P, with accumulated error below
    (n + 2) 10^-P.  The script records the smallest distance from any {n alpha} to a digit boundary;
    when it exceeds the error bound, every leading digit is certified.  MAD(N) =
    (1/9) sum_d |P_N(d) - log10(1 + 1/d)| is then exact up to float rounding of the final sums
    (relative error about 1e-15).
    Exact boundary hits occur only for 2^1 = 2, 2^2 = 4 and 2^3 = 8, so the first 64 digits are taken
    from the exact integers and the boundary-gap check starts at n = 65.

Usage
    python3 -I powers2_certified_mad.py [Nmax] [Nmin]     defaults Nmax = 1000000, Nmin = 100

Output
    The range, the smallest boundary distance, the error bound and whether the digits are certified,
    the maximum of MAD(N) N/(log10 N)^2 and where it occurs, and the constant rounded up to two
    decimals.  Saved log: powers2_certified_mad_output.txt (default arguments).

Runtime
    About 2 s.

Dependencies
    Python 3.8+, mpmath.

Reproducibility
    Deterministic: no random input.  Exact integer or interval arithmetic throughout.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.

Notes
    Written for review finding G55T-3; the statement numbers above are those of v2_5_5.
"""
import math
import sys
from mpmath import mp, mpf, log10, floor

Nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
Nmin = int(sys.argv[2]) if len(sys.argv) > 2 else 100
assert 2 <= Nmin <= Nmax, "need 2 <= Nmin <= Nmax"
P = 60
mp.dps = 80
SCALE = 10 ** P
# alpha = log10 2 scaled by 10^P; rounding error below 1 unit
A = int(floor(log10(mpf(2)) * SCALE))                    # alpha * 10^P, error < 1
B = [int(floor(log10(mpf(d)) * SCALE)) for d in range(1, 11)]   # boundaries, B[0]=0, B[9]=SCALE
B[9] = SCALE
p = [math.log10(1 + 1 / d) for d in range(1, 10)]

counts = [0] * 9
worst_ratio, worst_N = 0.0, None
min_gap = SCALE
x = 0
for n in range(1, Nmax + 1):
    # {n alpha} = n A mod 10^P, updated by one addition
    x += A
    if x >= SCALE:
        x -= SCALE
    # digit d with B[d-1] <= x < B[d]
    lo, hi = 0, 9
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if x >= B[mid]:
            lo = mid
        else:
            hi = mid
    if n <= 64:
        # exact digits for small n: 2^1, 2^2, 2^3 sit exactly on digit boundaries
        exact = int(str(2 ** n)[0]) - 1
        lo = exact
    else:
        # distance to the nearest boundary: the certificate for this digit
        g = min(x - B[lo], B[lo + 1] - x)
        if g < min_gap:
            min_gap = g
    counts[lo] += 1
    if n >= Nmin:
        mad = sum(abs(counts[d] / n - p[d]) for d in range(9)) / 9
        # the ratio of Proposition S7.5: MAD(N) N/(log10 N)^2
        r = mad * n / math.log10(n) ** 2
        if r > worst_ratio:
            worst_ratio, worst_N = r, n

err_bound = Nmax + 2                       # accumulated rounding, in units of 10^-P
print(f"range {Nmin} <= N <= {Nmax}")
print(f"min distance from {{n alpha}} to a digit boundary: {min_gap / SCALE:.3e}")
print(f"error bound on {{n alpha}}: {err_bound / SCALE:.3e}  ->  digits certified: {min_gap > err_bound}")
print(f"max over N of MAD(N) * N / (log10 N)^2 = {worst_ratio:.6f} at N = {worst_N}")
print(f"certified constant (rounded up to 2 decimals): {math.ceil(worst_ratio * 100) / 100:.2f}")
