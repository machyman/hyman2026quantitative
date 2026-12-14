"""powers7_mad_profile.py -- MAD(N) for the leading digits of 7^n across the trapping window [q_6, q_7].

Paper anchor (hyman2026quantitative v2_5_5)
    Supplement Proposition S7.6(iii) and the sentence after it: MAD(N) >= 2.9e-4 for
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
    Python 3.8+, mpmath.

Reproducibility
    Deterministic: no random input.  Exact integer or interval arithmetic throughout.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.

Notes
    Written for review findings G55T-5, G55T-6 and C3-4; numbers above are those of v2_5_5.
"""
import math
import sys
from mpmath import mp, mpf, log10, floor

Nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 3_000_000
Nmin = int(sys.argv[2]) if len(sys.argv) > 2 else 100
assert 2 <= Nmin <= Nmax, "need 2 <= Nmin <= Nmax"
P = 60
mp.dps = 80
SCALE = 10 ** P
# alpha = log10 7 scaled by 10^P (Proposition S7.6)
A = int(floor(log10(mpf(7)) * SCALE))
B = [int(floor(log10(mpf(d)) * SCALE)) for d in range(1, 11)]
B[9] = SCALE
p = [math.log10(1 + 1 / d) for d in range(1, 10)]

q6, q7 = 510, 2455069
# N at which MAD(N) is reported: q_6, q_7, q_7 + q_6 and fractions of q_7
marks = {q6, q7, q7 + q6, q7 // 2, q7 // 10, q7 // 100, 9 * q7 // 10, 99 * q7 // 100}
counts = [0] * 9
min_mad, min_N = 1.0, None
fracs = (0.25, 0.5, 0.75, 0.8)
win = {f: (1.0, None) for f in fracs}
min_gap = SCALE
x = 0
out = {}
for n in range(1, Nmax + 1):
    # {n alpha} = n A mod 10^P, by one addition
    x += A
    if x >= SCALE:
        x -= SCALE
    # binary search for the digit interval that contains x
    lo, hi = 0, 9
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if x >= B[mid]:
            lo = mid
        else:
            hi = mid
    if n >= 2:
        # distance to the nearest boundary: the certificate
        g = min(x - B[lo], B[lo + 1] - x)
        if g < min_gap:
            min_gap = g
    counts[lo] += 1
    if n >= Nmin:
        # MAD(N) = (1/9) sum_d |P_N(d) - p_d|
        mad = sum(abs(counts[d] / n - p[d]) for d in range(9)) / 9
        if mad < min_mad:
            min_mad, min_N = mad, n
        # minimum over [Nmin, f q_7]: f = 1/2 gives Proposition S7.6(iii)
        for f in fracs:
            # minimum of MAD on [Nmin, f q_7]
            if n <= f * q7 and mad < win[f][0]:
                win[f] = (mad, n)
        if n in marks:
            out[n] = mad

print(f"range {Nmin} <= N <= {Nmax}")
# certificate: the smallest gap exceeds the accumulated error Nmax + 2
print(f"digits certified: {min_gap > Nmax + 2} (min boundary gap {min_gap / SCALE:.3e})")
print(f"min MAD(N) over the range: {min_mad:.3e} at N = {min_N}")
for f in fracs:
    print(f"min MAD(N) over [{Nmin}, {f} q7]: {win[f][0]:.3e} at N = {win[f][1]}")
for n in sorted(out):
    print(f"MAD({n}) = {out[n]:.3e}   (N/q7 = {n / q7:.4f})")
