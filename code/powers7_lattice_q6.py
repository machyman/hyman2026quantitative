"""powers7_lattice_q6.py -- exact MAD(510) for 7^n from the lattice lemma, against a direct count.

Paper anchor (hyman2026quantitative v2_5_5)
    Supplement Proposition S7.6(i)-(ii) (Powers of 7: certified trapping window): MAD(510) = 5.985e-4
    computed exactly from Lemma 2.5(b) with k = 6, q_6 = 510, q_7 = 2,455,069, and the lower bound
    D_N >= (1 - N/q_7)/510 of Lemma 2.5(a).  The script also prints the coefficient
    1/log phi + M/log(M+1) of Niederreiter's bound (Supplement Theorem S7.4): 13.25 for M = 42, the
    value quoted in Example S7.3 and Proposition S7.5.

Method
    Lemma 2.5(b) gives the count at N = q_6 for each digit boundary b = log10(d+1) with
    ||q_6 b|| > q_6/q_7; the script checks this hypothesis for every boundary, forms the nine
    deviations and MAD(510), and compares with a direct count of {n alpha}, n <= 510, at 60 digits.
    For d = 6 the boundary b = log10 7 equals alpha, so the point {alpha} sits exactly at b, outside
    [0, b); the script corrects that one count.

Usage
    python3 -I powers7_lattice_q6.py

Output
    delta_6, the eight boundary checks, MAD(510) from the lemma and directly, the lower bound at
    N = q_7/2, the Niederreiter coefficients for M = 1, 2, 42, 278, 4813, the first N with
    (3 + 13.25 log N)/N < 0.01 and that bound at N = 10^6.  Saved log: powers7_lattice_q6_output.txt.

Runtime
    Under 1 s.

Dependencies
    Python 3.8+, mpmath.

Reproducibility
    Deterministic: no random input.  mpmath at 60 digits.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.
    Khinchin (1964). Continued Fractions. University of Chicago Press.
"""
from mpmath import mp, mpf, log10, floor, frac
mp.dps = 60
al = log10(mpf(7))
q6, q7, p6 = 510, 2455069, 431
# delta_6 = q_6 alpha - p_6 > 0: the sign that enters Lemma 2.5(b)
d6 = q6*al - p6
print("delta_6 =", mp.nstr(d6, 8), "(positive: even-order convergent below alpha)")
# hypothesis of Lemma 2.5(b): ||q_6 b|| > q_6/q_7 for every boundary b
thr = mpf(q6)/q7
S = [mpf(0)]
for d in range(1, 9):
    b = log10(mpf(d+1))
    t = frac(q6*b)
    dist = min(t, 1-t)
    corr = 1 if d == 6 else 0   # b = log10 7 = alpha: the point {alpha} sits exactly at b, outside [0,b)
    # Lemma 2.5(b): count - q_6 b = 1 - {q_6 b} - 1[delta_6 < 0], corrected at b = alpha
    S.append(1 - t - (1 if d6 < 0 else 0) - corr)
    print(f"d={d}: {{510 log10({d+1})}} = {mp.nstr(t,8)}, ||.|| = {mp.nstr(dist,6)} > q6/q7 = {mp.nstr(thr,6)}: {dist > thr}")
S.append(mpf(0))
# MAD(510) from the nine differences of the boundary deviations
mad_lemma = sum(abs(S[d] - S[d-1]) for d in range(1, 10)) / 9 / q6
# direct
counts = [0]*9
B = [log10(mpf(d)) for d in range(1, 11)]
for n in range(1, q6+1):
    x = frac(n*al)
    for d in range(9):
        if B[d] <= x < B[d+1]:
            counts[d] += 1
mad_direct = sum(abs(mpf(counts[d])/q6 - log10(1+mpf(1)/(d+1))) for d in range(9)) / 9
print("MAD(510) from lemma :", mp.nstr(mad_lemma, 10))
print("MAD(510) direct     :", mp.nstr(mad_direct, 10))
assert abs(mad_lemma - mad_direct) < mpf(10) ** -30, "Lemma 2.5(b) and the direct count disagree"
# Lemma 2.5(a): D_N >= (1 - N/q_7)/q_6 (Proposition S7.6(i))
print("lower bound D_N >= (1 - N/q7)/q6 at N = q7/2:", mp.nstr((1 - mpf(q7//2)/q7)/q6, 6))
xi = (1+mp.sqrt(5))/2
# coefficient 1/log phi + M/log(M+1) of Niederreiter's bound (Theorem S7.4); 13.25 for M = 42
c42 = 1/mp.log(xi) + 42/mp.log(43)
print("coefficient M=42:", mp.nstr(c42, 8), " M=1:", mp.nstr(1/mp.log(xi)+1/mp.log(2), 6), " M=2:", mp.nstr(1/mp.log(xi)+2/mp.log(3),6))
for M in (42, 278, 4813):
    print(M, mp.nstr(1/mp.log(xi) + M/mp.log(M+1), 6))
N = 2
while (3 + c42*mp.log(N))/N >= mpf('0.01'):
    N += 1
print("(3 + c42 log N)/N < 0.01 from N =", N)
print("bound at N=1e6, M=42:", mp.nstr((3 + c42*mp.log(10**6))/10**6, 5))
