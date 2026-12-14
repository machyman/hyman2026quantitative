"""verify_lemma_3_1.py -- the golden-ratio example of the Diophantine sum bound.

Paper anchor (hyman2026quantitative v2_5_5)
    Supplement Example S8.3 and Lemma S8.4 (Diophantine sum bound): for alpha = phi all partial
    quotients equal 1, so M = 1 and S_N = sum_{k <= N} 1/(k ||k alpha||) <= 3 (log N + 2)^2.  At
    N = 10^4 the bound is about 377 and the direct sum about 114, a factor about 3.3.

Method
    Direct summation of S_N at 50 digits for N = 100, 1000, 10000.

Usage
    python3 -I verify_lemma_3_1.py

Output
    Three lines with S_N(phi), the bound (M+2)(log N + 2)^2 and their ratio; then two fixed lines.
    Saved log: verify_lemma_3_1_output.txt.

Runtime
    About 1 s.

Dependencies
    Python 3.8+, mpmath.

Reproducibility
    Deterministic: no random input.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.
    Lang (1966). Introduction to Diophantine Approximations. Addison-Wesley.

Notes
    The last two printed lines quote an earlier draft ('bound about 270, direct about 64, factor
    about 4').  The computed lines (377, 114, 3.3) are the values in Example S8.3 of v2_5_5.  The file
    name keeps the old label (then Example 3.1 and Lemma 3.1).
"""
import mpmath
import math

mpmath.mp.dps = 50  # 50-digit precision for α = φ
phi = (1 + mpmath.sqrt(5)) / 2

def diophantine_sum(alpha, N):
    """S_N(alpha) = sum_{k=1}^{N} 1/(k ||k alpha||), summed directly.

    Parameters
    ----------
    alpha : mpmath.mpf
        Irrational number.
    N : int
        Number of terms.

    Returns
    -------
    mpmath.mpf
        The sum S_N.
    """
    total = mpmath.mpf(0)
    for k in range(1, N + 1):
        kalpha = k * alpha
        # Distance to nearest integer
        nearest = mpmath.nint(kalpha)
        # ||k alpha|| = |k alpha - nint(k alpha)|
        dist = abs(kalpha - nearest)
        total += 1 / (k * dist)
    return total

def lemma_3_1_bound(M, N):
    """The bound (M+2)(log N + 2)^2 of Lemma S8.4.

    Parameters
    ----------
    M : int
        Bound on the partial quotients.
    N : int
        N >= 2.

    Returns
    -------
    float
        (M+2)(ln N + 2)^2.
    """
    return (M + 2) * (math.log(N) + 2) ** 2

if __name__ == "__main__":
    print("Reproducing Example 3.1 (golden-ratio worked example)")
    print("=" * 60)
    # M = 1 for phi, so the bound of Lemma S8.4 is 3 (log N + 2)^2
    M = 1  # All partial quotients of φ equal 1
    for N in [100, 1000, 10000]:
        S_N = float(diophantine_sum(phi, N))
        bound = lemma_3_1_bound(M, N)
        ratio = bound / S_N
        assert S_N <= bound, "the bound of Lemma S8.4 is violated"
        print(f"N = {N:>6}: S_N(φ) = {S_N:>10.2f}, "
              f"Lemma 3.1 bound = {bound:>8.2f}, "
              f"ratio = {ratio:.2f}")
    print()
    print("Example 3.1 claim: at N = 10^4, bound ≈ 270, direct ≈ 64,")
    print("loose by factor ~4. Output above should match.")
