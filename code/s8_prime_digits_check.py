#!/usr/bin/env python3
"""s8_prime_digits_check.py -- leading digits of the primes (historical; not used by v2_5_5).

Paper anchor (hyman2026quantitative v2_5_5)
    None in v2_5_5.  The script checked a proposition of the v1_5_1 Supplement ('primes: uniform':
    pi_d(N)/pi(N) -> 1/9), which was removed (ruling R18).  The word 'prime' in v2_5_5 refers to
    primitive resonances, not to prime numbers.

Method
    Counts the primes up to 2 10^8 by leading digit (sieve of Eratosthenes) and reports pi_1(N)/pi(N)
    and the MAD from the uniform law at N = 10^k, 2 10^k and 5 10^k.  If the limit existed, all values
    would approach 1/9; they oscillate instead.

Usage
    python3 -I s8_prime_digits_check.py

Output
    A table of N, pi(N), pi_1/pi and the MAD from the uniform law.  Saved log:
    s8_prime_digits_check_output.txt.

Runtime
    About 3 to 20 s; about 250 MB of memory.

Dependencies
    Python 3.8+, NumPy.

Reproducibility
    Deterministic: no random input.

References
    Diaconis (1977). The distribution of leading digits and uniform distribution mod 1.
        Ann. Probab. 5, 72-81.

Notes
    Kept as the record of the check that led to the removal.
"""
import numpy as np

NMAX = 2 * 10 ** 8


def main():
    """Sieve the primes up to 2 10^8 and print the digit-1 frequency and the MAD."""
    sieve = np.ones(NMAX + 1, dtype=bool)
    sieve[:2] = False
    for i in range(2, int(NMAX ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i::i] = False
    primes = np.nonzero(sieve)[0]
    assert primes[-1] <= NMAX, "sieve range exceeded"
    # leading digit = p // 10^floor(log10 p)
    lead = (primes // 10 ** np.floor(np.log10(primes)).astype(np.int64)).astype(np.int64)
    # guard against floating error at exact powers of ten (no prime is a power of ten, but be safe)
    assert lead.min() >= 1 and lead.max() <= 9
    print("N            pi(N)       pi_1/pi   MAD vs uniform")
    # N = 10^4 ... 2 10^8: pi_1/pi oscillates (the proposition of v1_5_1 Section S2 was removed)
    for N in (10 ** 4, 2 * 10 ** 4, 5 * 10 ** 4, 10 ** 6, 2 * 10 ** 6, 5 * 10 ** 6, 10 ** 8, 2 * 10 ** 8):
        k = np.searchsorted(primes, N, side="right")
        counts = np.bincount(lead[:k], minlength=10)[1:]
        frac = counts / k
        # MAD from the uniform law 1/9 (not from Benford's law)
        mad = np.mean(np.abs(frac - 1 / 9))
        print(f"{N:>10d} {k:>10d}   {frac[0]:.4f}    {mad:.4f}")


if __name__ == "__main__":
    main()
