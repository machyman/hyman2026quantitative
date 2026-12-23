#!/usr/bin/env python3
"""s8_prime_digits_check.py -- leading digits of the primes (historical; not used by v2_5_7).

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v2_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Paper anchor
    None in v2_5_7.  The script checked a proposition of the v1_5_1 Supplement ('primes: uniform':
    pi_d(N)/pi(N) -> 1/9), which was removed (ruling R18).  The word 'prime' in v2_5_7 refers to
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
    Python 3.10+, NumPy; the package benford_rotations in code/.

Reproducibility
    Deterministic: no random input.

References
    Diaconis (1977). The distribution of leading digits and uniform distribution mod 1.
        Ann. Probab. 5, 72-81.

Notes
    Kept as the record of the check that led to the removal.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from benford_rotations.cli import parser

__all__ = ["leading_digits", "main", "primes_up_to"]

NMAX = 2 * 10**8  # needs about 200 MB for the sieve and 90 MB for the primes
N_VALUES = (10**4, 2 * 10**4, 5 * 10**4, 10**6, 2 * 10**6, 5 * 10**6, 10**8, 2 * 10**8)


def primes_up_to(n: int) -> np.ndarray:
    """Primes p <= n by the sieve of Eratosthenes.

    Parameters
    ----------
    n : int
        Limit, at least 2.

    Returns
    -------
    numpy.ndarray of int64
        The primes in increasing order.

    Raises
    ------
    ValueError
        If ``n`` is less than 2.

    Examples
    --------
    >>> primes_up_to(20).tolist()
    [2, 3, 5, 7, 11, 13, 17, 19]
    >>> primes_up_to(1)
    Traceback (most recent call last):
        ...
    ValueError: n must be at least 2, got 1
    """
    if n < 2:
        raise ValueError(f"n must be at least 2, got {n}")
    sieve = np.ones(n + 1, dtype=bool)
    sieve[:2] = False
    for i in range(2, int(n**0.5) + 1):
        if sieve[i]:
            sieve[i * i :: i] = False
    return np.nonzero(sieve)[0]


def leading_digits(values: np.ndarray) -> np.ndarray:
    """Leading decimal digits of positive integers below 10^15.

    Parameters
    ----------
    values : numpy.ndarray of int
        Positive integers.

    Returns
    -------
    numpy.ndarray of int64
        Digits 1..9.

    Raises
    ------
    ValueError
        If a value is not positive.

    Examples
    --------
    >>> leading_digits(np.array([7, 11, 97, 997, 1009])).tolist()
    [7, 1, 9, 9, 1]
    >>> leading_digits(np.array([0]))
    Traceback (most recent call last):
        ...
    ValueError: values must be positive
    """
    if values.min() < 1:
        raise ValueError("values must be positive")
    # thresholds in exact integers, so a value next to a power of ten cannot be misread
    powers = 10 ** np.arange(16, dtype=np.int64)
    return values // powers[np.searchsorted(powers, values, side="right") - 1]


def main(argv: list[str] | None = None) -> int:
    """Print the share of leading digit 1 among the primes; see the header."""
    parser(__doc__).parse_args(argv)
    primes = primes_up_to(NMAX)
    lead = leading_digits(primes)
    print("N            pi(N)       pi_1/pi   MAD vs uniform")
    for n in N_VALUES:
        k = np.searchsorted(primes, n, side="right")
        share = np.bincount(lead[:k], minlength=10)[1:] / k
        # deviation from the uniform law 1/9, not from Benford's law
        print(f"{n:>10d} {k:>10d}   {share[0]:.4f}    {np.mean(np.abs(share - 1 / 9)):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
