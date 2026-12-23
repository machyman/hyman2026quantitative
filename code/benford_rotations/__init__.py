"""benford_rotations -- routines shared by the programs of hyman2026quantitative.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v1_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations,
                with Applications to Benford's Law (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7 (statement numbers from the .aux files of its build)

Modules
    continued    continued fractions: certified quotients, convergents, random quotients
    digits       certified leading digits of r^n, MAD and Q_N from digit counts
    floorsum     exact counts of {n alpha} in O(log N) steps by floor sums
    amplitude    Theta, G_theta, the digit phases and the Cauchy scales rho_d
    discrepancy  star discrepancy and Niederreiter's bound
    cli          argument types and the exit-status convention of the programs

The second programs (code/s10_second_programs.py) and the computer-algebra check
(code/c56_rho4_exact.py) do not import this package: they are independent of it by design.
"""

__version__ = "1.0.0"
__all__ = ["amplitude", "cli", "continued", "digits", "discrepancy", "floorsum"]
