# benford_rotations

Routines shared by the programs of this repository. Each one has a docstring with examples, and
[`tests/`](../../tests/README.md) checks it against direct counting or a second method.

| Module | What it holds |
|---|---|
| [`continued.py`](continued.py) | continued fractions: quotients certified by interval arithmetic, convergents, random quotients |
| [`digits.py`](digits.py) | certified leading digits of r^n, MAD(N) and Q_N from digit counts |
| [`floorsum.py`](floorsum.py) | exact counts of {nα} in O(log N) steps, for N as large as 10^100 |
| [`amplitude.py`](amplitude.py) | Θ, G_θ, the digit phases and the Cauchy scales of Theorem 5.6 |
| [`discrepancy.py`](discrepancy.py) | star discrepancy and Niederreiter's bound |
| [`cli.py`](cli.py) | command-line arguments and the exit status of the programs |
| [`__init__.py`](__init__.py) | the package header |

The programs find the package beside them, so nothing needs to be installed.
