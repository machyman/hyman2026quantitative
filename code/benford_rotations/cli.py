"""Argument types and the exit-status convention shared by the programs.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v1_0_0 (2026-12-22)
BibTeX key:     hyman2026quantitative

Exit status: 0 when a program's checks come out as they must, 1 when they do not.  A run with
--plant contains a deliberate fault, so there the checks must fail, and status 0 means that the
fault was caught.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable

__all__ = ["at_least", "exit_status", "parser"]


def at_least(low: int) -> Callable[[str], int]:
    """Argument type for argparse: an integer no smaller than ``low``.

    Parameters
    ----------
    low : int
        Smallest value accepted.

    Returns
    -------
    callable
        Converts a string to int and raises argparse.ArgumentTypeError if it is not acceptable.

    Examples
    --------
    >>> at_least(1)("12")
    12
    >>> at_least(100)("5")
    Traceback (most recent call last):
        ...
    argparse.ArgumentTypeError: must be an integer >= 100, got '5'
    """

    def convert(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            value = None
        if value is None or value < low:
            raise argparse.ArgumentTypeError(f"must be an integer >= {low}, got {text!r}")
        return value

    return convert


def parser(doc: str | None, plant: bool = False) -> argparse.ArgumentParser:
    """Argument parser that shows a program's own header as its help text.

    Parameters
    ----------
    doc : str or None
        The module docstring.
    plant : bool, optional
        Add the --plant option (run with a deliberate fault that the checks must catch).

    Returns
    -------
    argparse.ArgumentParser
        The parser.

    Examples
    --------
    >>> parser("demo", plant=True).parse_args(["--plant"]).plant
    True
    >>> parser("demo").parse_args([])
    Namespace()
    """
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    if plant:
        p.add_argument("--plant", action="store_true", help="plant a fault that the checks must catch")
    return p


def exit_status(passed: bool, plant: bool = False) -> int:
    """Exit status of a checker.

    Parameters
    ----------
    passed : bool
        Whether every check passed.
    plant : bool, optional
        Whether a fault was planted, in which case the checks must not all pass.

    Returns
    -------
    int
        0 if the outcome is the required one, 1 otherwise.

    Examples
    --------
    >>> exit_status(True), exit_status(False)
    (0, 1)
    >>> exit_status(True, plant=True), exit_status(False, plant=True)
    (1, 0)
    """
    return 0 if passed != plant else 1
