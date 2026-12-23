"""Theta, G_theta, the digit phases and the Cauchy scales of the annealed law.

Author:         James M. Hyman, Department of Mathematics, Tulane University
Version:        v1_0_0 (2026-12-22)
Source:         J. M. Hyman, A Zero-One Law for Fixed Intervals under Irrational Rotations (manuscript)
BibTeX key:     hyman2026quantitative
Source version: v2_5_7
Implements:     Lemma 5.8 [lem:amplitude] and the scales of Theorem 5.6 [thm:annealed]
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["CAUCHY_QUARTILE_RATIO", "DIGIT_SCALES", "digit_amplitude", "digit_phases", "g_theta", "theta"]

# rho_d for d = 1..9: 1/(2 pi) for the digits 1 and 9, 4 ln 2/(9 pi) for 4, 1/(3 pi) for the others
DIGIT_SCALES = (
    1 / (2 * math.pi),
    1 / (3 * math.pi),
    1 / (3 * math.pi),
    4 * math.log(2) / (9 * math.pi),
    1 / (3 * math.pi),
    1 / (3 * math.pi),
    1 / (3 * math.pi),
    1 / (3 * math.pi),
    1 / (2 * math.pi),
)
CAUCHY_QUARTILE_RATIO = math.tan(3 * math.pi / 8)  # upper quartile of |X| over its median, X Cauchy: 2.414


def theta(y: ArrayLike) -> NDArray[np.float64]:
    """Theta(y) = ({y}^2 - {y})/2 + 1/12, one half of the second Bernoulli polynomial of {y}.

    Parameters
    ----------
    y : array_like
        Real argument.

    Returns
    -------
    numpy.ndarray
        Theta(y), with values in [-1/24, 1/12].

    Examples
    --------
    >>> round(float(theta(0.0)), 6), round(float(theta(0.5)), 6)
    (0.083333, -0.041667)
    >>> bool(np.isclose(theta(-0.25), theta(0.25)))
    True
    """
    f = np.mod(y, 1.0)
    return (f * f - f + 1.0 / 6.0) / 2.0


def g_theta(th: ArrayLike, v: ArrayLike) -> NDArray[np.float64]:
    """G_theta(v) = Theta(theta + v) - Theta(v), the amplitude of one endpoint.

    Parameters
    ----------
    th : array_like
        Resonance phase theta.
    v : array_like
        Endpoint phase v.

    Returns
    -------
    numpy.ndarray
        G_theta(v).

    Examples
    --------
    >>> round(float(g_theta(0.25, 0.0)), 6)
    -0.09375
    >>> float(g_theta(0.0, 0.3))
    0.0
    """
    return theta(np.add(th, v)) - theta(v)


def digit_phases(s: ArrayLike, t: ArrayLike, w: ArrayLike) -> list[NDArray[np.float64]]:
    """Phases q log10 d mod 1 for d = 1..10 from three independent phases.

    log10 4, 5, 6, 8 and 9 are integer combinations of 1, log10 2 and log10 3, so their phases are
    tied to s and t; for instance log10 5 = 1 - log10 2 gives -s.

    Parameters
    ----------
    s, t, w : array_like
        q log10 2, q log10 3 and q log10 7, mod 1.

    Returns
    -------
    list of numpy.ndarray
        Entry d - 1 is the phase of log10 d (not reduced mod 1).

    Examples
    --------
    >>> [round(float(u), 2) for u in digit_phases(0.1, 0.2, 0.5)]
    [0.0, 0.1, 0.2, 0.2, -0.1, 0.3, 0.5, 0.3, 0.4, 0.0]
    >>> len(digit_phases(0.0, 0.0, 0.0))
    10
    """
    s, t, w = np.asarray(s, float), np.asarray(t, float), np.asarray(w, float)
    zero = 0 * s
    return [zero, s, t, 2 * s, -s, s + t, w, 3 * s, 2 * t, zero]


def digit_amplitude(th: ArrayLike, left: ArrayLike, right: ArrayLike) -> NDArray[np.float64]:
    """Amplitude A of the interval whose endpoints have phases ``left`` and ``right``.

    Parameters
    ----------
    th : array_like
        Resonance phase theta.
    left, right : array_like
        Phases of the two endpoints.

    Returns
    -------
    numpy.ndarray
        A = G_theta(-left) - G_theta(-right).

    Examples
    --------
    >>> float(digit_amplitude(0.3, 0.2, 0.2))
    0.0
    >>> grid = (np.arange(1000) + 0.5) / 1000
    >>> a1 = digit_amplitude(grid[:, None], 0.0, grid[None, :])   # digit 1: E|A| = 1/12
    >>> round(float(np.mean(np.abs(a1))), 5)
    0.08333
    """
    return g_theta(th, np.negative(left)) - g_theta(th, np.negative(right))
