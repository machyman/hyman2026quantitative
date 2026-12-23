"""Tests of benford_rotations.amplitude, .discrepancy and .cli."""

import argparse
import math

import numpy as np
import pytest

from benford_rotations.amplitude import (
    CAUCHY_QUARTILE_RATIO,
    DIGIT_SCALES,
    digit_amplitude,
    digit_phases,
    g_theta,
    theta,
)
from benford_rotations.cli import at_least, exit_status, parser
from benford_rotations.discrepancy import niederreiter_bound, niederreiter_coefficient, star_discrepancy

GRID = (np.arange(1200) + 0.5) / 1200


def test_theta_has_mean_zero_and_period_one():
    assert abs(theta(GRID).mean()) < 1e-6
    assert np.allclose(theta(GRID + 3), theta(GRID))


def test_theta_is_its_fourier_series():
    # Theta(y) = sum_{j >= 1} cos(2 pi j y)/(2 pi^2 j^2)
    y, j = np.array([0.1, 0.37, 0.8]), np.arange(1, 200_001)
    series = (np.cos(2 * np.pi * np.outer(y, j)) / (2 * np.pi**2 * j**2)).sum(axis=1)
    assert np.allclose(series, theta(y), atol=1e-6)


def test_the_three_values_of_the_amplitude_lemma():
    th, v = GRID[:, None], GRID[None, :]
    assert np.abs(g_theta(th, v)).mean() == pytest.approx(1 / 24, abs=2e-6)
    assert np.abs(digit_amplitude(th, 0.0, v)).mean() == pytest.approx(1 / 12, abs=2e-6)
    n = 200
    a = (np.arange(n) + 0.5) / n
    cube = np.abs(g_theta(a[:, None, None], a[None, :, None]) - g_theta(a[:, None, None], a[None, None, :]))
    assert cube.mean() == pytest.approx(1 / 18, abs=5e-5)


def test_scales_are_six_over_pi_times_the_mean_amplitude():
    th, s = GRID[:, None], GRID[None, :]
    phases = digit_phases(s, s, s)
    e4 = np.abs(digit_amplitude(th, phases[3], phases[4])).mean()
    assert 6 / math.pi * e4 == pytest.approx(DIGIT_SCALES[3], abs=1e-5)
    assert [round(r, 4) for r in DIGIT_SCALES] == [0.1592, 0.1061, 0.1061, 0.0981] + [0.1061] * 4 + [0.1592]


def test_phases_match_the_logarithms():
    logs = [math.log10(d) for d in range(1, 11)]
    phases = digit_phases(logs[1], logs[2], logs[6])
    for value, u in zip(logs, phases, strict=True):
        assert abs(value - float(u) - round(value - float(u))) < 1e-12


def test_cauchy_quartile_ratio():
    assert CAUCHY_QUARTILE_RATIO == pytest.approx(1 + math.sqrt(2))


def test_star_discrepancy_against_the_definition():
    rng = np.random.default_rng(3)
    for n in (1, 2, 7, 30):
        x = rng.random(n)
        # the supremum over [0, t) is attained as t tends to a point from either side
        brute = max(max(abs(np.sum(x < t) / n - t), abs(np.sum(x <= t) / n - t)) for t in [*x, 1.0])
        assert star_discrepancy(x) == pytest.approx(brute)


@pytest.mark.parametrize("points", [[], [1.2], [-0.1]])
def test_star_discrepancy_rejects(points):
    with pytest.raises(ValueError, match="at least one point"):
        star_discrepancy(points)


def test_niederreiter_bound_holds_for_the_golden_ratio():
    golden = (math.sqrt(5) - 1) / 2
    for n in (10, 100, 1000):
        assert star_discrepancy(np.arange(1, n + 1) * golden % 1) < niederreiter_bound(n, 1)


def test_niederreiter_input():
    assert niederreiter_coefficient(1) == pytest.approx(3.52078, abs=1e-5)
    with pytest.raises(ValueError, match="N must be"):
        niederreiter_bound(0, 1)


def test_argument_types():
    assert at_least(3)("3") == 3
    for text in ("2", "x", "3.5", ""):
        with pytest.raises(argparse.ArgumentTypeError, match="integer >= 3"):
            at_least(3)(text)


def test_exit_status_and_parser(capsys):
    assert [exit_status(p, plant) for p in (True, False) for plant in (False, True)] == [0, 1, 1, 0]
    assert parser("doc", plant=True).parse_args([]).plant is False
    with pytest.raises(SystemExit) as stop:
        parser("doc").parse_args(["--plant"])
    assert stop.value.code == 2
    assert "unrecognized" in capsys.readouterr().err
