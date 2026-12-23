"""Tests of benford_rotations.continued."""

import random
from fractions import Fraction

import pytest
from mpmath import iv, log10, mpf, pi, workdps

from benford_rotations.continued import (
    certified_quotients,
    convergents,
    distance_to_integer,
    fractional_part,
    gauss_quotients,
    log10_fraction,
    log10_interval,
    log10_scaled,
    sample_quotient,
)


def euclid(x: Fraction) -> list[int]:
    out = []
    while True:
        a = x.numerator // x.denominator
        out.append(a)
        x -= a
        if x == 0:
            return out
        x = 1 / x


def test_convergents_recover_the_fraction():
    rng = random.Random(1)
    for _ in range(200):
        q = rng.randrange(2, 10**6)
        x = Fraction(rng.randrange(1, q), q)
        a0, *rest = euclid(x)
        assert Fraction(*convergents(rest, a0)[-1]) == x


def test_convergents_are_unimodular():
    chain = convergents([1, 5, 2, 5, 6, 1, 4813, 1, 1, 2])
    for (p0, q0), (p1, q1) in zip(chain[:-1], chain[1:], strict=True):
        assert abs(p1 * q0 - p0 * q1) == 1


def test_convergents_without_quotients():
    assert convergents([]) == [(0, 1)]


def test_convergents_reject_zero():
    with pytest.raises(ValueError, match="at least 1"):
        convergents([1, 0, 2])


def test_certified_quotients_agree_with_a_precise_gauss_map():
    with workdps(300):
        reference = gauss_quotients(log10(mpf(7)), 101)
    assert certified_quotients(log10_interval(7), 101) == reference


def test_certified_quotients_stop_when_the_interval_cannot_decide():
    iv.dps = 15
    wide = iv.mpf(["0.4142", "0.4143"])
    assert certified_quotients(wide, 50) == [0, 2, 2, 2, 2]


def test_certified_quotients_reject_no_terms():
    with pytest.raises(ValueError, match="terms"):
        certified_quotients(log10_interval(2), 0)


def test_gauss_quotients_of_pi():
    with workdps(60):
        assert gauss_quotients(+pi, 10) == [3, 7, 15, 1, 292, 1, 1, 1, 2, 1]


@pytest.mark.parametrize("d", [2, 3, 7, 9])
def test_log10_scaled_is_the_floor(d):
    scale = 10**60
    value = log10_scaled(d, scale)
    with workdps(120):
        exact = log10(mpf(d)) * scale
        assert value <= exact < value + 1


def test_log10_scaled_at_the_ends():
    assert log10_scaled(1, 1 << 200) == 0
    assert log10_scaled(10, 1 << 200) == 1 << 200


@pytest.mark.parametrize(("x", "scale"), [(0, 10), (2, 0)])
def test_log10_scaled_rejects(x, scale):
    with pytest.raises(ValueError, match="need x >= 1"):
        log10_scaled(x, scale)


def test_log10_fraction_is_below_the_logarithm():
    assert 0 <= float(log10_fraction(2)) - 0.30102999566398120 < 1e-16


def test_parts_of_a_fraction():
    x = Fraction(-7, 3)
    assert fractional_part(x) == Fraction(2, 3)
    assert distance_to_integer(x) == Fraction(1, 3)
    assert distance_to_integer(Fraction(5)) == 0


def test_sample_quotient_follows_its_law():
    # P(a >= m) = (1 + s)/(m + s): compare three tails, five standard errors
    rng, s, n = random.Random(20261222), 0.4, 40_000
    draws = [sample_quotient(s, rng) for _ in range(n)]
    for m in (2, 5, 20):
        p = (1 + s) / (m + s)
        found = sum(a >= m for a in draws) / n
        assert abs(found - p) < 5 * (p * (1 - p) / n) ** 0.5


def test_sample_quotient_survives_a_zero_draw():
    class Zero(random.Random):
        def random(self):
            return 0.0

    assert sample_quotient(0.0, Zero()) > 10**200
