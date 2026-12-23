"""Tests of benford_rotations.floorsum against direct counting."""

import random
from fractions import Fraction

import pytest
from mpmath import mpf

from benford_rotations.digits import DigitStream
from benford_rotations.floorsum import RotationCounter, floor_sum, order_quantile, weighted_floor_sums


def test_floor_sums_against_summation():
    rng = random.Random(5)
    for _ in range(500):
        m = rng.randrange(1, 400)
        n, a, b = rng.randrange(0, 60), rng.randrange(0, 900), rng.randrange(0, 900)
        f = [(a * i + b) // m for i in range(n + 1)]
        assert floor_sum(n, m, a, b) == sum(f[:n])
        assert weighted_floor_sums(n, m, a, b) == (sum(f), sum(i * x for i, x in enumerate(f)), sum(x * x for x in f))


@pytest.mark.parametrize("args", [(-1, 3, 1, 1), (3, 0, 1, 1), (3, 3, -1, 1), (3, 3, 1, -1)])
def test_floor_sums_reject(args):
    with pytest.raises(ValueError, match="need n >= 0"):
        floor_sum(*args)
    with pytest.raises(ValueError, match="need n >= 0"):
        weighted_floor_sums(*args)


@pytest.fixture(scope="module")
def coarse():
    return RotationCounter(bits=40)


def orbit(counter, p, n, x=0):
    return [(x + k * p) % counter.Q for k in range(1, n + 1)]


def test_counts_against_the_orbit(coarse):
    rng = random.Random(6)
    for _ in range(40):
        p, n, b = rng.randrange(1, coarse.Q), rng.randrange(1, 300), rng.randrange(0, coarse.Q)
        points = orbit(coarse, p, n)
        assert coarse.count_below(p, b, n) == sum(y < b for y in points)
        ends = coarse.bounds
        assert coarse.digit_counts(p, n) == [sum(ends[i] <= y < ends[i + 1] for y in points) for i in range(9)]


def test_sawtooth_and_its_mean_against_the_orbit(coarse):
    rng = random.Random(7)
    for _ in range(40):
        p, n, x = rng.randrange(1, coarse.Q), rng.randrange(1, 200), rng.choice([0, rng.randrange(coarse.Q)])
        saw = [Fraction(y, coarse.Q) - Fraction(1, 2) for y in orbit(coarse, p, n, x)]
        assert coarse.sawtooth(p, n, x) == pytest.approx(float(sum(saw)), abs=1e-9)
        mean = sum((n + 1 - k) * s for k, s in enumerate(saw, start=1)) / n
        assert coarse.mean_sawtooth(p, x, n) == pytest.approx(float(mean), abs=1e-9)


def test_deviations_sum_to_zero():
    counter = RotationCounter.for_range(10**100)
    rng = random.Random(8)
    for _ in range(20):
        dev = counter.digit_deviations(rng.randrange(1, counter.Q), rng.randrange(1, 10**100))
        assert abs(sum(dev)) < 1e-9


def test_floor_sums_and_digit_stream_agree():
    # two methods for base 3 at N = 5000; 3 and 9 sit on boundaries, so read those counts from the stream
    counter, stream = RotationCounter(), DigitStream(3)
    for _ in stream.run(5000):
        pass
    counts = counter.digit_counts(counter.grid_log10(3), 5000)
    assert sum(abs(a - b) for a, b in zip(counts, stream.counts, strict=True)) <= 4


def test_grid_reduces_modulo_one():
    counter = RotationCounter(bits=20)
    assert counter.grid(mpf("3.25")) == 1 << 18
    assert counter.grid_log10(10) == 0


def test_counter_rejects_a_tiny_grid():
    with pytest.raises(ValueError, match="bits"):
        RotationCounter(bits=4)


def test_order_quantile():
    values = [5.0, 1.0, 4.0, 2.0, 3.0]
    assert [order_quantile(values, t) for t in (0, 0.5, 1)] == [1.0, 3.0, 5.0]
    with pytest.raises(ValueError, match="nonempty"):
        order_quantile(values, 1.5)
