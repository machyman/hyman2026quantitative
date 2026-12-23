"""Tests of benford_rotations.digits."""

import math

import pytest
from mpmath import mp, mpf, sqrt

from benford_rotations.digits import BENFORD, DigitStream, mad, q_statistic, significand_digits


@pytest.mark.parametrize("base", [2, 3, 7, 12, 97])
def test_digit_stream_agrees_with_exact_integers(base):
    stream = DigitStream(base)
    assert [d for _, d in stream.run(400)] == [int(str(base**n)[0]) for n in range(1, 401)]
    assert stream.certified


def test_digit_stream_for_an_irrational_base():
    mp.dps = 80
    phi = (1 + sqrt(mpf(5))) / 2
    digits = [d for _, d in DigitStream(phi).run(200)]
    assert digits == [int(mp.nstr(phi**n, 30, min_fixed=0, max_fixed=0)[0]) for n in range(1, 201)]


def test_small_powers_on_a_boundary_need_exact_integers():
    # 2, 4 and 8 equal digit boundaries: rounded logarithms misread one of them, and the certificate says so
    stream = DigitStream(2, exact_powers=0)
    digits = [d for _, d in stream.run(10)]
    assert digits != [2, 4, 8, 1, 3, 6, 1, 2, 5, 1]
    assert not stream.certified


def test_counts_restart_with_each_run():
    stream = DigitStream(2)
    for _ in range(2):
        for _ in stream.run(1000):
            pass
        assert stream.counts == [301, 176, 125, 97, 79, 69, 56, 52, 45]


@pytest.mark.parametrize("base", [1, 0, 0.5])
def test_digit_stream_rejects_small_bases(base):
    with pytest.raises(ValueError, match="exceed 1"):
        DigitStream(base)


@pytest.mark.parametrize("base", range(2, 10))
def test_significand_digits_agree_with_exact_integers(base):
    assert list(significand_digits(base, 300)) == [(n, int(str(base**n)[0])) for n in range(1, 301)]


def test_benford_probabilities():
    assert len(BENFORD) == 9
    assert math.isclose(sum(BENFORD), 1, abs_tol=1e-15)


def test_mad_of_one_term():
    # one term with digit 1: (1/9) (1 - p_1 + sum of the other p_d) = 2 (1 - p_1)/9
    assert math.isclose(mad([1] + [0] * 8, 1), 2 * (1 - BENFORD[0]) / 9)


def test_mad_rejects_bad_input():
    with pytest.raises(ValueError, match="nine counts"):
        mad([0] * 9, 0)


def test_q_statistic_by_hand():
    deviations = [1.0, -1.0] + [0.0] * 7
    assert math.isclose(q_statistic(deviations, 10), (1 / BENFORD[0] + 1 / BENFORD[1]) / 10)
    with pytest.raises(ValueError, match="nine deviations"):
        q_statistic([1.0], 10)
