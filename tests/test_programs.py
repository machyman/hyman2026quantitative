"""Tests of the programs: agreement between independent routes, planted faults, exit status."""

import math
import os
import random
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from mpmath import binomial, mp, mpf, sqrt, zeta

import c56_rho4_exact
import fig3_phase_diagram
import fig4_spectral_sum
import first_moment
import lemmaA_exact
import lemmaA_refined
import mc_marks
import powers7_lattice_q6
import reduction_check
import s4_e1_benford_stable_law
import s5_qn_table
import s6_cluster_lemma_check
import s6_fibonacci_mad
import s8_vee_constants
import s10_second_programs
import s12_spectrum_control
import table1_m100
import twisted_check
import verify_lemma_3_1
from benford_rotations.amplitude import DIGIT_SCALES
from benford_rotations.continued import certified_quotients, log10_interval
from benford_rotations.digits import DigitStream
from benford_rotations.floorsum import RotationCounter

CODE = Path(__file__).resolve().parents[1] / "code"
QUICK = [
    "c56_rho4_exact.py", "powers7_lattice_q6.py", "s6_survey_certified_cf.py", "s6_survey_windows.py",
    "s8_vee_constants.py", "s12_spectrum_control.py", "verify_lemma_3_1.py", "s6_cluster_lemma_check.py",
]
PLANTED = ["c56_rho4_exact.py", "s12_spectrum_control.py", "s15_recompute_constants.py"]


def run(name, *args, cwd=None):
    # -I: the isolated mode the README recommends; the program must find its package by itself
    return subprocess.run([sys.executable, "-I", str(CODE / name), *args], cwd=cwd, capture_output=True, text=True,
                          timeout=600, env={**os.environ, "MPLBACKEND": "Agg"}, check=False)


# ── independent routes to one value ─────────────────────────────────────────────────────────────


def test_half_moment_sum_against_the_zeta_series():
    # expand 1/(a sqrt(a+1)) in powers of 1/a for a >= 2 and sum each power by the zeta function
    mp.dps = 30
    series = sqrt(mpf(2)) + 2 * sum(binomial(mpf(-1) / 2, j) * (zeta(mpf(3) / 2 + j) - 1) for j in range(80))
    assert abs(s8_vee_constants.half_moment_sum() - series) < mpf(10) ** -12


def test_first_and_second_programs_give_the_same_quotients():
    for n in (2, 7, 89):  # the second program reduces log10 n modulo 1, so a_0 is left out
        assert s10_second_programs._log10_quotients(n)[1:101] == certified_quotients(log10_interval(n), 101)[1:]


def test_first_and_second_programs_give_the_same_digits():
    stream = DigitStream(7)
    second = s10_second_programs.power_digits(7, 7, 1, 3000)
    assert list(stream.run(3000)) == list(second)


def test_fibonacci_digits_by_two_methods():
    first = [(n, d) for n, d, _ in s6_fibonacci_mad.fibonacci_digits(3000)]
    assert first == list(s10_second_programs.fibonacci_digits(3000))


def test_uncertified_digit_is_refused():
    with pytest.raises(ArithmeticError, match="not certified"):
        list(s10_second_programs.power_digits(19, 21, 10, 50))


def test_quadrature_and_computer_algebra_give_the_same_scale():
    quadrature = s4_e1_benford_stable_law.mean_abs_amplitude(4, 1000)
    assert float(c56_rho4_exact.E4_VALUE) == pytest.approx(quadrature, abs=1e-6)
    assert 6 / math.pi * float(c56_rho4_exact.E4_VALUE) == pytest.approx(DIGIT_SCALES[3], abs=1e-15)


def test_base_seven_deviations_by_lemma_and_by_stream():
    stream = DigitStream(7)
    for _ in stream.run(510):
        pass
    cumulative = [sum(stream.counts[:d]) for d in range(1, 9)]
    for d, (_, _, deviation) in enumerate(powers7_lattice_q6.lattice_deviations(), start=1):
        assert cumulative[d - 1] - 510 * math.log10(d + 1) == pytest.approx(float(deviation), abs=1e-6)


def test_qn_table_routes_agree():
    deviations = s5_qn_table.power_deviations(RotationCounter(), 7, 1000)
    counts = [round(x + 1000 * p) for x, p in zip(deviations, s5_qn_table.BENFORD, strict=True)]
    first = s5_qn_table.q_statistic(deviations, 1000)
    assert first == pytest.approx(s10_second_programs.q_statistic(counts, 1000), rel=1e-9)


def test_averaged_sum_follows_the_cotangent_sum():
    # the reduction in the proof of Theorem 5.12 [thm:twisted-cot], on one alpha:
    # exact floor sums against float64 summation
    alpha, n = 0.7182818284590453, 20_000
    counter = RotationCounter(bits=200)
    p = int(Fraction(alpha) * counter.Q)
    assert counter.mean_sawtooth(p, 0, n) == pytest.approx(reduction_check.mean_birkhoff_sum(alpha, n), abs=1e-6)


# ── limits and laws ─────────────────────────────────────────────────────────────────────────────


def test_medians_at_a_huge_range_match_the_scales():
    samples = 1500
    columns = table1_m100.annealed_sample(60, samples, random.Random(4))
    for column, scale in zip(columns, DIGIT_SCALES, strict=False):
        error = math.pi / (2 * math.sqrt(samples))  # relative standard error of a Cauchy median
        assert abs(np.median(column) / scale - 1) < 5 * error


def test_twisted_scale_at_a_huge_range():
    values = twisted_check.averaged_sample(2, 150, 1500, random.Random(4))
    scale = twisted_check.IRRATIONAL_SCALE
    assert abs(np.median(values) - scale) < 5 * math.pi * scale / (2 * math.sqrt(1500))


def test_resonance_marks_are_bounded_and_primitive():
    rng = random.Random(9)
    found = [r for _ in range(200) for r in mc_marks.resonances(rng)]
    assert found
    assert all(2 <= q <= mc_marks.N and abs(xi) <= 1 / mc_marks.DELTA for q, xi in found)


def test_grid_mean_matches_the_exact_first_moment():
    phi = first_moment.totients(20)
    exact = float(first_moment.window_mean(20, Fraction(1, 5), phi))
    assert first_moment.grid_mean(20, 60_000, 5) == pytest.approx(exact, abs=2e-3)


def test_one_step_sum_is_close_to_the_refined_main_term():
    for case in lemmaA_exact.CASES[:3]:
        total, _, _ = lemmaA_exact.one_step_sum(case, 8, 2980)
        assert total == pytest.approx(float(lemmaA_refined.refined_main_term(case, 8, 2980)), rel=0.05)


def test_moebius_sums_over_divisors_vanish():
    mu = lemmaA_refined.moebius(300)
    assert all(sum(mu[d] for d in range(1, n + 1) if n % d == 0) == (n == 1) for n in range(1, 301))


def test_bounds_hold():
    mp.dps = 50
    golden = (1 + sqrt(mpf(5))) / 2
    assert verify_lemma_3_1.diophantine_sum(golden, 500) < verify_lemma_3_1.sum_bound(1, 500)
    assert np.all(fig4_spectral_sum.spectral_sums(golden, 5000) <= fig4_spectral_sum.majorant(1, 5000))


def test_the_plotted_bound_is_the_sharper_one():
    m, n = np.meshgrid([1, 3, 42, 1000], [10**2, 10**6, 10**8])
    k = 1 + np.floor(np.log(n) / np.log(fig3_phase_diagram.GOLDEN))
    assert np.all(fig3_phase_diagram.ostrowski_bound(m, n) <= 3 * (m + 1) * (k + 1) / n)


# ── planted faults and exit status ──────────────────────────────────────────────────────────────


def test_identity_catches_a_wrong_sign():
    alpha = Fraction(30, 107)
    left, right = s6_cluster_lemma_check.cluster_identity(alpha, 2, 7, Fraction(3, 10), 1)
    wrong, _ = s6_cluster_lemma_check.cluster_identity(alpha, 2, 7, Fraction(3, 10), 60)  # beyond the lemma's range
    assert left == right
    assert wrong != 60 * right


def test_spectrum_control_catches_its_planted_fault():
    assert s12_spectrum_control.exact_case([2, 2, 1, 5, 1, 1], 3.0).holds
    assert not s12_spectrum_control.exact_case([2, 2, 1, 5, 1, 1], 3.0, plant=True).holds


@pytest.mark.parametrize("name", QUICK)
def test_program_succeeds_from_any_folder(name, tmp_path):
    done = run(name, cwd=tmp_path)
    assert (done.returncode, done.stderr) == (0, "")


@pytest.mark.parametrize("name", PLANTED)
def test_planted_fault_is_caught(name, tmp_path):
    done = run(name, "--plant", cwd=tmp_path)
    assert done.returncode == 0
    assert "FAIL" in done.stdout or "VIOLATION" in done.stdout


@pytest.mark.parametrize(("name", "argument"), [("powers2_certified_mad.py", "1"), ("table1_m100.py", "0"),
                                                ("s13/lemmaA_exact.py", "7"), ("s3_temporal_laws.py", "many")])
def test_bad_argument_is_refused_with_a_message(name, argument, tmp_path):
    done = run(name, argument, cwd=tmp_path)
    assert done.returncode == 2
    assert "must be an integer >=" in done.stderr


def test_help_is_the_header():
    done = run("table1_m100.py", "--help")
    assert done.returncode == 0
    assert "Paper anchor" in done.stdout


@pytest.mark.parametrize("path", sorted(CODE.rglob("*.py")), ids=lambda p: p.name)
def test_every_file_states_its_source(path):
    text = path.read_text(encoding="utf-8")
    for line in ("Author:", "Version:", "BibTeX key:"):
        assert line in text
