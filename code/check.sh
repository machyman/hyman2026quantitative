#!/usr/bin/env bash
# check.sh -- rerun the scripts and compare their output with the saved logs.
#
# Usage (from the repository root or from code/):
#   bash code/check.sh          quick set: 30 runs, about one minute in total
#   bash code/check.sh --all    every script with a saved log, including the slow ones
#                               (about 15 minutes; s11_window_control.py alone takes six)
#
# Each script runs in a temporary copy of code/, so figures and other files it writes never
# touch the repository.  Its standard output is compared byte for byte with the saved log, or
# with the first lines of the log when the log holds several runs, and its exit status must be 0:
# a program exits with 1 when one of its checks fails, or when a planted fault is not caught.
# A line per run reports MATCH or DIFF; the last line is 'check.sh: PASS' or 'check.sh: FAIL'.
#
# The logs were made with Python 3.13, NumPy 2.5 and mpmath 1.3 on Linux x86-64.  The exact and
# certified computations print the same digits on any platform.  A Monte Carlo script whose
# output differs only in the last digit on another platform or library version is a rounding
# difference, not a fault; the diff is printed so that it can be judged.
#
# Set PYTHON to choose the interpreter (default: python3).
set -u
PY="${PYTHON:-python3}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ALL=0
[ "${1:-}" = "--all" ] && ALL=1
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
cp -r "$HERE"/. "$WORK"/
n=0; bad=0

# run DIR SCRIPT LOG LINES [ARGS...]   (LINES = 0 compares the whole log)
run() {
  local dir="$1" script="$2" log="$3" lines="$4"; shift 4
  n=$((n + 1))
  local out="$WORK/.out_$n" want="$WORK/.want_$n" status
  ( cd "$WORK/$dir" && "$PY" -I "$script" "$@" > "$out" 2> "$out.err" )
  status=$?
  if [ "$lines" = 0 ]; then cp "$HERE/$dir/$log" "$want"; else head -n "$lines" "$HERE/$dir/$log" > "$want"; fi
  if [ "$status" = 0 ] && cmp -s "$out" "$want"; then
    echo "MATCH  $dir/$script $*"
  else
    bad=$((bad + 1))
    echo "DIFF   $dir/$script $*   (log: $dir/$log; exit status $status)"
    tail -n 3 "$out.err"
    diff "$want" "$out" | head -n 10
  fi
}

# Quick set: exact and certified computations, the constants, and the fast Monte Carlo checks.
run . c56_rho4_exact.py c56_rho4_exact_out.txt 0
run . c56_rho4_exact.py c56_rho4_exact_out_plant.txt 0 --plant
run . powers2_certified_mad.py powers2_certified_mad_output.txt 0
run . powers7_lattice_q6.py powers7_lattice_q6_output.txt 0
run . powers7_mad_profile.py powers7_mad_profile_output.txt 0
run . optimality_nstar_check.py optimality_nstar_check_output.txt 0
run . s4_e4_certified_cf.py s4_e4_certified_cf_output.txt 0
run . s5_qn_table.py s5_qn_table_output.txt 0
run . s6_cluster_lemma_check.py s6_cluster_lemma_check_output.txt 0
run . s6_fibonacci_mad.py s6_fibonacci_mad_output.txt 0
run . s6_mismatch_frequency.py s6_mismatch_frequency_output.txt 0
run . s6_survey_certified_cf.py s6_survey_certified_cf_output.txt 0
run . s6_survey_windows.py s6_survey_windows_output.txt 0
run . s7_lemma58_controls.py s7_lemma58_controls_output.txt 0
run . s8_vee_constants.py s8_vee_constants_output.txt 0
run . s8_prime_digits_check.py s8_prime_digits_check_output.txt 0
run . s12_spectrum_control.py s12_spectrum_control_output.txt 0
run . s12_spectrum_control.py s12_spectrum_control_planted_output.txt 0 --plant
run . s15_recompute_constants.py s15_recompute_constants_output.txt 0
run . s15_recompute_constants.py s15_recompute_constants_planted_output.txt 0 --plant
run . hypA_scale_check.py hypA_scale_check_output.txt 0
run . verify_lemma_3_1.py verify_lemma_3_1_output.txt 0
run s18 fig_s1_discrepancy.py fig_s1_discrepancy_output.txt 0
run s18 fig_s4_mad_decay.py fig_s4_mad_decay_output.txt 0
run s21 fig_trapping.py fig_trapping_output.txt 0
run s13 first_moment.py first_moment.log 0
run s13 mc_marks.py mc_marks.log 0
run s13 mc_marks_exactmean.py mc_marks_exactmean.log 0
run s13 lemmaA_exact.py lemmaA_exact.log 25 9
run s13 lemmaA_refined.py lemmaA_refined.log 10 8 9

if [ "$ALL" = 1 ]; then
  run . s10_second_programs.py s10_second_programs_output.txt 0
  run . s10_second_programs.py s10_second_programs_planted_output.txt 0 --plant
  run . s11_window_control.py s11_window_control_output.txt 0
  run . s11_window_control.py s11_window_control_planted_output.txt 0 --plant
  run . s3_temporal_laws.py s3_temporal_laws_output.txt 0
  run . table1_m100.py table1_m100_output.txt 0
  run . s3_quenched_logsampling.py s3_quenched_logsampling_output.txt 0
  run . s3_cauchy_scale_prediction.py s3_cauchy_scale_prediction_output.txt 0
  run . s4_e1_benford_stable_law.py s4_e1_benford_stable_law_output.txt 0
  run . fig1_classification.py fig1_classification_output.txt 0
  run . fig3_phase_diagram.py fig3_phase_diagram_output.txt 0
  run . fig4_spectral_sum.py fig4_spectral_sum_output.txt 0
  run s13 reduction_check.py reduction_check_output.txt 0
  run s13 twisted_check.py twisted_check_output.txt 0
  run s18 check_cg.py check_cg_output.txt 0
  run s21 check_windows.py check_windows_output.txt 0
fi

if [ "$bad" = 0 ]; then echo "check.sh: PASS ($n runs)"; else echo "check.sh: FAIL ($bad of $n differ)"; exit 1; fi
