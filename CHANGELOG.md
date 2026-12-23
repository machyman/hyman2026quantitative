# Changelog

## 2026-12-22 (manuscript v2_5_7)

- The article's AI Declaration is now its Methodology section (Section 1.6).
- Version strings updated. No program, output or statement number changed.

## 2026-12-22 (manuscript v2_5_6)
- New package `code/benford_rotations/` holds each shared routine once. The programs keep their names, paths
  and arguments; each now has a `main` function, checked arguments, typed functions with runnable examples,
  and an exit status of 1 when a check fails. Before, seven checkers reported a failure only in their output.
- New program `code/table1_m100.py` for the row M = 10^100 of Table 1.
- New test suite `tests/` and `NUMBER_LEDGER.csv`, which ties every computed number the article prints to a
  program; the tests check each entry.
- Every statement number in the code carries its LaTeX label.
- Correction: `code/s8_vee_constants.py` printed 4.3416 for the sum over a of 2/(a sqrt(a+1)); the value is
  4.3680. The default extrapolation of mpmath is inaccurate for terms of this size. The article is not
  affected: its proof bounds the sum by 4.42 by hand, and both terms of that bound are now checked too.
- Figure S5 plots the bound (M+3)(K+1)/N of Proposition S7.11 in place of its looser form 3(M+1)(K+1)/N.
- `code/s13/twisted_check.py` now also reaches N = 10^150, where the limit law of Theorem 5.12 is visible.
- Logs that changed for these reasons: `s8_vee_constants`, `s13/twisted_check`, `fig3_phase_diagram`. Logs with
  added lines or digits: `powers2_certified_mad` (last N with MAD >= 0.01), `s4_e4_certified_cf` (denominators),
  `s5_qn_table` (one more digit), `s6_mismatch_frequency` (number of indices, the bound of the current proof),
  `s15_recompute_constants` (second row of Table 1), `s18/fig_s1_discrepancy` (the dashed curves). Logs
  reworded: `verify_lemma_3_1`, `s3_temporal_laws` (the reference line), `s13/mc_marks_exactmean` and
  `s13/reduction_check` (number format). All other logs are unchanged.

## 2026-12-14 (manuscript v2_5_5)
- First release of the repository: every program the article and its Supplement name, the figure generators
  and figure files, and the logs of the recorded runs. README section on AI-assisted development added.
- Every program carries a standard header (paper anchor with the statement numbers of v2_5_5, method,
  usage, output and log, runtime, dependencies, seeds, references) and NumPy-style docstrings for its
  functions, with comments that tie key lines to the equations and lemmas they implement.
- 38 `assert` statements with messages: argument checks in the programs that read arguments, and one
  invariant check of the result in the others. Apart from these, each program parses to the same
  statements as before, and its output matches its saved log.
- Added `code/check.sh`, which reruns the programs and compares their output with the saved logs.
- Added stdout logs for seven programs that had none: `verify_lemma_3_1.py`, `fig1_classification.py`,
  `fig3_phase_diagram.py`, `fig4_spectral_sum.py`, `s13/reduction_check.py`, `s13/twisted_check.py` and
  `s18/check_cg.py`; regenerated `s21/fig_trapping_output.txt` with the default output path.
- `code/s13/README.md` gives the statement numbers of v2_5_5.
