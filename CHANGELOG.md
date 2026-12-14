# Changelog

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
