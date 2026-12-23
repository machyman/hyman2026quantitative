# hyman2026quantitative: code, logs and figures

Code, logs and figure files for

> J. M. Hyman, *A Zero–One Law for Fixed Intervals under Irrational Rotations, with Applications to Benford's Law*.
> Manuscript version 2.5.7 (2026-12-22). Not yet posted or published; this line will carry the arXiv identifier.

Every program named in the article and its Supplement is here. Each program prints its results, and the log
of its recorded run sits beside it (`*_output.txt`, `*_out.txt` or `*.log`). Runs marked "planted"
deliberately insert a false constant or a fault, and the program must reject it.
[`NUMBER_LEDGER.csv`](NUMBER_LEDGER.csv) lists every computed number the article prints, with the program
that produces it, and the test suite checks each one.

## Quick start

```bash
pip install -r requirements.txt
cd code
python3 -I powers7_lattice_q6.py      # exact MAD(510) for 7^n; seconds
python3 -I s6_fibonacci_mad.py        # certified MAD profile of the Fibonacci numbers; seconds
cd ..
bash code/check.sh                    # rerun the programs (30 runs) and compare with their logs; about a minute
pip install pytest && pytest          # the test suite, 397 tests; about half a minute
```

Most programs finish in under a minute. Four take longer: [`code/s13/twisted_check.py`](code/s13/twisted_check.py),
[`code/table1_m100.py`](code/table1_m100.py), [`code/s21/check_windows.py`](code/s21/check_windows.py)
and [`code/s11_window_control.py`](code/s11_window_control.py), which needs about six minutes.
[`code/check.sh`](code/check.sh) reruns the programs in a temporary copy of `code/` and compares each output with its saved log; `bash code/check.sh --all`
adds the slow programs and the figure generators.

Every program opens with a header that names the statement it supports, with the statement numbers of
manuscript version 2.5.7, and says how to run it, what it prints, how long it takes, which log holds its
output, and how it is seeded; `--help` prints it. A number such as `Theorem 3.1 [thm:zero-one]` carries the
LaTeX label of the statement (`SI:` marks the Supplement). A program exits with status 1 when one of its checks
fails, or when a planted fault is not caught.

## How the code is organized

| Part | What it holds |
|---|---|
| [`code/benford_rotations/`](code/benford_rotations/README.md) | the shared package: certified continued fractions, certified leading digits, exact counts by floor sums, the amplitudes of the annealed law, star discrepancy |
| Programs in `code/` | one short program per claim, each with its log; listed below |
| [`tests/`](tests/README.md) | the test suite: each routine against direct counting, independent programs against each other, and every printed number |
| [`NUMBER_LEDGER.csv`](NUMBER_LEDGER.csv) | printed value, place, program, rounding rule and status for the 126 computed entries of the article |

The programs run from a plain download; nothing needs to be installed except the libraries in
[`requirements.txt`](requirements.txt). [`code/s10_second_programs.py`](code/s10_second_programs.py) and
[`code/c56_rho4_exact.py`](code/c56_rho4_exact.py) do not use the package: they repeat the central
computations by other methods.

## Environment used for the logged runs

Python 3.10 or later is needed. The logs were made with Python 3.13, mpmath 1.3, NumPy 2.5, Matplotlib 3.11,
SciPy 1.18 (only `s15_recompute_constants.py`), SymPy 1.14 (only `c56_rho4_exact.py`). Linux x86-64. Certified computations use `mpmath.iv` (outward
rounding) or exact rational arithmetic, as each script's header states. All programs and tests also pass with
Python 3.11, NumPy 1.24, Matplotlib 3.7, SciPy 1.10 and SymPy 1.12.

## Programs named in the article

| File | What it does |
|---|---|
| [`code/s21/fig_trapping.py`](code/s21/fig_trapping.py) | Figure 1: the trapping mechanism behind Theorem I |
| [`code/s21/check_windows.py`](code/s21/check_windows.py) | simultaneous whole windows for the nine digit intervals |
| [`code/s13/`](code/s13/) | controls cited in Supplement Section S1 (first moment, Lemma A exact and refined, the marked resonance process, the reduction, the twisted sums); see [`code/s13/README.md`](code/s13/README.md) |
| [`code/s18/fig_s1_discrepancy.py`](code/s18/fig_s1_discrepancy.py) | the computed curves of Supplement Figure S1 |
| [`code/s18/fig_s4_mad_decay.py`](code/s18/fig_s4_mad_decay.py) | the curves of Supplement Figure S4 (MAD for 2^n, 3^n, 7^n) |
| [`code/s18/check_cg.py`](code/s18/check_cg.py) | exact check of the block identity for Δ_{mq_k+r} (Section 3) |
| [`code/fig4_spectral_sum.py`](code/fig4_spectral_sum.py) | Supplement Figure S2 (spectral sum) |
| [`code/c56_rho4_exact.py`](code/c56_rho4_exact.py) | exact evaluation of E\|A_4\| = 2 ln 2 / 27 (Supplement Section S3) |
| [`code/optimality_nstar_check.py`](code/optimality_nstar_check.py) | numerical evidence for the MAD lower bound along N* |
| [`code/powers2_certified_mad.py`](code/powers2_certified_mad.py) | certified MAD(N) for 2^n |
| [`code/powers7_lattice_q6.py`](code/powers7_lattice_q6.py) | exact MAD(510) for 7^n from the lattice lemma |
| [`code/powers7_mad_profile.py`](code/powers7_mad_profile.py) | MAD(N) for 7^n across the trapping window |
| [`code/s11_window_control.py`](code/s11_window_control.py) | exact control for the window argument |
| [`code/s6_cluster_lemma_check.py`](code/s6_cluster_lemma_check.py) | exact check of the cluster lemma |
| [`code/s6_fibonacci_mad.py`](code/s6_fibonacci_mad.py) | certified MAD profile of the Fibonacci numbers |
| [`code/s6_mismatch_frequency.py`](code/s6_mismatch_frequency.py) | numerical controls for the mismatch lemma |
| [`code/s6_survey_windows.py`](code/s6_survey_windows.py) | trapping windows of the integer bases 2 to 100 |
| [`code/s7_lemma58_controls.py`](code/s7_lemma58_controls.py) | step-by-step controls for the density proof |

## Figures

| Figure | File | Generator |
|---|---|---|
| Figure 1 | [`figures/fig_trapping.pdf`](figures/fig_trapping.pdf) | [`code/s21/fig_trapping.py`](code/s21/fig_trapping.py) |
| Supplement Figure S2 | [`figures/fig_spectral_sum.pdf`](figures/fig_spectral_sum.pdf) | [`code/fig4_spectral_sum.py`](code/fig4_spectral_sum.py) |
| Supplement Figure S3 | [`figures/fig_classification.pdf`](figures/fig_classification.pdf) | [`code/fig1_classification.py`](code/fig1_classification.py) |
| Supplement Figure S5 | [`figures/fig_phase_diagram.pdf`](figures/fig_phase_diagram.pdf) | [`code/fig3_phase_diagram.py`](code/fig3_phase_diagram.py) |

Supplement Figures S1 and S4 are drawn in the Supplement's LaTeX from coordinates that
[`code/s18/fig_s1_discrepancy.py`](code/s18/fig_s1_discrepancy.py) and
[`code/s18/fig_s4_mad_decay.py`](code/s18/fig_s4_mad_decay.py) print.

## Tables and other programs

| File | What it does |
|---|---|
| [`code/s4_e4_certified_cf.py`](code/s4_e4_certified_cf.py), [`code/s6_survey_certified_cf.py`](code/s6_survey_certified_cf.py) | certified continued fractions of log10 r (Supplement Table S2), interval arithmetic at 400 digits |
| [`code/s5_qn_table.py`](code/s5_qn_table.py) | the normalized squared deviation Q_N (Supplement Table S4) |
| [`code/s15_recompute_constants.py`](code/s15_recompute_constants.py), [`code/s8_vee_constants.py`](code/s8_vee_constants.py) | recompute the numerical constants the paper states, from their definitions |
| [`code/table1_m100.py`](code/table1_m100.py) | the row M = 10^100 of Table 1, by exact counts |
| [`code/s3_temporal_laws.py`](code/s3_temporal_laws.py), [`code/s3_quenched_logsampling.py`](code/s3_quenched_logsampling.py), [`code/s3_cauchy_scale_prediction.py`](code/s3_cauchy_scale_prediction.py), [`code/s4_e1_benford_stable_law.py`](code/s4_e1_benford_stable_law.py) | experiments on the temporal and annealed laws (Section 5, the Table of annealed scales) |
| [`code/s10_second_programs.py`](code/s10_second_programs.py), [`code/s12_spectrum_control.py`](code/s12_spectrum_control.py), [`code/verify_lemma_3_1.py`](code/verify_lemma_3_1.py) | independent second programs and controls for central computations |
| [`code/check.sh`](code/check.sh) | reruns the programs and compares their output with the saved logs |
| [`pyproject.toml`](pyproject.toml) | settings of the tests and the linter |

Two programs are kept as the record of checks on statements that earlier drafts made and the current
manuscript does not: [`code/hypA_scale_check.py`](code/hypA_scale_check.py) (a Brownian coupling,
Hypothesis (A), withdrawn) and [`code/s8_prime_digits_check.py`](code/s8_prime_digits_check.py) (leading
digits of the primes, removed). Their headers say so.

## Development Tools

This research used AI-assisted workflows. AI systems checked the literature, ran the exact and certified
computations, drafted text and code, proposed and drafted proofs, and reviewed the proofs in independent rounds.
The article's Methodology section (Section 1.6) gives the full disclosure. The author verified every statement, proof and
computation, and takes full responsibility for the content.

## License and citation

MIT License ([`LICENSE`](LICENSE)). To cite, see [`CITATION.cff`](CITATION.cff). Changes: [`CHANGELOG.md`](CHANGELOG.md).
File checksums: [`SHA256SUMS.txt`](SHA256SUMS.txt).
