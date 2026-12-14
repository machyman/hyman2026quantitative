# code/s13: controls cited in Supplement Section S1

Numerical controls, not proofs. Each script prints its results, and a log file holds the logged run.
Statement numbers are those of manuscript version 2.5.5.

| Script | What it checks | Log |
|---|---|---|
| [`first_moment.py`](first_moment.py) | the exact first-moment identity (Supplement Lemma S1.4) | [`first_moment.log`](first_moment.log) |
| [`lemmaA_exact.py`](lemmaA_exact.py) | the one-step sum of Supplement Lemma S1.2 by brute force, in exact integer interval arithmetic | [`lemmaA_exact.log`](lemmaA_exact.log) |
| [`lemmaA_refined.py`](lemmaA_refined.py) | the brute-force sum against the refined main term in the proof of Lemma S1.2 (imports `lemmaA_exact.py`) | [`lemmaA_refined.log`](lemmaA_refined.log) |
| [`mc_marks.py`](mc_marks.py) | Monte Carlo of the marked resonance process for uniform α (Proposition 5.10, Supplement Theorem S1.1) | [`mc_marks.log`](mc_marks.log) |
| [`mc_marks_exactmean.py`](mc_marks_exactmean.py) | the Monte Carlo against the exact finite-N first-moment measure of the marks | [`mc_marks_exactmean.log`](mc_marks_exactmean.log) |
| [`reduction_check.py`](reduction_check.py) | the reduction of the averaged sawtooth sum to a cotangent sum (scratch check) | [`reduction_check_output.txt`](reduction_check_output.txt) |
| [`twisted_check.py`](twisted_check.py) | the median size of the twisted cotangent sums for random α (Theorem 5.12) | [`twisted_check_output.txt`](twisted_check_output.txt) |

`lemmaA_refined.py` imports from `lemmaA_exact.py`, so run it from this folder without `-I`
(`python3 lemmaA_refined.py 8 9`); the `-I` flag removes the script's own folder from the import path.
The saved logs list their arguments in each script's header.
