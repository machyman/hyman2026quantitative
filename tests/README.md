# Tests

Run `pytest` in the root folder of the repository; it takes about half a minute. It also runs the examples in
the docstrings of `code/`.

| File | What it checks |
|---|---|
| [`test_continued.py`](test_continued.py) | continued fractions, against Euclid's algorithm and a 300-digit computation |
| [`test_digits.py`](test_digits.py) | leading digits, against exact integer powers |
| [`test_floorsum.py`](test_floorsum.py) | floor sums, counts and Birkhoff sums, against direct summation |
| [`test_amplitude_discrepancy_cli.py`](test_amplitude_discrepancy_cli.py) | the amplitude constants, star discrepancy, command-line arguments |
| [`test_programs.py`](test_programs.py) | independent programs against each other, planted faults, exit status |
| [`test_ledger.py`](test_ledger.py) | every row of [`NUMBER_LEDGER.csv`](../NUMBER_LEDGER.csv) against the saved logs |
| [`printed_coordinates.txt`](printed_coordinates.txt) | the plotted coordinates of Supplement Figures S1 and S4 |

[`code/check.sh`](../code/check.sh) is the other half: it reruns the programs and compares their output with the logs.
