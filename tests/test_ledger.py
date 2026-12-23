"""Every computed number the manuscript prints, against the saved logs.

NUMBER_LEDGER.csv ties each printed value to a program.  A row with a ``pattern`` is checked by
extracting the value from the log and applying the rounding rule of the row.  A row whose tolerance
is 'derived' has a function below.  That the logs are what the programs print is checked by
code/check.sh.
"""

import csv
import math
import re
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal
from functools import partial
from pathlib import Path

import pytest

import s15_recompute_constants
from benford_rotations.amplitude import DIGIT_SCALES

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
with (ROOT / "NUMBER_LEDGER.csv").open(newline="", encoding="utf-8") as handle:
    ROWS = list(csv.DictReader(handle))
DIRECT = [row for row in ROWS if row["pattern"]]
ROUNDING = {"round": ROUND_HALF_UP, "dp": ROUND_HALF_UP, "ceil": ROUND_CEILING, "floor": ROUND_FLOOR}
DERIVED = {}


def log(name: str) -> str:
    return (CODE / name).read_text(encoding="utf-8")


def numbers(pattern: str, name: str) -> list[float]:
    return [float(x) for x in re.findall(pattern, log(name))]


def agrees(rule: str, computed: str, printed: str) -> bool:
    """Apply a rounding rule: exact; dp and ceil to n decimals; round and floor to n digits."""
    if rule == "exact":
        return computed == printed
    kind, places = rule.split(":")
    value, n = Decimal(computed), int(places)
    unit = Decimal(1).scaleb(-n if kind in ("dp", "ceil") else value.adjusted() - n + 1)
    return value.quantize(unit, rounding=ROUNDING[kind]) == Decimal(printed)


def derived(printed: str):
    """Register the check of a derived row under its printed value."""

    def register(function):
        DERIVED[printed] = function
        return function

    return register


@pytest.mark.parametrize("row", DIRECT, ids=lambda row: f"{row['id']} {row['printed_value']}")
def test_printed_value(row):
    found = re.search(row["pattern"], log(row["log"].removeprefix("code/")))
    assert found, f"pattern not found in {row['log']}"
    assert agrees(row["tolerance"], found.group(1), row["plain_value"]), (
        f"{row['where_printed']}: the log gives {found.group(1)}, the manuscript prints {row['printed_value']}")


@pytest.mark.parametrize(("rule", "computed", "printed", "expected"), [
    ("dp:2", "2.4142", "2.41", True), ("ceil:2", "13.244736", "13.25", True), ("exact", "146", "147", False),
    ("floor:2", "2.918e-04", "0.00029", True), ("round:2", "1.149e-06", "0.0000012", False),
    ("ceil:2", "13.244736", "13.24", False),
])
def test_the_rounding_rules(rule, computed, printed, expected):
    assert agrees(rule, computed, printed) is expected


def test_every_row_is_checked_and_complete():
    assert {row["printed_value"] for row in ROWS if not row["pattern"]} == set(DERIVED)
    for row in ROWS:
        assert (row["asserted"], row["status"]) == ("yes", "match")
        assert (ROOT / row["producer"]).is_file()


@pytest.mark.parametrize("printed", [row["printed_value"] for row in ROWS if not row["pattern"]])
def test_derived_value(printed):
    DERIVED[printed]()


# ── main text ───────────────────────────────────────────────────────────────────────────────────


@derived("4.42")
def _():
    assert numbers(r"sum_a 2/\(a sqrt\(a\+1\)\) = ([\d.]+)", "s8_vee_constants_output.txt")[0] < 4.42
    assert 2 * (Decimal("1.577") + Decimal("0.633")) == Decimal("4.42")


@derived("1,949,796")
def _():
    assert sum(numbers(r"N checked: (\d+) x", "s21/check_windows_output.txt")) == 1_949_796
    assert "TOTAL failures: 0" in log("s21/check_windows_output.txt")


@derived("row rho_d (9 values)")
def _():
    assert [f"{r:.4f}" for r in DIGIT_SCALES] == ["0.1592", "0.1061", "0.1061", "0.0981"] + ["0.1061"] * 4 + ["0.1592"]


def test_rows_copied_into_the_constants_program():
    medians = {
        "10^18": numbers(r"1e18\s+digit \d\s+([\d.]+)", "s3_temporal_laws_output.txt"),
        "10^100": numbers(r"(?m)^  \d\s+([\d.]+)", "table1_m100_output.txt"),
    }
    assert {name: list(row) for name, row in s15_recompute_constants.OBSERVED.items()} == medians


def _range_of_ratios(ratios, low, high):
    assert len(ratios) == 9
    assert (f"{min(ratios):.2f}", f"{max(ratios):.2f}") == (low, high)


@derived("2.24 to 2.37")
def _():
    _range_of_ratios(numbers(r"1e18\s+digit \d\s+[\d.]+\s+([\d.]+)", "s3_temporal_laws_output.txt"), "2.24", "2.37")


@derived("2.38 to 2.43")
def _():
    _range_of_ratios(numbers(r"(?m)^  \d .*%\s+([\d.]+)$", "table1_m100_output.txt"), "2.38", "2.43")


@derived("less than 1 percent for 2 <= d <= 8")
def _():
    assert max(abs(s15_recompute_constants.relative_deviations("10^100"))[1:8]) < 0.01


@derived("8 percent; 2.5 percent")
def _():
    assert max(abs(s15_recompute_constants.relative_deviations("10^18"))) < 0.08
    assert max(abs(s15_recompute_constants.relative_deviations("10^100"))) < 0.025


@derived("0.0008 to 0.0013")
def _():
    errors = [math.pi * rho / (2 * math.sqrt(40_000)) for rho in DIGIT_SCALES]
    assert (f"{min(errors):.4f}", f"{max(errors):.4f}") == ("0.0008", "0.0013")


# ── Supplement ──────────────────────────────────────────────────────────────────────────────────


@derived("117 checks")
def _():
    text = log("s13/lemmaA_exact.log") + log("s13/lemmaA_refined.log")
    assert (text.count("ok=True"), text.count("ok=False")) == (117, 0)


@derived("8.0e-10")
def _():
    delta = numbers(r"delta_6 = ([\d.e-]+)", "powers7_lattice_q6_output.txt")[0]
    assert 7.9e-10 < delta / 510 < 8.0e-10


@derived("MAD(0.9 q_7) < 1e-4")
def _():
    assert numbers(r"= ([\d.e-]+)   \(N/q7 = 0\.9000\)", "powers7_mad_profile_output.txt")[0] < 1e-4


@derived("pi windows: N <= 87; 1.1e4 to 3.0e5; q_7 = 11,403")
def _():
    line = re.search(r"log10 pi: .*?q_1\.\.q_8 = \[([\d, ]+)\]", log("s4_e4_certified_cf_output.txt"), re.S).group(1)
    q = [int(x) for x in line.split(",")]
    assert (q[1] // 2, q[6], round(q[7] / 2, -4)) == (87, 11_403, 300_000)


def _windows():
    return log("s6_survey_windows_output.txt")


@derived("only 7 and 49 (and 70)")
def _():
    assert re.findall(r"(?m)^   (\d+) \[\(\d+, \d+, \d+\)\]$", _windows().split("(B)")[0]) == ["7", "49", "70"]


@derived("37, 47, 48, 91, 97 at q_k > 1e11")
def _():
    late = [(int(n), float(q)) for n, q in re.findall(r"n = (\d+), .*log10 q_k = ([\d.]+)", _windows())]
    late = [(n, q) for n, q in late if n not in (7, 49, 70)]
    assert {n for n, _ in late} == {37, 47, 48, 91, 97}
    assert min(q for _, q in late) > 11


@derived("3.9x; 43x")
def _():
    c = {int(m): float(x) for m, x in re.findall(r"(?m)^(\d+) ([\d.]+)$", log("powers7_lattice_q6_output.txt"))}
    assert (f"{c[278] / c[42]:.1f}", f"{c[4813] / c[42]:.0f}") == ("3.9", "43")


@derived("377; 114; factor 3.3")
def _():
    text = log("verify_lemma_3_1_output.txt")
    total, bound, ratio = re.search(r"N =  10000: S_N = +([\d.]+), .*= +([\d.]+), ratio = ([\d.]+)", text).groups()
    assert (round(float(bound)), round(float(total)), f"{float(ratio):.1f}") == (377, 114, "3.3")


@derived("MAD(N) < 0.01 for every N >= 83")
def _():
    assert numbers(r"MAD\(N\) >= 0\.01: (\d+)", "powers2_certified_mad_output.txt") == [82]
    # beyond the computed range the bound (3 + 13.25 log N)/N takes over
    assert (3 + 13.25 * math.log(10**6)) / 10**6 < 0.01


def _table_s4(base, printed):
    line = re.search(rf"(?m)^{base} .*$", log("s5_qn_table_output.txt")).group(0)
    for found, value in zip(re.findall(r"Q=([\d.]+)", line), printed, strict=True):
        assert f"{float(found):.{len(value.split('.')[1])}f}" == value


for _printed in (row["printed_value"] for row in ROWS if row["tex_label"] == "SI:tab:chi-sq-evidence"):
    if _match := re.fullmatch(r"base (\w+): ([\d., ]+)", _printed):
        DERIVED[_printed] = partial(_table_s4, _match[1], _match[2].split(", "))


@derived("base 7 MAD near 5.9e-4 at N = 1e4 to 1e6")
def _():
    line = re.search(r"(?m)^7 .*$", log("s5_qn_table_output.txt")).group(0)
    assert all(abs(float(x) - 5.9e-4) < 0.1e-4 for x in re.findall(r"MAD=([\d.e-]+)", line)[1:])


def _printed_coordinates():
    return (ROOT / "tests" / "printed_coordinates.txt").read_text(encoding="utf-8").splitlines()[1:]


def _logged_coordinates(name):
    return [line[line.index("(") :].strip() for line in log(name).splitlines() if "(" in line]


@derived("21 plotted points")
def _():
    assert _logged_coordinates("s18/fig_s1_discrepancy_output.txt")[:3] == _printed_coordinates()[:3]


@derived("14 points of the dashed bounds")
def _():
    assert _logged_coordinates("s18/fig_s1_discrepancy_output.txt")[3:] == _printed_coordinates()[3:5]


@derived("39 plotted points; slopes -0.90, -0.92")
def _():
    text = log("s18/fig_s4_mad_decay_output.txt")
    assert _logged_coordinates("s18/fig_s4_mad_decay_output.txt") == _printed_coordinates()[5:]
    assert re.findall(r"slope=(-[\d.]+)", text)[:2] == ["-0.90", "-0.92"]
