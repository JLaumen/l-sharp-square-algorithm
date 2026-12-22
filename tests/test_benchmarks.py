import csv
from pathlib import Path

import pytest

from lsharp_square import analysis, benchmarking

ROOT = Path(__file__).parent.parent
TEST_CASES = ROOT / "benchmarking" / "benchmarks" / "all"

# Results of the last pure-Python learner, commit 7334f46; without values if it took over 200 seconds.
with open(ROOT / "tests" / "data" / "baseline.csv", newline="") as file:
    BASELINE = [row for row in csv.DictReader(file) if row["states"] and float(row["total_time"]) < 5]


@pytest.mark.parametrize("expected", BASELINE[::47], ids=lambda row: row["test_case"])
def test_size_matches_baseline(expected):
    """Learned DFAs are minimal, so their size does not depend on the implementation."""
    row = benchmarking.run_test_case(TEST_CASES / expected["test_case"])
    assert row["succeeded"]
    assert row["automaton_size"] == int(expected["states"])


@pytest.fixture
def small_benchmark(tmp_path, monkeypatch):
    folder = tmp_path / "benchmarks" / "all"
    folder.mkdir(parents=True)
    for path in sorted(TEST_CASES.glob("randm0[45].02.02.02.*")):
        (folder / path.name).write_text(path.read_text())
    monkeypatch.setattr(benchmarking, "BENCHMARKS_DIRECTORY", tmp_path / "benchmarks")
    monkeypatch.setattr(benchmarking, "RESULTS_DIRECTORY", tmp_path / "results")
    monkeypatch.setattr(analysis, "PLOTS_DIRECTORY", str(tmp_path / "plots"))
    return tmp_path


def test_run_and_analyse(small_benchmark, capsys):
    path = benchmarking.run_benchmarks(timeout=60, jobs=2)
    results = analysis.load_results(str(path))
    assert len(results) == 10
    assert all(result.solved for result in results)

    pytest.importorskip("matplotlib").use("Agg")
    analysis.main([str(path)])
    assert "Solved: 10/10 test cases" in capsys.readouterr().out
    assert len(list((small_benchmark / "plots" / path.stem).glob("*.png"))) == 4


def test_timeouts_are_reported_as_unsolved(small_benchmark):
    path = benchmarking.run_benchmarks(timeout=0, jobs=2)
    assert not any(result.solved for result in analysis.load_results(str(path)))
