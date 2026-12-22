"""Runner for the Oliveira benchmarks."""

from __future__ import annotations

import argparse
import csv
import logging
import multiprocessing
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Connection
from pathlib import Path
from typing import TypeVar

from lsharp_square.learner import LearningResult, learn
from lsharp_square.sample import Sample

BENCHMARKS_DIRECTORY = Path("benchmarking/benchmarks")
RESULTS_DIRECTORY = Path("benchmarking/results")

EXAMPLES = range(4, 24)

# The column names are those of earlier versions, so that their results files stay comparable.
COLUMNS = ["file name", "succeeded", "learning_rounds", "automaton_size", "learning_time", "smt_time",
           "eq_oracle_time", "total_time", "queries_learning", "validity_query", "nodes", "informative_nodes",
           "sul_steps", "queries_eq_oracle", "steps_eq_oracle"]

Result = TypeVar("Result")

logger = logging.getLogger(__name__)

# Forking the multi-threaded runner is unsafe; a fork server is not, and it only imports modules once.
if "forkserver" in multiprocessing.get_all_start_methods():
    _processes = multiprocessing.get_context("forkserver")
    _processes.set_forkserver_preload([__name__])
else:
    _processes = multiprocessing.get_context("spawn")


def learn_sample(sample: Sample) -> LearningResult:
    """Learn a smallest DFA that agrees with a sample."""
    return learn(sample.alphabet, sample.membership, sample.find_counterexample)


def run_test_case(path: Path) -> dict[str, object]:
    """Run the learner on a sample file and return a row of the results file."""
    sample = Sample.from_file(path)
    result = learn_sample(sample)
    stats = result.stats
    tested_symbols = sample.tested_symbols
    return {
        "file name": _test_case_name(path),
        "succeeded": sample.find_counterexample(result.dfa) is None,
        "learning_rounds": stats.rounds,
        "automaton_size": result.dfa.size,
        "learning_time": stats.learning_time,
        "smt_time": stats.solver_time,
        "eq_oracle_time": stats.equivalence_time,
        "total_time": stats.total_time,
        "queries_learning": stats.membership_queries,
        "validity_query": stats.equivalence_queries,
        "nodes": stats.nodes,
        "informative_nodes": stats.informative_nodes,
        "sul_steps": stats.membership_symbols,
        "queries_eq_oracle": stats.equivalence_queries,
        "steps_eq_oracle": tested_symbols,
    }


def run_with_timeout(path: Path, timeout: float) -> dict[str, object]:
    """Run a test case, but for at most ``timeout`` seconds."""
    logger.info("Testing %s", path.name)
    try:
        return call_with_timeout(run_test_case, path, timeout=timeout)
    except TimeoutError:
        logger.info("Timeout on %s after %g seconds", path.name, timeout)
        return {"file name": _test_case_name(path), "succeeded": False, "automaton_size": 0, "total_time": timeout}


def call_with_timeout(function: Callable[..., Result], *arguments: object, timeout: float) -> Result:
    """Call a function in its own process, which is killed after ``timeout`` seconds.

    Raises:
        TimeoutError: If the function did not return in time.
        RuntimeError: If the function failed; its traceback is printed by the process.
    """
    receiver, sender = _processes.Pipe(duplex=False)
    process = _processes.Process(target=_send_result, args=(sender, function, arguments))
    process.start()
    sender.close()
    try:
        if receiver.poll(timeout):
            return receiver.recv()
        raise TimeoutError(f"{function.__name__} took more than {timeout:g} seconds")
    except EOFError:
        raise RuntimeError(f"{function.__name__} failed for {', '.join(map(str, arguments))}") from None
    finally:
        process.kill()
        process.join()
        receiver.close()


def _send_result(connection: Connection, function: Callable[..., object], arguments: tuple[object, ...]) -> None:
    connection.send(function(*arguments))
    connection.close()


def _test_case_name(path: Path) -> str:
    return f"{path.parent.name}/{path.name}"


def run_benchmarks(folder: str = "all", timeout: float = 200, jobs: int = 1) -> Path:
    """Run all test cases in a benchmark folder and return the path of the results file."""
    paths = sorted((BENCHMARKS_DIRECTORY / folder).iterdir())
    RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    results_path = RESULTS_DIRECTORY / f"benchmark_t{timeout:g}_{folder}.csv"
    logger.info("Running %d test cases with a timeout of %g seconds and %d jobs", len(paths), timeout, jobs)
    start = time.perf_counter()
    solved = 0
    with open(results_path, "w", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS, lineterminator="\n")
        writer.writeheader()
        # Every test case runs in its own process; the threads only wait for those processes.
        with ThreadPoolExecutor(jobs) as executor:
            try:
                for row in executor.map(run_with_timeout, paths, [timeout] * len(paths)):
                    writer.writerow(row)
                    file.flush()
                    solved += bool(row["succeeded"])
            except BaseException:
                executor.shutdown(cancel_futures=True)
                raise
    logger.info("Solved %d of %d test cases in %.1f seconds; results are in %s", solved, len(paths),
                time.perf_counter() - start, results_path)
    return results_path


def run_example(states: int) -> None:
    """Learn and print the example test case whose target DFA has the given number of states."""
    path = BENCHMARKS_DIRECTORY / "all" / f"randm{states:02}.02.02.18.020_0030.04.aba.beta"
    print(f"Running example test case {path.name}\n")
    result = learn_sample(Sample.from_file(path))
    print("Learned DFA:")
    print(result.dfa)
    print(f"States: {result.dfa.size}")
    print(f"Total time: {result.stats.total_time:.3f} s")
    print(f"Membership queries: {result.stats.membership_queries}")
    print(f"Validity queries: {result.stats.equivalence_queries}")
    print(f"Input symbols: {result.stats.membership_symbols}")


def main(arguments: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the Oliveira benchmarks")
    parser.add_argument("-t", "--timeout", type=int, default=200,
                        help="timeout per test case in seconds (default: %(default)s)")
    parser.add_argument("-j", "--jobs", type=int, default=1,
                        help="number of test cases to run in parallel (default: %(default)s)")
    parser.add_argument("-e", "--example", type=int, choices=EXAMPLES, metavar="STATES",
                        help=f"run one example test case instead, with {EXAMPLES[0]} to {EXAMPLES[-1]} states")
    options = parser.parse_args(arguments)
    if options.timeout < 1 or options.jobs < 1:
        parser.error("the timeout and the number of jobs must be positive")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
    if options.example is not None:
        run_example(options.example)
    else:
        run_benchmarks(timeout=options.timeout, jobs=options.jobs)
