"""Learn bug descriptions for the RERS benchmarks.

This script runs in the repository https://github.com/bThink-BGU/Papers-2025-MODELS-Automata-Bug-Description, which
provides the systems and the module ``data``; the Dockerfile sets this up.
"""

import argparse
import math
import random

from data.alphabet import alphabet as alphabets
from data.counter_examples import counter_examples_dict

from lsharp_square import learn
from lsharp_square.benchmarking import call_with_timeout
from oracle import RandomWMethodEqOracle, StateSearchEqOracle
from system import RersSystem

BENCHMARKS = ["m24", "m45", "m54", "m55", "m76", "m95", "m135", "m158", "m159", "m164", "m172", "m181", "m183", "m185",
              "m201", "m22", "m27", "m41", "m106", "m131", "m132", "m167", "m173", "m182", "m189", "m196", "m199"]


def run(benchmark, oracle_name, max_states):
    """Return the learned DFA as text, its size, the time in seconds and the length up to which it was checked."""
    random.seed(0)
    with RersSystem(benchmark, alphabets[benchmark]) as system:
        if oracle_name == "search":
            oracle = StateSearchEqOracle(system, max_states)
        else:
            oracle = RandomWMethodEqOracle(system.alphabet, system, counter_examples_dict[benchmark]["1"],
                                           walks_per_state=900, walk_len=30)
        result = learn(system.alphabet, system.query, oracle.find_cex, single_accepting_sink=True)
    checked_length = ""
    if oracle_name == "search":
        checked_length = "all" if oracle.checked_length == math.inf else oracle.checked_length
    return str(result.dfa), result.dfa.size, result.stats.total_time, checked_length


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-b", "--benchmark", default="m24", choices=[*BENCHMARKS, "all"], metavar="BENCHMARK",
                        help="a benchmark such as m24 (default), or 'all'")
    parser.add_argument("-t", "--timeout", type=int, default=200,
                        help="timeout per benchmark in seconds (default: %(default)s)")
    parser.add_argument("--oracle", choices=["search", "random"], default="search",
                        help="search the states of the system (default), or test random words")
    parser.add_argument("--max-states", type=int, default=100_000,
                        help="number of system states that the search may explore (default: %(default)s)")
    options = parser.parse_args()
    if options.timeout < 1 or options.max_states < 1:
        parser.error("the timeout and the number of states must be positive")

    def run_with_timeout(benchmark):
        return call_with_timeout(run, benchmark, options.oracle, options.max_states, timeout=options.timeout)

    if options.benchmark == "all":
        print("benchmark,automaton_size,total_time,checked_length", flush=True)
        for benchmark in BENCHMARKS:
            try:
                _, size, total_time, checked_length = run_with_timeout(benchmark)
            except TimeoutError:
                size, total_time, checked_length = 0, options.timeout, ""
            print(f"{benchmark},{size},{total_time},{checked_length}", flush=True)
        return

    print(f"Running benchmark {options.benchmark}\n", flush=True)
    try:
        dfa, size, total_time, checked_length = run_with_timeout(options.benchmark)
    except TimeoutError:
        raise SystemExit(f"Timeout after {options.timeout} seconds") from None
    print("Learned DFA:")
    print(dfa)
    print(f"States: {size}")
    print(f"Total time: {total_time}")
    if checked_length == "all":
        print("The DFA is correct for all words")
    elif checked_length != "":
        print(f"The DFA is correct for all words of up to {checked_length} symbols; longer words were tested randomly")


if __name__ == "__main__":
    main()
