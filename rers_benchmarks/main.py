"""Learn bug descriptions for the RERS benchmarks.

This script runs in the repository https://github.com/bThink-BGU/Papers-2025-MODELS-Automata-Bug-Description, which
provides the systems and the module ``data``; the Dockerfile sets this up.
"""

import argparse
import csv
import math
import sys

from data.alphabet import alphabet as alphabets
from data.counter_examples import counter_examples_dict

from lsharp_square import learn
from lsharp_square.benchmarking import call_with_timeout
from oracle import BlackBoxEqOracle, RandomWMethodEqOracle, StateSearchEqOracle
from system import BlackBoxRersSystem, RersSystem

BENCHMARKS = ["m24", "m45", "m54", "m55", "m76", "m95", "m135", "m158", "m159", "m164", "m172", "m181", "m183", "m185",
              "m201", "m22", "m27", "m41", "m106", "m131", "m132", "m167", "m173", "m182", "m189", "m196", "m199"]


# The options of each oracle with their defaults. Larger numbers find more counterexamples, but take more time.
ORACLE_OPTIONS = {
    "search": {"max_states": 100_000, "walk_length": 1000},
    "blackbox": {"max_words": 60_000, "lookahead": 2, "walk_length": 100},
    "random": {"walks_per_state": 900, "walk_length": 30},
}
OPTION_HELP = {
    "max_states": "maximal number of newly explored system states per equivalence query",
    "max_words": "maximal number of newly explored words per equivalence query",
    "lookahead": "number of inputs after which the outputs of equivalent words are compared",
    "walks_per_state": "number of random walks per word that leads to a state of the hypothesis, over the whole run",
    "walk_length": "maximal length of a random walk",
}
COLUMNS = ["automaton_size", "total_time", "checked_length", "resets", "steps"]


def make_oracle(name, system, traces, options):
    if name == "search":
        return StateSearchEqOracle(system, **options)
    if name == "blackbox":
        return BlackBoxEqOracle(system, traces=[trace for _, trace in traces], **options)
    return RandomWMethodEqOracle(system.alphabet, system, traces, **options)


def run(benchmark, oracle_name, options):
    """Return the learned DFA as text and a dictionary with the values of the columns."""
    system_class = BlackBoxRersSystem if oracle_name == "blackbox" else RersSystem
    with system_class(benchmark, alphabets[benchmark]) as system:
        oracle = make_oracle(oracle_name, system, counter_examples_dict[benchmark]["1"], options)
        result = learn(system.alphabet, system.query, oracle.find_cex, single_accepting_sink=True)
    values = {"automaton_size": result.dfa.size, "total_time": result.stats.total_time}
    if oracle_name != "random":
        values["checked_length"] = "all" if oracle.checked_length == math.inf else oracle.checked_length
    if oracle_name == "blackbox":
        values |= {"resets": system.resets, "steps": system.steps}
    return str(result.dfa), values


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-b", "--benchmark", default="m24", choices=[*BENCHMARKS, "all"], metavar="BENCHMARK",
                        help="a benchmark such as m24 (default), or 'all'")
    parser.add_argument("-t", "--timeout", type=int, default=200,
                        help="timeout per benchmark in seconds (default: %(default)s)")
    parser.add_argument("--oracle", choices=ORACLE_OPTIONS, default="search",
                        help="search the states of the system (default), use only its outputs, or test random words")
    for option, description in OPTION_HELP.items():
        defaults = ", ".join(f"{oracle}: {options[option]}" for oracle, options in ORACLE_OPTIONS.items()
                             if option in options)
        parser.add_argument(f"--{option.replace('_', '-')}", type=int, metavar="N",
                            help=f"{description} (default for {defaults})")
    arguments = parser.parse_args()
    given = {option: value for option in OPTION_HELP if (value := getattr(arguments, option)) is not None}
    for option in given.keys() - ORACLE_OPTIONS[arguments.oracle].keys():
        parser.error(f"--{option.replace('_', '-')} is not an option of the oracle '{arguments.oracle}'")
    if min(arguments.timeout, *given.values(), 1) < 1:
        parser.error("the timeout and the options of the oracle must be positive")
    options = ORACLE_OPTIONS[arguments.oracle] | given

    def run_with_timeout(benchmark):
        return call_with_timeout(run, benchmark, arguments.oracle, options, timeout=arguments.timeout)

    if arguments.benchmark == "all":
        writer = csv.DictWriter(sys.stdout, ["benchmark", *COLUMNS], lineterminator="\n")
        writer.writeheader()
        failed = []
        for benchmark in BENCHMARKS:
            try:
                _, values = run_with_timeout(benchmark)
            except TimeoutError:
                values = {"automaton_size": 0, "total_time": arguments.timeout}
            except RuntimeError as error:  # For example, if the system ran out of memory.
                print(error, file=sys.stderr, flush=True)
                values = {"automaton_size": 0, "total_time": "failed"}
                failed.append(benchmark)
            writer.writerow({"benchmark": benchmark, **values})
            sys.stdout.flush()
        if failed:
            raise SystemExit(f"Failed benchmarks: {', '.join(failed)}")
        return

    print(f"Running benchmark {arguments.benchmark}\n", flush=True)
    try:
        dfa, values = run_with_timeout(arguments.benchmark)
    except TimeoutError:
        raise SystemExit(f"Timeout after {arguments.timeout} seconds") from None
    print("Learned DFA:")
    print(dfa)
    print(f"States: {values['automaton_size']}")
    print(f"Total time: {values['total_time']}")
    if "resets" in values:
        print(f"Restarts: {values['resets']}, inputs: {values['steps']}")
    checked_length = values.get("checked_length")
    if checked_length == "all":
        print("The DFA is correct for all words")
    elif checked_length is not None:
        print(f"The DFA is correct for all words of up to {checked_length} symbols; longer words were partly tested")


if __name__ == "__main__":
    main()
