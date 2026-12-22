"""Learn bug descriptions for the RERS benchmarks.

This script runs in the repository https://github.com/bThink-BGU/Papers-2025-MODELS-Automata-Bug-Description, which
provides the modules ``data`` and ``rers_sul_s_t``; the Dockerfile sets this up.
"""

import argparse
import random
import warnings

from aalpy.base.SUL import CacheSUL
from aalpy.utils import load_automaton_from_file, make_input_complete
from data.counter_examples import counter_examples_dict
from rers_sul_s_t import RERSSULST

from lsharp_square import learn
from oracle import RandomWMethodEqOracle
from system import SystemDCSULST

BENCHMARKS = ["m24", "m45", "m54", "m55", "m76", "m95", "m135", "m158", "m159", "m164", "m172", "m181", "m183", "m185",
              "m201", "m22", "m27", "m41", "m106", "m131", "m132", "m167", "m173", "m182", "m189", "m196", "m199"]
T_TYPE = "1"


def run(benchmark):
    random.seed(0)
    T = load_automaton_from_file(f"data/{benchmark}/T{T_TYPE}.dot", automaton_type="dfa")
    make_input_complete(T, missing_transition_go_to="sink_state")
    system = CacheSUL(RERSSULST(benchmark=benchmark, t_type=T_TYPE, for_T=False, is_prefix_closed=False,
                                is_suffix_closed=False))
    alphabet = system.sul.alphabet
    sul = SystemDCSULST(T, system)
    oracle = RandomWMethodEqOracle(alphabet, sul, counter_examples_dict[benchmark][T_TYPE], walks_per_state=900,
                                   walk_len=30)
    return learn(alphabet, sul.query, oracle.find_cex, single_accepting_sink=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-b", "--benchmark", default="m24", choices=[*BENCHMARKS, "all"], metavar="BENCHMARK",
                        help="a benchmark such as m24 (default), or 'all'")
    benchmark = parser.parse_args().benchmark

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if benchmark == "all":
            print("benchmark,automaton_size,total_time")
            for name in BENCHMARKS:
                result = run(name)
                print(f"{name},{result.dfa.size},{result.stats.total_time}", flush=True)
        else:
            print(f"Running benchmark {benchmark}\n")
            result = run(benchmark)
            print("Learned DFA:")
            print(result.dfa)
            print(f"Total time: {result.stats.total_time}")


if __name__ == "__main__":
    main()
