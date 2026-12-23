# Repository for the CAV paper "An L# Based Algorithm for Active Learning of Minimal Separating Automata"

**Authors:**  
Jasper Laumen  
Leonne Snel  
Frits Vaandrager

---

# OLIVEIRA BENCHMARKS

## Setup

The Oliveira benchmarks run from the main branch. The learner is written in C++ with a Python interface; installing it
requires Python 3.10 or newer with its development headers, and a C++20 compiler.
Create a virtual environment in the repository and install the package:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install ".[benchmarks]"
```

This downloads and compiles [CaDiCaL](https://github.com/arminbiere/cadical) 1.9.5. To use a local source tree instead,
add `-Ccmake.define.CADICAL_SOURCE_DIR=/path/to/cadical`.

The learned automata have the same sizes as those of the last pure-Python version (commit `7334f46`), but the numbers of
queries can differ slightly, as the solver may find other hypotheses of the same size.

---

## Using the Learner

```python
from lsharp_square import Sample, learn

sample = Sample.from_file("benchmarking/benchmarks/all/randm10.02.02.18.020_0030.04.aba.beta")
result = learn(sample.alphabet, sample.membership, sample.find_counterexample)
print(result.dfa)    # an AALpy Dfa
print(result.stats)  # queries, observation tree size and times
```

`learn` works with any teacher: `membership` maps a word (a tuple of symbols) to `True`, `False` or, if unknown, `None`,
and `find_counterexample` maps a DFA to a word it labels wrongly, or `None`. The `find_cex` method of an AALpy
equivalence oracle can be passed directly. By default, all extensions of an unknown word are assumed to be unknown;
pass `assume_prefix_closed=False` if that does not hold.

With `single_accepting_sink=True`, `learn` returns a smallest DFA among those with exactly one accepting state, which is
never left. Such a DFA describes how a bug is reached.

---

## Running the Benchmarks

To run the complete benchmark as in the paper:

```bash
python3 run_benchmarks.py
```

The results will be saved in:

```
benchmarking/results
```

Note: this takes roughly a quarter of an hour, mostly for the test cases that reach the timeout.

---

## Analysing the Results

To summarise a results file and plot the results:

```bash
python3 analyze_results.py benchmarking/results/benchmark_t200_all.csv
```

Without an argument, the newest file in `benchmarking/results` is used.
This prints the number of solved test cases, statistics per number of states of the target DFA, and the unsolved test
cases. Plots of the solved test cases, running time, membership queries and validity queries are saved as PNG files in
`benchmarking/plots/<results file name>/`.

---

## Technical Review Examples

For quick testing, small examples are provided:

```bash
python3 run_benchmarks.py -e [EXAMPLE]
```

Where `[EXAMPLE]` is any number between **4 and 23**.

These examples finish within a second.

---

## Additional Options

You can use the following optional arguments:

- `-t [SECONDS]`  
  Timeout per test case (default: 200 seconds).

- `-j [JOBS]`  
  Run multiple test cases in parallel, each in its own process.

Using `-j` can significantly reduce the total runtime of the full benchmark, but may affect the runtime of individual test cases depending on available system resources.

## Development

```bash
pip install -e ".[benchmarks,test]" -Ccmake.define.LSHARP_SQUARE_CHECKS=ON
pytest
```

`LSHARP_SQUARE_CHECKS` verifies the incrementally maintained apartness relation in every round. The learner is in `cpp/`
and the Python package in `src/lsharp_square/`.

---

# RERS BENCHMARKS

These benchmarks learn bug descriptions for the RERS 2019 systems of
[Automata Models for Effective Bug Description](https://github.com/bThink-BGU/Papers-2025-MODELS-Automata-Bug-Description).
The scripts are in `rers_benchmarks/`.

Equivalence queries are answered by running the system; no model of it is needed. There are three oracles:

- `search` (default) reads the state of the system. It searches the reachable pairs of a state of the system and a state
  of the hypothesis. If the system has few reachable states, the search is complete and the learned DFA is correct for
  all words.
- `blackbox` only restarts the system, gives it inputs and observes the outputs. It treats two words as equivalent if
  they lead to the same state of the hypothesis and have the same outputs after all further words of up to a few inputs.
  It extends one word per class of equivalent words, then two, four, and so on. It also uses the known trace that leads
  to the bug.
- `random` tests random words around the states of the hypothesis. It misses many counterexamples.

If `search` or `blackbox` does not cover the complete system, the DFA is correct for all words up to a certain length.
Longer words are partly tested, also by random walks over legal inputs, so the DFA can still be wrong for some of them.

## Setup

To run the RERS benchmarks, first build the Docker image (from the rers branch):

```bash
docker build -t l-sharp-square-rers .
```

Alternatively, pull the Docker image from Docker Hub:

```bash
docker pull jlaumen/l-sharp-square-rers
```

Run the Docker image:

```bash
docker run -it --rm l-sharp-square-rers
```

---

## Running the Benchmarks

To run the complete benchmark as in the paper:

```bash
python3 main.py -b all > results.csv
```

The results will be saved to:

```
results.csv
```

The column `checked_length` contains the length up to which the learned DFA is known to be correct, or `all` if it is
correct for all words. The columns `resets` and `steps` contain the number of times that the `blackbox` oracle and the
learner together started the system, and the number of inputs that they gave it. Benchmarks that reach the timeout have
size 0. If a benchmark fails, for example because it runs out of memory, its size is also 0 and its time is `failed`.

This takes roughly eight minutes, or eleven minutes with `--oracle blackbox`.

---

## Running Individual Test Cases

To run a single test case:

```bash
python3 main.py -b m24
```

You can replace `m24` with any other available test case.

This example should finish within a few seconds.

---

## Options

- `-t [SECONDS]`  
  Timeout per benchmark (default: 200 seconds).

- `--oracle [ORACLE]`  
  The equivalence oracle: `search` (default), `blackbox` or `random`.

Each oracle has its own options. Larger limits find more counterexamples, but take more time and memory, so the timeout
may have to be increased as well. A larger lookahead merges fewer words wrongly, but leaves fewer words to search deeper.

| Oracle     | Option              | Default | Meaning |
|------------|---------------------|---------|---------|
| `search`   | `--max-states`      | 100000  | Number of new system states that may be explored per equivalence query |
|            | `--walk-length`     | 1000    | Maximal length of a random walk |
| `blackbox` | `--max-words`       | 60000   | Number of new words that may be explored per equivalence query |
|            | `--lookahead`       | 2       | Number of inputs after which the outputs of equivalent words are compared |
|            | `--walk-length`     | 100     | Maximal length of a random walk, and of the words that the search extends |
| `random`   | `--walks-per-state` | 900     | Number of random walks per word that leads to a state of the hypothesis, over the whole run |
|            | `--walk-length`     | 30      | Maximal length of a random walk |

---

## Running the Algorithm of the Paper

The Docker image can also run the algorithm of the paper, with its own Python environment in `/venv-paper`. Run, for
example, the setup UNR (1), FDR (2) or ADR (3) of a benchmark:

```bash
/venv-paper/bin/python paper_main.py -B m164 -T 1
```

`paper_main.py` runs the unchanged algorithm of the paper's repository, but with one Java process instead of one or two
per step. The outputs and counted queries are the same. The paper's own script, without this change, is
`original_main.py`:

```bash
/venv-paper/bin/python original_main.py -B m164 -T 1
```

It writes its results to the directory `output`.
