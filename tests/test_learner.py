import itertools
import os
import random
import signal
import threading

import pytest
from aalpy.base import SUL
from aalpy.oracles import WMethodEqOracle

from lsharp_square import Sample, _core, learn


def learn_sample(sample, **options):
    result = learn(sample.alphabet, sample.membership, sample.find_counterexample, **options)
    assert sample.find_counterexample(result.dfa) is None
    return result


def smallest_dfa_size(words, alphabet, limit):
    """Find the size of a smallest DFA for labelled words by trying all transition functions."""
    for size in range(1, limit + 1):
        for table in itertools.product(range(size), repeat=size * len(alphabet)):
            outputs = {}
            for word, accepted in words.items():
                state = 0
                for symbol in word:
                    state = table[state * len(alphabet) + alphabet.index(symbol)]
                if outputs.setdefault(state, accepted) != accepted:
                    break
            else:
                return size
    return None


def random_dfa_sample(generator, alphabet, states, length, known, prefix_closed):
    """Label words of up to ``length`` symbols by a random DFA and drop some of them."""
    table = {(state, symbol): generator.randrange(states) for state in range(states) for symbol in alphabet}
    accepting = [generator.random() < 0.5 for _ in range(states)]
    words = {}
    for word in itertools.chain.from_iterable(itertools.product(alphabet, repeat=n) for n in range(length + 1)):
        if generator.random() < known and (not prefix_closed or not word or word[:-1] in words):
            state = 0
            for symbol in word:
                state = table[state, symbol]
            words[word] = accepting[state]
    return Sample(words.items(), alphabet)


@pytest.mark.parametrize("prefix_closed", [True, False])
@pytest.mark.parametrize("alphabet, states", [("ab", 3), ("abc", 2)])
@pytest.mark.parametrize("seed", range(25))
def test_learned_dfa_is_minimal(seed, alphabet, states, prefix_closed):
    generator = random.Random(seed)
    sample = random_dfa_sample(generator, list(alphabet), states, 4, generator.uniform(0.3, 1), prefix_closed)
    result = learn_sample(sample, assume_prefix_closed=prefix_closed)
    assert result.dfa.size == smallest_dfa_size(sample.words, alphabet, states)


@pytest.mark.parametrize("seed", range(15))
def test_wrong_prefix_closed_assumption(seed):
    """Counterexamples through words assumed to be unknown are still taken into account."""
    generator = random.Random(seed)
    sample = random_dfa_sample(generator, ["a", "b"], 3, 5, 0.4, prefix_closed=False)
    assert learn_sample(sample).dfa.size == smallest_dfa_size(sample.words, "ab", 3)


def test_unary_and_empty_alphabets():
    assert learn_sample(Sample([("a" * n, n % 5 == 0) for n in range(12)])).dfa.size == 5
    assert learn_sample(Sample([("", True)])).dfa.size == 1
    assert learn_sample(Sample([])).dfa.size == 1


def test_many_states():
    """Beyond 32 states, the encoding uses sequential counters."""
    sample = Sample([("a" * n, n % 36 == 0) for n in range(80)])
    assert learn_sample(sample).dfa.size == 36


def test_statistics():
    queries = []
    sample = Sample([("", False), ("a", True), ("ab", True), ("aba", False)])

    def membership(word):
        queries.append(word)
        return sample.membership(word)

    stats = learn(["a", "b"], membership, sample.find_counterexample).stats
    assert stats.membership_queries == len(queries) == len(set(queries))
    assert stats.membership_symbols == sum(map(len, queries))
    assert stats.equivalence_queries >= 1
    assert stats.rounds >= stats.equivalence_queries
    assert stats.total_time >= stats.solver_time + stats.equivalence_time


def test_aalpy_oracle():
    class Teacher(SUL):
        def pre(self):
            self.count = 0

        def post(self):
            pass

        def step(self, symbol):
            self.count += symbol == "a"
            return self.count % 3 == 0

    oracle = WMethodEqOracle(["a", "b"], Teacher(), max_number_of_states=4)
    dfa = learn(["a", "b"], lambda word: word.count("a") % 3 == 0, oracle.find_cex).dfa
    assert dfa.size == 3


def test_invalid_arguments():
    with pytest.raises(ValueError, match="duplicate"):
        learn(["a", "a"], lambda word: True, lambda dfa: None)
    with pytest.raises(ValueError, match="not in the alphabet"):
        learn(["a"], lambda word: True, lambda dfa: ("b",))
    with pytest.raises(ValueError, match="already agrees"):
        learn(["a"], lambda word: True, lambda dfa: ("a",))
    with pytest.raises(ValueError, match="unknown"):
        learn(["a"], lambda word: None, lambda dfa: ("a", "a"))


def test_callback_exceptions_are_propagated():
    def fail(argument):
        raise LookupError("teacher failed")

    def fail_later(word):
        return fail(word) if len(word) == 3 else True

    with pytest.raises(LookupError, match="teacher failed"):
        learn(["a", "b"], fail, lambda dfa: None)
    with pytest.raises(LookupError, match="teacher failed"):
        learn(["a", "b"], fail_later, lambda dfa: None)
    with pytest.raises(LookupError, match="teacher failed"):
        learn(["a", "b"], lambda word: True, fail)


def test_solver_can_be_interrupted():
    """A signal handler that raises stops a long SAT search."""
    generator = random.Random(1)
    words = {tuple(word): generator.random() < 0.5 for word in itertools.product((0, 1), repeat=9)}
    learner = _core.Learner(2, lambda word: words.get(tuple(word)), assume_prefix_closed=False)
    # Processes started in the background may ignore SIGINT.
    previous_handler = signal.signal(signal.SIGINT, signal.default_int_handler)
    timer = threading.Timer(1, os.kill, (os.getpid(), signal.SIGINT))
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            learner.build_hypothesis()
    finally:
        timer.cancel()
        signal.signal(signal.SIGINT, previous_handler)
