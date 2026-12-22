"""Tests of the oracle for the RERS benchmarks on small systems, without Java."""

import itertools
import math
import random

import pytest

from lsharp_square import learn
from oracle import StateSearchEqOracle
from system import TransitionSystem


class RandomSystem(TransitionSystem):
    """A random finite system with bugs and illegal inputs."""

    def __init__(self, seed, states=6):
        super().__init__(["a", "b", "c"])
        generator = random.Random(seed)
        targets = [None, None, self.BUG, *range(states)]
        self.table = [{letter: target for letter in self.alphabet if (target := generator.choice(targets)) is not None}
                      for _ in range(states)]

    def compute_successors(self, states):
        return [self.table[state] for state in states]


class Counter(TransitionSystem):
    """An infinite system: the bug is reached by `stop` after a multiple of `period` other inputs, but not at first."""

    def __init__(self, period):
        super().__init__(["next", "stop"])
        self.period = period

    def compute_successors(self, states):
        return [{"next": state + 1, "stop": self.BUG if state and state % self.period == 0 else state + 1}
                for state in states]


def learn_system(system, oracle):
    return learn(system.alphabet, system.query, oracle.find_cex, single_accepting_sink=True).dfa


def shortest_counterexample(system, dfa, length):
    for word in itertools.chain.from_iterable(itertools.product(system.alphabet, repeat=n) for n in range(length + 1)):
        output = system.query(word)
        state = dfa.initial_state
        for letter in word:
            state = state.transitions[letter]
        if output is not None and output != state.is_accepting:
            return word
    return None


@pytest.mark.parametrize("seed", range(20))
def test_shortest_counterexamples_of_finite_systems(seed):
    system = RandomSystem(seed)
    # The hypotheses for another system give counterexamples of various lengths.
    hypotheses = []
    other = RandomSystem(seed + 1000)
    other_oracle = StateSearchEqOracle(other, 100)
    learn(other.alphabet, other.query, lambda dfa: hypotheses.append(dfa) or other_oracle.find_cex(dfa),
          single_accepting_sink=True)
    for hypothesis in hypotheses:
        found = StateSearchEqOracle(system, 100).find_cex(hypothesis)
        expected = shortest_counterexample(system, hypothesis, 6)
        if expected is not None:
            assert len(found) == len(expected)
            assert shortest_counterexample(system, hypothesis, len(found)) is not None
        else:
            assert found is None or len(found) > 6


@pytest.mark.parametrize("seed", range(20))
def test_finite_systems_are_checked_completely(seed):
    system = RandomSystem(seed)
    oracle = StateSearchEqOracle(system, 100)
    dfa = learn_system(system, oracle)
    assert oracle.checked_length == math.inf
    assert shortest_counterexample(system, dfa, 7) is None


def test_limit_on_infinite_system():
    system = Counter(period=3)
    oracle = StateSearchEqOracle(system, 50)
    dfa = learn_system(system, oracle)
    assert dfa.size == 5  # The initial state, the three remainders and the accepting state.
    assert len(system.transitions) <= 50
    assert 8 <= oracle.checked_length < math.inf
    assert shortest_counterexample(system, dfa, 10) is None


def test_random_walks_find_counterexamples_beyond_the_search():
    system = Counter(period=90)
    oracle = StateSearchEqOracle(system, 100)
    oracle.CHUNK = 4  # Fewer parallel walks, so that each of them can be longer.
    never_accepting = learn(system.alphabet, lambda word: False if system.query(word) is False else None,
                            lambda dfa: None, single_accepting_sink=True).dfa
    counterexample = oracle.find_cex(never_accepting)
    assert oracle.checked_length == 80
    assert len(counterexample) == 91
    assert system.query(counterexample) is True


def test_words_after_a_bug_or_illegal_input_are_unknown():
    system = TransitionSystem(["a", "b"])
    system.transitions = {0: {"a": TransitionSystem.BUG}}
    assert system.query(()) is False
    assert system.query(("a",)) is True
    assert system.query(("b",)) is None
    assert system.query(("a", "a")) is None
    assert system.query(("b", "a")) is None
