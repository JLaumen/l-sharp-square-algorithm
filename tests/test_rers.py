"""Tests of the oracle for the RERS benchmarks on small systems, without Java."""

import itertools
import math
import random

import pytest

from lsharp_square import learn
from oracle import BlackBoxEqOracle, RandomWMethodEqOracle, StateSearchEqOracle
from system import TransitionSystem, WordSystem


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


class BlackBox(WordSystem):
    """Tests words on another system, of which only the outputs are used."""

    def __init__(self, system):
        super().__init__(system.alphabet)
        self.system = system

    def compute_successors(self, states):
        successors = []
        number = len(self.lengths)
        for state in states:
            outputs = {letter: self.system.query((*self.word(state), letter)) for letter in self.alphabet}
            successors.append({})
            for letter, output in outputs.items():
                if output is not None:
                    successors[-1][letter] = self.BUG if output else number
                    number += not output
        return successors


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
            state = hypothesis.initial_state
            for letter in found:
                state = state.transitions[letter]
            assert system.query(found) is (not state.is_accepting)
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
    explored = []

    def find_counterexample(hypothesis):
        before = len(system.transitions)
        counterexample = oracle.find_cex(hypothesis)
        explored.append(len(system.transitions) - before)
        return counterexample

    dfa = learn(system.alphabet, system.query, find_counterexample, single_accepting_sink=True).dfa
    assert dfa.size == 5  # The initial state, the three remainders and the accepting state.
    assert max(explored) <= 50
    assert 8 <= oracle.checked_length < math.inf
    assert shortest_counterexample(system, dfa, 10) is None


def test_random_walks_find_counterexamples_beyond_the_search():
    system = Counter(period=90)
    oracle = StateSearchEqOracle(system, 100)
    oracle.CHUNK = 4  # Fewer parallel walks, so that each of them can be longer.
    counterexample = oracle.find_cex(never_accepting(Counter(period=90)))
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


@pytest.mark.parametrize("seed", range(20))
def test_black_box_oracle_agrees_with_state_search(seed):
    system = RandomSystem(seed)
    black_box = BlackBox(system)
    dfa = learn_system(black_box, BlackBoxEqOracle(black_box, 1000, lookahead=3))
    assert StateSearchEqOracle(system, 100).find_cex(dfa) is None


@pytest.mark.parametrize("seed", range(20))
def test_checked_length_of_black_box_oracle(seed):
    system = RandomSystem(seed)
    black_box = BlackBox(system)
    oracle = BlackBoxEqOracle(black_box, 30, lookahead=1)
    dfa = learn_system(black_box, oracle)
    assert shortest_counterexample(system, dfa, min(oracle.checked_length, 7)) is None


def never_accepting(system):
    """A hypothesis that agrees with the system on all words that do not reach a bug."""
    return learn(system.alphabet, lambda word: False if system.query(word) is False else None, lambda dfa: None,
                 single_accepting_sink=True).dfa


def test_black_box_walks_find_differences_beyond_the_lookahead():
    system = Counter(period=40)
    oracle = BlackBoxEqOracle(BlackBox(system), 1000, lookahead=2)
    oracle.CHUNK = 4  # Fewer parallel walks, so that each of them can be longer.
    counterexample = oracle.find_cex(never_accepting(system))
    assert len(counterexample) >= 41
    assert system.query(counterexample) is True
    assert oracle.checked_length < 41


def test_black_box_oracle_tests_the_known_trace():
    system = Counter(period=200)
    trace = ("next",) * 200 + ("stop",)
    hypothesis = never_accepting(system)
    assert BlackBoxEqOracle(BlackBox(system), 1).find_cex(hypothesis) is None
    assert BlackBoxEqOracle(BlackBox(system), 1, traces=[trace]).find_cex(hypothesis) == trace


def test_black_box_words_stay_short_if_few_words_are_legal():
    class Cycle(TransitionSystem):
        def compute_successors(self, states):
            return [{"a": (state + 1) % 3} for state in states]

    black_box = BlackBox(Cycle(["a", "b"]))
    oracle = BlackBoxEqOracle(black_box, 10_000, lookahead=2, walk_length=20)
    assert oracle.find_cex(never_accepting(Cycle(["a", "b"]))) is None
    assert 20 <= oracle.checked_length < math.inf
    # A walk of 20 inputs can start in a word of length 20, and the last word is extended by one input.
    assert max(black_box.lengths) <= 41


@pytest.mark.parametrize("limit, lookahead", [(30, 4), (30, 6), (100, 2), (100, 4), (300, 3)])
@pytest.mark.parametrize("seed", range(10))
def test_checked_length_after_an_incomplete_search(seed, limit, lookahead):
    system = RandomSystem(seed)
    oracle = BlackBoxEqOracle(BlackBox(system), limit, lookahead=lookahead)
    # This hypothesis is wrong for any word that reaches a bug.
    if oracle.find_cex(never_accepting(system)) is None:
        shortest = shortest_counterexample(system, never_accepting(system), min(oracle.checked_length, 7))
        assert shortest is None


class Tree(TransitionSystem):
    """All words over two letters are legal, and never reach a bug."""

    def __init__(self):
        super().__init__(["a", "b"])

    def compute_successors(self, states):
        return [{"a": 2 * state + 1, "b": 2 * state + 2} for state in states]


@pytest.mark.parametrize("limit, length", [(40, 5), (200, 7)])  # The search may explore 80% of the limit.
@pytest.mark.parametrize("lookahead", [2, 3, 5, 6, 8])
def test_checked_length_counts_all_complete_levels(limit, length, lookahead):
    oracle = BlackBoxEqOracle(BlackBox(Tree()), limit, lookahead=lookahead)
    assert oracle.find_cex(never_accepting(Tree())) is None
    assert oracle.checked_length == length


def test_random_oracle_compares_with_all_tested_words():
    system = Counter(period=6)
    correct = learn_system(system, StateSearchEqOracle(system, 100))
    oracle = RandomWMethodEqOracle(system.alphabet, system, [("+", ("next",))], walks_per_state=100)
    assert oracle.find_cex(correct) is None
    # This uses up the walks from the empty word, the only access sequence of the next hypothesis.
    counterexample = oracle.find_cex(never_accepting(system))
    assert counterexample is not None
    assert system.query(counterexample) is True


def test_restarts_and_inputs_of_a_black_box():
    black_box = BlackBox(Counter(period=5))
    assert black_box.query(("next", "next", "next")) is False
    # The empty word and those of length 1 and 2 are extended by both inputs.
    assert black_box.resets == 6
    assert black_box.steps == 2 * (1 + 2 + 3)
    assert black_box.query(("next", "stop")) is False  # Known by now.
    assert black_box.resets == 6
