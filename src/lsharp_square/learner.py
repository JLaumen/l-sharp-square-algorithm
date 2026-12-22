"""The learning loop: membership queries, hypotheses and equivalence queries."""

from __future__ import annotations

import time
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass

from aalpy.automata import Dfa, DfaState

from lsharp_square import _core

Word = tuple[Hashable, ...]


@dataclass(frozen=True)
class LearningStats:
    """Statistics of a learning run. Times are in seconds.

    Attributes:
        rounds: Hypothesis searches, including those that only raised the number of states.
        membership_queries: Words passed to the membership oracle.
        membership_symbols: Total length of those words.
        equivalence_queries: Hypotheses passed to the equivalence oracle.
        nodes: Stored nodes of the observation tree. Words that must be unknown because a prefix
            is unknown are not stored.
        informative_nodes: Nodes leading to a known output.
        learning_time: Building the observation tree, including membership queries.
        solver_time: Encoding and solving the hypothesis searches.
        equivalence_time: Time spent in the equivalence oracle.
        total_time: Duration of the whole run.
    """

    rounds: int
    membership_queries: int
    membership_symbols: int
    equivalence_queries: int
    nodes: int
    informative_nodes: int
    learning_time: float
    solver_time: float
    equivalence_time: float
    total_time: float


@dataclass(frozen=True)
class LearningResult:
    """A learned DFA and the statistics of the run."""

    dfa: Dfa
    stats: LearningStats


def learn(alphabet: Sequence[Hashable], membership: Callable[[Word], bool | None],
          find_counterexample: Callable[[Dfa], Sequence[Hashable] | None], *,
          assume_prefix_closed: bool = True, single_accepting_sink: bool = False) -> LearningResult:
    """Learn a smallest DFA that agrees with an incomplete teacher.

    Args:
        alphabet: The distinct input symbols.
        membership: Returns whether a word is accepted, or ``None`` if that is unknown.
        find_counterexample: Returns a word on which the DFA disagrees with ``membership``, or
            ``None`` if there is none. The ``find_cex`` method of an AALpy oracle can be used.
        assume_prefix_closed: Whether all extensions of a non-empty unknown word are unknown too.
            They are then not queried.
        single_accepting_sink: Learn a smallest DFA among those with exactly one accepting state,
            which has a self-loop for every symbol. Extensions of accepted words are then not
            queried, as they must be accepted.

    Raises:
        ValueError: If the alphabet has duplicates, a counterexample is not one, or a rejected word
            extends an accepted one although ``single_accepting_sink`` is set.
    """
    letters = {symbol: letter for letter, symbol in enumerate(alphabet)}
    if len(letters) != len(alphabet):
        raise ValueError("The alphabet contains duplicate symbols")
    symbols = list(letters)

    start = time.perf_counter()
    learner = _core.Learner(len(symbols), lambda word: membership(tuple([symbols[letter] for letter in word])),
                            assume_prefix_closed, single_accepting_sink)
    equivalence_queries = 0
    equivalence_time = 0.0
    while True:
        dfa = _to_dfa(learner.build_hypothesis(), symbols)
        equivalence_start = time.perf_counter()
        counterexample = find_counterexample(dfa)
        equivalence_time += time.perf_counter() - equivalence_start
        equivalence_queries += 1
        if counterexample is None:
            break
        try:
            word = [letters[symbol] for symbol in counterexample]
        except KeyError as error:
            raise ValueError(f"The counterexample contains {error.args[0]!r}, which is not in the alphabet") from None
        learner.add_counterexample(word)

    total_time = time.perf_counter() - start
    return LearningResult(dfa, LearningStats(
        rounds=learner.rounds,
        membership_queries=learner.membership_queries,
        membership_symbols=learner.membership_symbols,
        equivalence_queries=equivalence_queries,
        nodes=learner.nodes,
        informative_nodes=learner.informative_nodes,
        learning_time=total_time - equivalence_time - learner.solver_seconds,
        solver_time=learner.solver_seconds,
        equivalence_time=equivalence_time,
        total_time=total_time,
    ))


def _to_dfa(hypothesis: _core.Hypothesis, symbols: Sequence[Hashable]) -> Dfa:
    states = [DfaState(f"s{index}", accepting) for index, accepting in enumerate(hypothesis.accepting)]
    for state, targets in zip(states, hypothesis.transitions):
        state.transitions = {symbol: states[target] for symbol, target in zip(symbols, targets)}
    # Several AALpy equivalence oracles use the prefixes. `Dfa.compute_prefixes` finds the same ones, but
    # searches from the initial state again for every state.
    states[0].prefix = ()
    queue = [states[0]]
    for state in queue:
        for symbol, target in state.transitions.items():
            if target.prefix is None:
                target.prefix = (*state.prefix, symbol)
                queue.append(target)
    return Dfa(states[0], states)
