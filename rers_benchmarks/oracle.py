"""Equivalence oracles for bug descriptions."""

import itertools
import math
import random
from collections import deque

from aalpy.base import Oracle


class StateSearchEqOracle(Oracle):
    """Search counterexamples in the product of the system and the hypothesis.

    Words that lead to the same states of the system and the hypothesis have the same extensions, so the oracle
    visits every such pair of states only once. It first searches breadth-first, which finds shortest
    counterexamples. If this ends before the limit on the number of explored system states is reached, the
    hypothesis is correct for all words. Otherwise, it is correct for all words up to a certain length, and the
    oracle looks for longer counterexamples by random walks over legal inputs, which start in the initial state or
    where the search stopped.

    Attributes:
        checked_length: If ``find_cex`` returned ``None``, the hypothesis agrees with the system on all words up to
            this length; infinity if it agrees on all words.
    """

    SEARCH_SHARE = 0.8  # Part of the explored states that is available to the breadth-first search.
    CHUNK = 256  # Number of pairs that are handled at once, as computing transitions one by one is slow.
    WALK_LENGTH = 1000  # Maximal length of a random walk.
    WALK_STEPS = 10  # Number of steps of all random walks per call, relative to the maximal number of states.

    def __init__(self, system, max_states, seed=0):
        """
        Args:
            system: A ``TransitionSystem``.
            max_states: Maximal number of explored states of the system, over all calls together.
            seed: Seed of the random walks.
        """
        super().__init__(system.alphabet, system)
        self.max_states = max_states
        self.random = random.Random(seed)
        self.checked_length = 0
        self._origins = {}  # The previous pair and the input for each pair found in this call.

    def find_cex(self, hypothesis):
        """Return a word on which the hypothesis and the system differ, or ``None`` if none is found."""
        self.num_queries += 1
        if hypothesis.initial_state.is_accepting:
            return ()
        start = (0, hypothesis.initial_state)
        self._origins = {start: None}
        counterexample, frontier = self._search(start)
        if counterexample is None and frontier:
            counterexample = self._walk(start, frontier)
        return counterexample

    def _search(self, start):
        """Search breadth-first. Returns a counterexample and the pairs that the limit left unexplored."""
        self.checked_length = math.inf
        frontier = []
        layer = [start]
        for length in itertools.count():
            next_layer = []
            for begin in range(0, len(layer), self.CHUNK):
                chunk = layer[begin:begin + self.CHUNK]
                self._explore(chunk, self.SEARCH_SHARE * self.max_states)
                for pair in chunk:
                    if pair[0] not in self.sul.transitions:
                        frontier.append(pair)
                        self.checked_length = min(self.checked_length, length)
                        continue
                    counterexample, successors = self._visit(pair)
                    if counterexample is not None:
                        return counterexample, frontier
                    next_layer.extend(successors)
            if not next_layer:
                return None, frontier
            layer = next_layer

    def _walk(self, start, frontier):
        """Walk randomly over legal inputs, half of the time from the frontier. Returns a counterexample or ``None``."""

        def begin(index):
            return self.random.choice(frontier) if index % 2 else start, self.random.randint(1, self.WALK_LENGTH)

        walks = [begin(index) for index in range(self.CHUNK)]  # The current pair and the remaining length.
        for _ in range(0, self.WALK_STEPS * self.max_states, self.CHUNK):
            self._explore([pair for pair, _ in walks], self.max_states)
            for index, (pair, remaining) in enumerate(walks):
                successors = []
                if pair[0] in self.sul.transitions:
                    counterexample, _ = self._visit(pair)
                    if counterexample is not None:
                        return counterexample
                    successors = [(target, pair[1].transitions[letter])
                                  for letter, target in self.sul.transitions[pair[0]].items() if target != self.sul.BUG]
                walks[index] = ((self.random.choice(successors), remaining - 1) if successors and remaining > 1
                                else begin(index))
        return None

    def _explore(self, pairs, limit):
        """Compute the transitions from the system states of the pairs, as far as the limit allows."""
        new = [state for state in dict.fromkeys(state for state, _ in pairs) if state not in self.sul.transitions]
        self.sul.explore(new[:max(0, int(limit) - len(self.sul.transitions))])

    def _visit(self, pair):
        """Compare all successors of a pair. Returns a counterexample and the pairs that were not found before."""
        state, hypothesis_state = pair
        new_pairs = []
        for letter, target in self.sul.transitions[state].items():
            self.num_steps += 1
            next_state = hypothesis_state.transitions[letter]
            is_bug = target == self.sul.BUG
            if is_bug != next_state.is_accepting:
                return self._word(pair) + (letter,), new_pairs
            if not is_bug and (target, next_state) not in self._origins:
                self._origins[target, next_state] = pair, letter
                new_pairs.append((target, next_state))
        return None, new_pairs

    def _word(self, pair):
        word = []
        while self._origins[pair] is not None:
            pair, letter = self._origins[pair]
            word.append(letter)
        return tuple(reversed(word))


class RandomWMethodEqOracle(Oracle):
    """Search counterexamples around the states of the hypothesis.

    The oracle first tries the known traces. Then it extends, for every hypothesis state that is reached
    without unknown outputs, a shortest such access sequence by all subsequences of the bug trace, and
    finally by random walks.
    """

    def __init__(self, alphabet, sul, traces, bug_trace=None, walks_per_state=25, walk_len=12):
        """
        Args:
            alphabet: The input symbols.
            sul: The system, with outputs ``True``, ``False`` and, if unknown, ``None``.
            traces: Known traces as pairs of a label (``+``, ``-`` or ``?``) and a word.
            bug_trace: A trace that leads to the bug; by default the first one labelled ``+``.
            walks_per_state: Number of random walks per access sequence, over all calls together.
            walk_len: Maximal length of a random walk.
        """
        super().__init__(alphabet, sul)
        self.traces = traces
        self.walks_per_state = walks_per_state
        self.walk_len = walk_len
        self.walks = {}  # Number of random walks done per access sequence.
        if bug_trace is None:
            bug_trace = next(trace for label, trace in traces if label == "+")
        # Without duplicates, shortest first.
        self.bug_subsequences = list(dict.fromkeys(itertools.chain.from_iterable(
            itertools.combinations(bug_trace, length) for length in range(1, len(bug_trace) + 1))))

    def find_cex(self, hypothesis):
        """Return a word on which the hypothesis and the system differ, or ``None`` if none is found."""
        for word in self._test_words(hypothesis):
            counterexample = self._check(hypothesis, word)
            if counterexample is not None:
                return counterexample
        return None

    def _test_words(self, hypothesis):
        for label, trace in self.traces:
            if label != "?":
                yield tuple(trace)

        access_sequences = self._access_sequences(hypothesis)
        for prefix in access_sequences:
            for subsequence in self.bug_subsequences:
                yield prefix + subsequence

        walks = [prefix for prefix in access_sequences
                 for _ in range(self.walks_per_state - self.walks.get(prefix, 0))]
        random.shuffle(walks)
        for prefix in walks:
            self.walks[prefix] = self.walks.get(prefix, 0) + 1
            yield prefix + tuple(random.choice(self.alphabet) for _ in range(random.randint(1, self.walk_len)))

    def _check(self, hypothesis, word):
        """Return the shortest prefix of the word with different known outputs, or ``None``."""
        self.reset_hyp_and_sul(hypothesis)
        counterexample = None
        for length, letter in enumerate(word, 1):
            accepted = hypothesis.step(letter)
            output = self.sul.step(letter)
            self.num_steps += 1
            if output is None:
                break
            if output != accepted:
                counterexample = word[:length]
                break
        self.sul.post()
        return counterexample

    def _access_sequences(self, hypothesis):
        """Find shortest words with only known outputs to the states that have one."""
        access_sequences = {hypothesis.initial_state: ()}
        queue = deque(access_sequences)
        while queue:
            state = queue.popleft()
            for letter in self.alphabet:
                target = state.transitions[letter]
                if target in access_sequences:
                    continue
                word = access_sequences[state] + (letter,)
                if self._is_known(word):
                    access_sequences[target] = word
                    queue.append(target)
        return list(access_sequences.values())

    def _is_known(self, word):
        self.sul.pre()
        known = True
        for letter in word:
            self.num_steps += 1
            if self.sul.step(letter) is None:
                known = False
                break
        self.sul.post()
        return known
