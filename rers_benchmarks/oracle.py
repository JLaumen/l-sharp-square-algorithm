"""Randomised equivalence oracle for bug descriptions."""

import itertools
from collections import deque
from random import choice, randint, shuffle

from aalpy.base import Oracle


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
        shuffle(walks)
        for prefix in walks:
            self.walks[prefix] = self.walks.get(prefix, 0) + 1
            yield prefix + tuple(choice(self.alphabet) for _ in range(randint(1, self.walk_len)))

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
