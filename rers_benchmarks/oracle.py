"""Equivalence oracles for bug descriptions."""

import itertools
import math
import random
from array import array
from collections import Counter, deque

import numpy as np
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
    WALK_STEPS = 10  # Number of steps of all random walks per call, relative to the maximal number of states.

    def __init__(self, system, max_states, walk_length=1000, seed=0):
        """
        Args:
            system: A ``TransitionSystem``.
            max_states: Maximal number of system states that are explored per call, in addition to the known ones.
            walk_length: Maximal length of a random walk.
            seed: Seed of the random walks.
        """
        super().__init__(system.alphabet, system)
        self.max_states = max_states
        self.walk_length = walk_length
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
        known = len(self.sul.transitions)
        counterexample, frontier = self._search(start, known + int(self.SEARCH_SHARE * self.max_states))
        if counterexample is None and frontier:
            counterexample = self._walk(start, frontier, known + self.max_states)
        return counterexample

    def _search(self, start, limit):
        """Search breadth-first. Returns a counterexample and the pairs that the limit left unexplored."""
        self.checked_length = math.inf
        frontier = []
        layer = [start]
        for length in itertools.count():
            next_layer = []
            for begin in range(0, len(layer), self.CHUNK):
                chunk = layer[begin:begin + self.CHUNK]
                self._explore(chunk, limit)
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

    def _walk(self, start, frontier, limit):
        """Walk randomly over legal inputs, half of the time from the frontier. Returns a counterexample or ``None``."""

        def begin(index):
            return self.random.choice(frontier) if index % 2 else start, self.random.randint(1, self.walk_length)

        walks = [begin(index) for index in range(self.CHUNK)]  # The current pair and the remaining length.
        for _ in range(0, self.WALK_STEPS * self.max_states, self.CHUNK):
            self._explore([pair for pair, _ in walks], limit)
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
        self.sul.explore(new[:max(0, limit - len(self.sul.transitions))])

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


class BlackBoxEqOracle(Oracle):
    """Search counterexamples without knowing the states of the system.

    The oracle explores legal words breadth-first. It treats two words as equivalent if they lead to the same state of
    the hypothesis and have the same outputs after all further words of up to ``lookahead`` inputs. It first extends one
    word of each class, then two, four, and so on, until the limit on the number of explored words is reached. As the
    words of a class can still differ, it then tests random walks over legal inputs, which start in the empty word, in a
    prefix of a known trace or in a word that was not extended.

    Every hypothesis is compared with the outputs of all words that were ever explored.

    Attributes:
        checked_length: If ``find_cex`` returned ``None``, the hypothesis agrees with the system on all words up to
            this length; infinity if it agrees on all words.
    """

    SEARCH_SHARE = 0.8  # Part of the explored words that is available to the breadth-first search.
    CHUNK = 64  # Number of words that are handled at once, as exploring words one by one is slow.

    def __init__(self, system, max_words, traces=(), lookahead=2, walk_length=100, seed=0):
        """
        Args:
            system: A ``WordSystem``.
            max_words: Maximal number of words that are explored per call, in addition to the known ones.
            traces: Words that are explored first, such as one that leads to the bug.
            lookahead: Number of inputs after which the outputs of equivalent words are compared.
            walk_length: Maximal length of a random walk. The search does not extend longer words either, as every
                test replays the complete word.
            seed: Seed of the random walks.
        """
        super().__init__(system.alphabet, system)
        self.max_words = max_words
        self.traces = traces
        self.lookahead = lookahead
        self.walk_length = walk_length
        self.random = random.Random(seed)
        self.checked_length = 0
        self._letters = {letter: number for number, letter in enumerate(system.alphabet)}
        self._limit = 0  # Total number of explored words at which the current call stops.
        # The current hypothesis, with numbers for its states and inputs, and the state that it reaches per word.
        self._table = np.empty((0, 0), dtype=np.int64)
        self._accepting = np.empty(0, dtype=bool)
        self._reached = np.zeros(1, dtype=np.int64)
        # Per lookahead and word, a number that identifies the outputs, or -1 if it is unknown.
        self._signatures = [array("q") for _ in range(lookahead)]
        self._signature_numbers = {}

    def find_cex(self, hypothesis):
        """Return a word on which the hypothesis and the system differ, or ``None`` if none is found."""
        self.num_queries += 1
        if hypothesis.initial_state.is_accepting:
            return ()
        self._set_hypothesis(hypothesis)
        counterexample = self._compare_all()
        if counterexample is not None:
            return counterexample
        starts = [0]
        for trace in self.traces:
            counterexample, prefixes = self._prefixes(trace)
            if counterexample is not None:
                return counterexample
            starts.extend(prefixes)
        search_limit = len(self.sul.transitions) + int(self.SEARCH_SHARE * self.max_words)
        self._limit = len(self.sul.transitions) + self.max_words
        self.checked_length = 0
        # Extend more and more words per class, until the limit is reached.
        for exponent in itertools.count():
            counterexample, skipped, checked_length = self._search(2 ** exponent, search_limit)
            # The limit can stop a later round at shorter words than an earlier one.
            self.checked_length = max(self.checked_length, checked_length)
            if counterexample is not None or not skipped:
                return counterexample
            # With as many words per class as the limit, only the length restricts the search.
            if len(self.sul.transitions) >= search_limit or 2 ** exponent >= self.max_words:
                return self._walk(starts, skipped)

    def _set_hypothesis(self, hypothesis):
        numbers = {state: number for number, state in enumerate(hypothesis.states)}
        self._table = np.array([[numbers[state.transitions[letter]] for letter in self.alphabet]
                                for state in hypothesis.states])
        self._accepting = np.array([state.is_accepting for state in hypothesis.states])
        self._reached[0] = numbers[hypothesis.initial_state]

    def _prefixes(self, trace):
        """Explore the legal prefixes of a word. Returns a counterexample and the prefixes."""
        word, prefixes = 0, []
        for letter in trace:
            counterexample = self._explore([word], len(self.sul.transitions) + 1)
            if counterexample is not None:
                return counterexample, prefixes
            word = self.sul.transitions.get(word, {}).get(letter, self.sul.BUG)
            if word == self.sul.BUG:
                break
            prefixes.append(word)
        return None, prefixes

    def _search(self, representatives, limit):
        """Search breadth-first.

        Returns a counterexample, the words that were not extended and the length up to which all words were compared.
        """
        checked_length = math.inf
        extended = Counter()  # Number of extended words per class.
        skipped = []
        layer = [0]
        for length in itertools.count():
            next_layer = []
            for begin in range(0, len(layer), self.CHUNK):
                chunk = layer[begin:begin + self.CHUNK]
                counterexample, levels = self._look_ahead(chunk, limit)
                if counterexample is not None:
                    return counterexample, skipped, 0
                for word in chunk:
                    signature = self._signature(word, self.lookahead)
                    key = int(self._reached[word]), signature
                    if signature is None or extended[key] == representatives or length >= self.walk_length:
                        skipped.append(word)
                        # The words that were explored to look ahead have been compared as well.
                        checked_length = min(checked_length, length + (levels if signature is None else self.lookahead))
                    else:
                        extended[key] += 1
                        next_layer.extend(self._legal_extensions(word))
            if not next_layer:
                return None, skipped, checked_length
            layer = next_layer

    def _walk(self, starts, skipped):
        """Walk randomly over legal inputs, half of the time from skipped words."""

        def begin(index):
            return self.random.choice(skipped if index % 2 else starts), self.random.randint(1, self.walk_length)

        walks = [begin(index) for index in range(self.CHUNK)]  # The current word and the remaining length.
        for _ in range(self.max_words):
            if len(self.sul.transitions) >= self._limit:
                break
            counterexample = self._explore([word for word, _ in walks], self._limit)
            if counterexample is not None:
                return counterexample
            for index, (word, remaining) in enumerate(walks):
                extensions = self._legal_extensions(word) if word in self.sul.transitions else []
                walks[index] = ((self.random.choice(extensions), remaining - 1) if extensions and remaining > 1
                                else begin(index))
        return None

    def _look_ahead(self, words, limit):
        """Explore the words and their extensions as far as needed for the signatures.

        Returns a counterexample and the number of inputs by which all legal extensions were compared.
        """
        levels = 0
        for level in range(1, self.lookahead + 1):
            counterexample = self._explore(words, limit)
            if counterexample is not None:
                return counterexample, levels
            if levels == level - 1 and all(word in self.sul.transitions for word in words):
                levels = level
            words = [extension for word in words if word in self.sul.transitions
                     for extension in self._legal_extensions(word)]
        return None, levels

    def _explore(self, words, limit):
        """Explore words, as far as the limit allows, and return a counterexample among their extensions."""
        new = [word for word in dict.fromkeys(words) if word not in self.sul.transitions]
        new = new[:max(0, limit - len(self.sul.transitions))]
        self.sul.explore(new)
        return self._compare(new)

    def _compare(self, words):
        """Compare the outputs of the extensions of explored words by one input. Returns a counterexample."""
        if not words:
            return None
        entries = [(word, self._letters[letter], target)
                   for word in words for letter, target in self.sul.transitions[word].items()]
        return self._compare_transitions(np.array(entries, dtype=np.int64).reshape(-1, 3).T)

    def _compare_all(self):
        """Compare the outputs of all explored words, shortest first. Returns a counterexample."""
        for layer in self.sul.explored:
            counterexample = self._compare_transitions([np.frombuffer(column, dtype=np.int64) for column in layer])
            if counterexample is not None:
                return counterexample
        return None

    def _compare_transitions(self, transitions):
        words, letters, targets = transitions
        self.num_steps += len(words)
        states = self._table[self._reached[words], letters]
        is_bug = targets == self.sul.BUG
        [wrong] = np.nonzero(is_bug != self._accepting[states])
        if len(wrong):
            return self.sul.word(int(words[wrong[0]])) + (self.alphabet[letters[wrong[0]]],)
        targets = targets[~is_bug]
        size = targets.max(initial=0) + 1
        if size > len(self._reached):
            self._reached = np.concatenate([self._reached, np.zeros(max(size, len(self._reached)), dtype=np.int64)])
        self._reached[targets] = states[~is_bug]
        return None

    def _legal_extensions(self, word):
        return [target for target in self.sul.transitions[word].values() if target != self.sul.BUG]

    def _signature(self, word, lookahead):
        """Return a number for the outputs after all words of up to ``lookahead`` inputs, or ``None`` if unexplored."""
        if lookahead == 0:
            return 0
        if word not in self.sul.transitions:
            return None
        signatures = self._signatures[lookahead - 1]
        if word >= len(signatures):
            signatures.extend(itertools.repeat(-1, len(self.sul.lengths) - len(signatures)))
        if signatures[word] != -1:
            return signatures[word]
        outputs = []
        for letter, target in self.sul.transitions[word].items():
            output = self.sul.BUG if target == self.sul.BUG else self._signature(target, lookahead - 1)
            if output is None:
                return None
            outputs.append((letter, output))
        number = self._signature_numbers.setdefault((lookahead, tuple(outputs)), len(self._signature_numbers))
        signatures[word] = number
        return number


class RandomWMethodEqOracle(Oracle):
    """Search counterexamples around the states of the hypothesis.

    The oracle first tries the known traces. Then it extends, for every hypothesis state that is reached
    without unknown outputs, a shortest such access sequence by all subsequences of the bug trace, and
    finally by random walks.

    Every hypothesis is first compared with the known outputs of all words that were ever tested.
    """

    def __init__(self, alphabet, sul, traces, bug_trace=None, walks_per_state=25, walk_length=12):
        """
        Args:
            alphabet: The input symbols.
            sul: The system, with outputs ``True``, ``False`` and, if unknown, ``None``.
            traces: Known traces as pairs of a label (``+``, ``-`` or ``?``) and a word.
            bug_trace: A trace that leads to the bug; by default the first one labelled ``+``.
            walks_per_state: Number of random walks per access sequence, over all calls together.
            walk_length: Maximal length of a random walk.
        """
        super().__init__(alphabet, sul)
        self.traces = traces
        self.walks_per_state = walks_per_state
        self.walk_length = walk_length
        self.walks = {}  # Number of random walks done per access sequence.
        self.tested = {}  # The outputs per tested word, up to the first unknown output.
        if bug_trace is None:
            bug_trace = next(trace for label, trace in traces if label == "+")
        # Without duplicates, shortest first.
        self.bug_subsequences = list(dict.fromkeys(itertools.chain.from_iterable(
            itertools.combinations(bug_trace, length) for length in range(1, len(bug_trace) + 1))))

    def find_cex(self, hypothesis):
        """Return a word on which the hypothesis and the system differ, or ``None`` if none is found."""
        counterexamples = (self._compare(hypothesis, word, outputs) for word, outputs in self.tested.items())
        counterexample = min(filter(None, counterexamples), key=len, default=None)
        if counterexample is not None:
            return counterexample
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
            yield prefix + tuple(random.choice(self.alphabet) for _ in range(random.randint(1, self.walk_length)))

    def _check(self, hypothesis, word):
        """Test a word. Returns its shortest prefix with different known outputs, or ``None``."""
        self.num_queries += 1
        self.sul.pre()
        outputs = []
        for letter in word:
            output = self.sul.step(letter)
            self.num_steps += 1
            if output is None:
                break
            outputs.append(output)
        self.sul.post()
        known_word = word[:len(outputs)]
        self.tested[known_word] = outputs
        return self._compare(hypothesis, known_word, outputs)

    @staticmethod
    def _compare(hypothesis, word, outputs):
        """Return the shortest prefix of the word on which the hypothesis has another output, or ``None``."""
        state = hypothesis.initial_state
        for length, (letter, output) in enumerate(zip(word, outputs, strict=True), 1):
            state = state.transitions[letter]
            if output != state.is_accepting:
                return word[:length]
        return None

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
