"""The RERS systems as three-valued teachers."""

import subprocess
from array import array
from pathlib import Path

from aalpy.base import SUL

SYSTEMS = Path("rers2019/IndReachabilityRers2019")
PROGRAMS = Path(__file__).parent  # Directory of the compiled Java programs.


class TransitionSystem(SUL):
    """A deterministic system in which a word is accepted if it leads to a bug, and unknown if it is illegal.

    States are numbers and 0 is the initial state. Words are not followed beyond the first bug or illegal
    input: all their extensions are unknown. Outputs are ``True``, ``False`` or, if unknown, ``None``.
    """

    BUG = -1

    def __init__(self, alphabet):
        super().__init__()
        self.alphabet = alphabet
        self.transitions = {}  # Per explored state, the target of each legal input.
        self.state = 0

    def compute_successors(self, states):
        """Return for each of the states a dictionary from the legal inputs to their target, which may be ``BUG``."""
        raise NotImplementedError

    def explore(self, states, limit=None):
        """Compute the transitions from several states at once, which is faster than one by one.

        Stops when ``limit`` states are explored in total. Returns the newly explored states.
        """
        states = [state for state in dict.fromkeys(states) if state not in self.transitions]
        if limit is not None:
            states = states[:max(0, limit - len(self.transitions))]
        if states:
            self.transitions.update(zip(states, self.compute_successors(states), strict=True))
        return states

    def successors(self, state):
        if state not in self.transitions:
            self.explore([state])
        return self.transitions[state]

    def query(self, word):
        """Return the output of the complete word, instead of one output per symbol."""
        return super().query(word)[-1] if word else False

    def pre(self):
        self.state = 0

    def post(self):
        pass

    def step(self, letter):
        if self.state is None or self.state == self.BUG:
            self.state = None
        else:
            self.state = self.successors(self.state).get(letter)
        return None if self.state is None else self.state == self.BUG


class WordSystem(TransitionSystem):
    """A system that can only be restarted and given inputs, so that its states are not known.

    The numbers of the states stand for words instead: 0 is the empty word, and every other word that is legal and
    does not reach the bug gets the next number, even if it leads to the same state as another one. Exploring a word
    tests each of its extensions by one input, and each test restarts the system.

    Attributes:
        letters: The number per input.
        lengths: The length per word.
        explored: Per length, three arrays with the previous word, the number of the last input and the resulting
            word, or ``BUG``, for all legal extensions of explored words of this length.
        resets: Number of times that the system was started.
        steps: Number of inputs that it was given.
    """

    def __init__(self, *arguments):
        super().__init__(*arguments)
        self.letters = {letter: number for number, letter in enumerate(self.alphabet)}
        # There can be millions of words, so their properties are stored in arrays.
        self.lengths = array("q", [0])
        self._previous = array("q", [0])
        self._last_letters = array("q", [0])
        self.explored = []
        self.resets = 0
        self.steps = 0

    def explore(self, states, limit=None):
        words = super().explore(states, limit)
        for word in words:
            length = self.lengths[word]
            self.resets += len(self.alphabet)
            self.steps += len(self.alphabet) * (length + 1)
            if length == len(self.explored):
                self.explored.append((array("q"), array("q"), array("q")))
            words_of_length, letters, targets = self.explored[length]
            for letter, target in self.transitions[word].items():
                words_of_length.append(word)
                letters.append(self.letters[letter])
                targets.append(target)
                if target != self.BUG:
                    assert target == len(self.lengths)
                    self.lengths.append(length + 1)
                    self._previous.append(word)
                    self._last_letters.append(self.letters[letter])
        return words

    def word(self, number):
        letters = []
        while number:
            letters.append(self.alphabet[self._last_letters[number]])
            number = self._previous[number]
        return tuple(reversed(letters))


class RersSystem(TransitionSystem):
    """A RERS benchmark, run by one Java process. Use it as a context manager to stop that process."""

    PROGRAM = "Explorer"

    def __init__(self, benchmark, alphabet):
        super().__init__(alphabet)
        [directory] = SYSTEMS.glob(f"*/{benchmark}")
        self._process = subprocess.Popen(
            ["java", "-cp", f"{directory}:{PROGRAMS}", self.PROGRAM, f"{benchmark}_Reach", ",".join(alphabet)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def compute_successors(self, states):
        try:
            self._process.stdin.write(" ".join(map(str, states)) + "\n")
            self._process.stdin.flush()
            return [self._read_successors() for _ in states]
        except BaseException:
            # After an interruption, the remaining answers would be taken for those to the next request.
            self.close()
            raise

    def _read_successors(self):
        line = self._process.stdout.readline()
        if not line:
            raise RuntimeError("The Java process of the RERS system stopped")
        pairs = (entry.split(":") for entry in line.split())
        return {self.alphabet[int(letter)]: int(target) for letter, target in pairs}

    def close(self):
        self._process.kill()
        self._process.communicate()

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.close()


class BlackBoxRersSystem(WordSystem, RersSystem):
    """A RERS benchmark of which only the outputs are used."""

    PROGRAM = "Replayer"
