"""Teachers backed by a finite set of labelled words."""

from __future__ import annotations

import itertools
import os
from collections.abc import Hashable, Iterable, Sequence

from aalpy.automata import Dfa

from lsharp_square.learner import Word

_WILDCARD = "X"
_WILDCARD_SYMBOLS = ("0", "1")


class Sample:
    """A finite set of labelled words that answers membership and equivalence queries.

    Attributes:
        words: Whether each word is accepted. All other words are unknown.
        alphabet: The input symbols; by default those in ``words``, in order of appearance.
        tested_symbols: Number of symbols read by :meth:`find_counterexample` so far.
    """

    def __init__(self, words: Iterable[tuple[Sequence[Hashable], bool]],
                 alphabet: Sequence[Hashable] | None = None) -> None:
        self.words: dict[Word, bool] = {}
        for symbols, accepted in words:
            word = tuple(symbols)
            if self.words.setdefault(word, accepted) != accepted:
                raise ValueError(f"The sample contains {word} as both accepted and rejected")
        self.alphabet = list(alphabet if alphabet is not None
                             else dict.fromkeys(itertools.chain.from_iterable(self.words)))
        self.tested_symbols = 0

    @classmethod
    def from_file(cls, path: str | os.PathLike[str]) -> Sample:
        """Read a sample with one ``word,label`` per line, where the label ``+`` means accepted.

        A word is a string over ``0``, ``1`` and the wildcard ``X`` for either of them, or a
        sequence of symbols separated by semicolons.
        """
        words = []
        with open(path) as file:
            for number, line in enumerate(file, 1):
                if not line.strip():
                    continue
                text, separator, label = line.strip().rpartition(",")
                if not separator:
                    raise ValueError(f"{os.fspath(path)}:{number}: expected 'word,label'")
                words.extend((word, label.strip() == "+") for word in _expand(text))
        return cls(words)

    def __len__(self) -> int:
        return len(self.words)

    def membership(self, word: Word) -> bool | None:
        """Return whether a word is accepted, or ``None`` if it is not in the sample."""
        return self.words.get(word)

    def find_counterexample(self, dfa: Dfa) -> Word | None:
        """Return the first word that the DFA labels differently, or ``None`` if it agrees with all."""
        for word, accepted in self.words.items():
            self.tested_symbols += len(word)
            state = dfa.initial_state
            for symbol in word:
                state = state.transitions[symbol]
            if state.is_accepting != accepted:
                return word
        return None


def _expand(text: str) -> Iterable[Word]:
    if set(text) <= {*_WILDCARD_SYMBOLS, _WILDCARD}:
        return itertools.product(*(_WILDCARD_SYMBOLS if symbol == _WILDCARD else symbol for symbol in text))
    return [tuple(text.split(";"))]
