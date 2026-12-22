from collections.abc import Callable, Sequence

class Hypothesis:
    @property
    def transitions(self) -> list[list[int]]:
        """Target state per state and letter."""
    @property
    def accepting(self) -> list[bool]: ...

class Learner:
    """The L#-square learner over the letters ``0 .. alphabet_size - 1``."""

    def __init__(self, alphabet_size: int, membership: Callable[[list[int]], bool | None],
                 assume_prefix_closed: bool = True, single_accepting_sink: bool = False) -> None: ...
    def build_hypothesis(self) -> Hypothesis:
        """Return a smallest DFA consistent with all observations; state 0 is initial."""
    def add_counterexample(self, word: Sequence[int]) -> None:
        """Query a word that the last hypothesis gets wrong.

        Raises ``ValueError`` if its output is unknown or was observed before.
        """
    @property
    def rounds(self) -> int: ...
    @property
    def membership_queries(self) -> int: ...
    @property
    def membership_symbols(self) -> int: ...
    @property
    def solver_seconds(self) -> float: ...
    @property
    def nodes(self) -> int: ...
    @property
    def informative_nodes(self) -> int: ...
