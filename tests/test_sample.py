import pytest
from aalpy.automata import Dfa, DfaState

from lsharp_square import Sample


def write(tmp_path, text):
    path = tmp_path / "sample.beta"
    path.write_text(text)
    return path


def test_words_and_empty_word(tmp_path):
    sample = Sample.from_file(write(tmp_path, ",-\n0,+\n01, +\n\n"))
    assert sample.words == {(): False, ("0",): True, ("0", "1"): True}
    assert sample.alphabet == ["0", "1"]


def test_wildcards(tmp_path):
    sample = Sample.from_file(write(tmp_path, "X1X,+\n"))
    assert sample.words == {(a, "1", b): True for a in "01" for b in "01"}


def test_separated_symbols(tmp_path):
    sample = Sample.from_file(write(tmp_path, "open;close,+\nclose,-\n"))
    assert sample.words == {("open", "close"): True, ("close",): False}
    assert sample.alphabet == ["open", "close"]


def test_rejects_invalid_files(tmp_path):
    with pytest.raises(ValueError, match="sample.beta:2"):
        Sample.from_file(write(tmp_path, "0,+\n01\n"))
    with pytest.raises(ValueError, match="both accepted and rejected"):
        Sample.from_file(write(tmp_path, "X,+\n1,-\n"))


def test_membership():
    sample = Sample([("a", True), ("ab", False)])
    assert sample.membership(("a",)) is True
    assert sample.membership(("a", "b")) is False
    assert sample.membership(("b",)) is None


def test_find_counterexample():
    state = DfaState("s0", True)
    state.transitions = {"a": state, "b": state}
    sample = Sample([("a", True), ("ab", False), ("b", False)])
    assert sample.find_counterexample(Dfa(state, [state])) == ("a", "b")
    assert sample.tested_symbols == 3
    assert Sample([("ab", True)]).find_counterexample(Dfa(state, [state])) is None
