"""Reference rules behave as specified."""
import pytest

from f2r import decide
from f2r.decide import Votes


def test_m_repeat_family():
    assert decide.f2r(["a", "b", "a", "b"]) == ("a", 3)
    assert decide.f2r([None, "a", None, "a"]) == ("a", 4)       # a no-answer costs a draw, never repeats
    assert decide.f2r(["a", "b", "c"]) == ("a", 3)              # nothing repeats: plurality, earliest wins
    assert decide.m_repeat(["a", "b", "b", "a", "a"], 3) == ("a", 5)
    assert decide.m_repeat(["a"] * 5, 1) == ("a", 1)


def test_votes_ties_go_to_whoever_got_there_first():
    v = Votes(["a", "b", "b", "a"])
    assert v.leader() == ("b", 2)                               # b reached 2 votes before a did


def test_baselines():
    assert decide.majority(["a", "b", "b"]) == ("b", 3)
    assert decide.esc(["a", "b", "c", "c"], 2) == ("c", 4)
    assert decide.esc(["a", "c", "c", "b"], 2)[1] == 4          # c,c straddles a window boundary
    assert decide.adaptive_consistency(["a", "a", "a"], 0.9) == ("a", 3)   # 0.875 after two, 0.9375 after three
    assert decide.adaptive_consistency(["a", "b"], 0.4) == ("a", 2)   # below 1/2 a tie is enough


def test_mechanism_ladder():
    seq = ["a", "b", "a", "b", "b"]
    assert decide.f2r(seq)[1] == 3                              # any pair
    assert decide.consecutive(seq)[1] == 5                      # adjacent pair
    assert decide.esc(seq, 2)[1] == 5                           # aligned pair: (b, b) is not aligned
    assert decide.afsc(seq)[1] == 5                             # first two disagree: full budget
    assert decide.consecutive(["a", None, "a"])[1] == 3         # a no-answer breaks the chain


def test_p_leader():
    assert decide.p_leader(1, 1) == pytest.approx(0.5)
    assert decide.p_leader(3, 1) == pytest.approx(0.875)        # P(Beta(3,1) > 1/2) = 1 - 1/8


def test_cisc_weights_by_confidence():
    keys = ["a", "b", "b"]
    assert decide.cisc(keys, [0.9, 0.1, 0.1], temperature=0.1) == ("a", 3)
    assert decide.cisc(keys, [0.5, 0.5, 0.5], temperature=0.1) == ("b", 3)


def test_dsc_gives_easy_tail_one_sample():
    draws = {str(i): ["x"] * 8 for i in range(10)}              # every question unanimous
    rank = {str(i): i / 10 for i in range(10)}
    out = decide.dsc(draws, rank, presample=2, judge_window=3, threshold=0.6)
    hardest_first = sorted(draws, key=lambda q: -rank[q])
    assert all(out[q][1] >= 2 for q in hardest_first[:3])       # pre-sampled until the window closes
    assert all(out[q][1] == 1 for q in hardest_first[3:])       # the rest: one sample
