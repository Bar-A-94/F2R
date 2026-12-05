"""The batched online method stops exactly where one-at-a-time sampling would, and overshoots nothing."""
import random
from collections import Counter

from conftest import quiet
from f2r import decide
from f2r.data import Question
from f2r.method import run, solve


def questions(scripts):
    return [Question(q, f"Q{q}: what?", "1", "math") for q in scripts]


def test_matches_sequential_with_zero_overshoot(scripted):
    rnd = random.Random(0)
    for m in (1, 2, 3, 5):
        scripts = {str(i): [rnd.choice(["1", "2", "3", "4", None]) for _ in range(64)] for i in range(50)}
        s = scripted(scripts)
        res = {r.qid: r for r in run(s, questions(scripts), m=m, max_rollouts=64, log=quiet)}
        for q, seq in scripts.items():
            ans, n = decide.m_repeat(seq, m)
            assert res[q].rollouts == n == s.used[q]                       # nothing drawn past the stop
            assert res[q].answer == ans
            assert res[q].score == float(ans == "1")
            assert res[q].repeated == (max(Counter(k for k in seq[:n] if k).values(), default=0) >= m)


def test_rounds_are_batched(scripted):
    scripts = {str(i): ["1", "2", "3", "1"] for i in range(10)}
    s = scripted(scripts)
    run(s, questions(scripts), m=2, log=quiet)
    assert s.calls == [20, 10, 10]                                         # 2 each, then 1 each per round


def test_budget_fallback(scripted):
    scripts = {"0": ["1", "2", "3", "4"]}
    r = run(scripted(scripts), questions(scripts), m=2, max_rollouts=4, log=quiet)[0]
    assert (r.rollouts, r.repeated, r.answer) == (4, False, "1")


def test_solve(scripted):
    s = scripted({"q": ["7", "8", "7"]})
    assert solve(s, "anything") == ("7", 3)


def test_repair_continues_capped_rollouts(scripted):
    scripts = {"0": [("cut", "7"), "8", "7"]}
    r = run(scripted(scripts), questions(scripts), m=2, repair=100, log=quiet)[0]
    assert (r.answer, r.rollouts, r.tokens) == ("7", 3, 15 + 10 + 10)
    s = scripted(scripts)
    r = run(s, questions(scripts), m=2, max_rollouts=3, log=quiet)[0]      # no repair: the cut is lost
    assert (r.answer, r.repeated, s.used["0"]) == ("8", False, 3)       # plurality of 8, 7


def test_equivalent_forms_do_not_repeat(scripted):
    scripts = {"0": ["1/2", "3", "0.5"]}
    assert run(scripted(scripts), questions(scripts), max_rollouts=3, log=quiet)[0].repeated is False
