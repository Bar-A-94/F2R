"""The vectorised evaluator agrees exactly with the reference rules in `decide`."""
import random

import numpy as np
import pytest

from f2r import decide
from f2r.evaluate import (AC_THRESHOLDS, ESC_W, MS, aggregate, bootstrap_gap, evaluate,
                          frontier, orderings, simulate)


def orders_of(keys, perms, seed):
    """The orderings simulate() draws internally."""
    return [[keys[j] for j in row] for row in orderings(np.random.default_rng(seed), perms, len(keys))]


def random_pool(rnd, n=None):
    """A pool with at least two answered rollouts (evaluate() drops the rest)."""
    n = n or rnd.choice([6, 16, 64])
    while True:
        alphabet = [str(i) for i in range(rnd.randint(1, 7))] + [None]
        keys = [rnd.choice(alphabet) for _ in range(n)]
        if sum(k is not None for k in keys) >= 2:
            return keys, [float(k == "0") for k in keys]


RULES = ([(f"m{m}", lambda o, m=m: decide.m_repeat(o, m)) for m in MS]
         + [(f"esc{w}", lambda o, w=w: decide.esc(o, w)) for w in ESC_W]
         + [(f"ac{t}", lambda o, t=t: decide.adaptive_consistency(o, t)) for t in AC_THRESHOLDS]
         + [("consecutive", decide.consecutive), ("afsc", decide.afsc)])


@pytest.mark.parametrize("trial", range(40))
def test_cost_matches_reference(trial):
    rnd = random.Random(trial)
    keys, corr = random_pool(rnd)
    sim, orders = simulate(keys, corr, perms=40, seed=trial), orders_of(keys, 40, trial)
    for arm, rule in RULES:
        ref = np.mean([rule(o)[1] for o in orders])
        assert sim[arm][1] == pytest.approx(ref, abs=1e-12), arm


@pytest.mark.parametrize("trial", range(40))
def test_accuracy_matches_reference_when_rule_stops(trial):
    """Whenever every ordering stops, there is no plurality tie-break and accuracy must match."""
    rnd = random.Random(1000 + trial)
    keys, corr = random_pool(rnd)
    sim, orders = simulate(keys, corr, perms=40, seed=trial), orders_of(keys, 40, trial)
    for arm, rule in RULES:
        res = [rule(o) for o in orders]
        if all(n < len(keys) for _, n in res):
            ref = np.mean([float(a == "0") for a, _ in res])
            assert sim[arm][0] == pytest.approx(ref, abs=1e-12), arm


def test_majority_curve_and_tie_expectation():
    keys, corr = ["a", "b", "a", "b"], [1.0, 0.0, 1.0, 0.0]
    sim = simulate(keys, corr, perms=200, seed=0)
    assert sim["maj"][-1] == pytest.approx(0.5)          # a full tie is scored at its expectation
    assert sim["pass1"] == (0.5, 1.0)


def test_cisc_matches_reference():
    rnd = random.Random(7)
    for trial in range(20):
        keys, corr = random_pool(rnd, 16)
        conf = [rnd.random() for _ in keys]               # continuous: no exact weight ties
        sim = simulate(keys, corr, conf, perms=30, seed=trial, cisc_temperature=0.1)
        rng = np.random.default_rng(trial)
        orderings(rng, 30, len(keys))                     # simulate() draws the main orders first
        perm = orderings(rng, 30, len(keys))
        for k in (1, 3, 8, 16):
            ref = np.mean([float(decide.cisc([keys[j] for j in p[:k]], [conf[j] for j in p[:k]], 0.1)[0] == "0")
                           for p in perm])
            assert sim["cisc"][k - 1] == pytest.approx(ref, abs=1e-12), (trial, k)


def test_mechanism_ladder_is_ordered():
    """F2R <= adjacent pair <= aligned pair in cost: forced by the definitions."""
    rnd = random.Random(3)
    for _ in range(30):
        keys, corr = random_pool(rnd, 64)
        s = simulate(keys, corr, perms=50, seed=1)
        assert s["m2"][1] <= s["consecutive"][1] + 1e-9 <= s["esc2"][1] + 2e-9


def test_evaluate_aggregates_per_cell_and_drops_unanswerable():
    cells = {"A/x": {"1": (["a", "a", "b"], [1, 1, 0]), "2": ([None, None, "a"], [0, 0, 1])},
             "B/y": {"1": (["c", "d", "c"], [1, 0, 1])}}
    recs = evaluate(cells, perms=20)
    assert {(r["cell"], r["qid"]) for r in recs} == {("A/x", "1"), ("B/y", "1")}  # <2 answers dropped
    agg = aggregate(recs)
    assert agg["pass1"][0] == pytest.approx(100 * (2 / 3 + 2 / 3) / 2)
    pt, lo, hi = bootstrap_gap(recs, unit="cell", B=200)
    assert lo <= pt <= hi


def test_frontier_never_exceeds_budget():
    pts = [(70.0, 2.0), (80.0, 5.0), (85.0, 9.0)]                  # (accuracy, cost)
    assert frontier(pts, 4.9) == 70.0
    assert frontier(pts, 5.0) == 80.0
    assert np.isnan(frontier(pts, 1.0))


def test_token_cost_matches_reference():
    rnd = random.Random(11)
    for trial in range(10):
        keys, corr = random_pool(rnd, 16)
        tok = [rnd.randint(100, 5000) for _ in keys]
        sim = simulate(keys, corr, perms=30, seed=trial, tokens=tok)
        perms = orderings(np.random.default_rng(trial), 30, len(keys))
        for arm, rule in RULES:
            ref = np.mean([sum(tok[j] for j in p[:rule([keys[j] for j in p])[1]]) for p in perms])
            assert sim[arm][2] == pytest.approx(ref), arm
        assert sim["m2"][:2] == simulate(keys, corr, perms=30, seed=trial)["m2"]    # tokens change nothing else
