"""Exact formulas against reference values and against simulation."""
import numpy as np
import pytest

from f2r import theory

P = [0.5, 0.3, 0.2]


@pytest.mark.parametrize("m,cost,mode", [(1, 1.0, 0.5), (2, 2.8, 0.59), (3, 4.7766, 0.6530), (5, 8.8745, 0.7397)])
def test_reference_values(m, cost, mode):
    assert theory.expected_cost(P, m) == pytest.approx(cost, abs=5e-5)
    assert theory.output_law(P, m)[0] == pytest.approx(mode, abs=5e-5)
    assert theory.output_law(P, m).sum() == pytest.approx(1.0)


def test_against_simulation():
    rng = np.random.default_rng(0)
    for m in (2, 4):
        T, wins = [], np.zeros(3)
        for _ in range(40_000):
            c, t = np.zeros(3), 0
            while True:
                t += 1
                d = rng.choice(3, p=P)
                c[d] += 1
                if c[d] == m:
                    break
            T.append(t)
            wins[d] += 1
        assert np.mean(T) == pytest.approx(theory.expected_cost(P, m), rel=0.02)
        assert wins / wins.sum() == pytest.approx(theory.output_law(P, m), abs=0.01)
        assert np.mean(np.array(T) > 3) == pytest.approx(theory.tail(P, m, 3), abs=0.01)


def test_no_answer_scales_cost():
    assert theory.expected_cost(P, 2, no_answer=0.5) == pytest.approx(2 * 2.8)


def test_collision_bound_holds():
    rng = np.random.default_rng(1)
    for _ in range(300):
        p = rng.dirichlet(np.ones(rng.integers(1, 12)) * rng.choice([0.1, 1.0, 10.0]))
        assert theory.expected_cost(p, 2) <= theory.cost_bound(p) + 1e-9
