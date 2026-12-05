"""Exact behaviour of the m-th repeat rule when rollouts are i.i.d. draws from answer distribution p.

Poissonization turns the stopping problem into a race between independent Poisson processes,
one per answer. Every quantity below is an integral of the form

    integral_0^inf  e^{-t}  poly(t)  dt  =  sum_k  coef_k * k!

so it is computed exactly from polynomial coefficients -- no quadrature, no simulation.

    expected_cost(p, m)       E[T_m], the expected number of rollouts
    tail(p, m, k)             P(T_m > k)
    output_law(p, m)          probability that each answer is the one returned
    cost_bound(p)             E[T_2] <= 2 / sqrt(sum_i p_i^2), the collision bound

`no_answer` is the probability that a rollout produces no answer at all: those draws cost
budget but never take part in the race, which scales the cost by 1 / (1 - no_answer).
"""
from __future__ import annotations

import math

import numpy as np


def _exp_trunc(x: float, m: int) -> np.ndarray:
    """Coefficients (in t) of E_{m-1}(x t) = sum_{j<m} (x t)^j / j!."""
    return np.array([x ** j / math.factorial(j) for j in range(m)])


def _poly(ps, m):
    out = np.array([1.0])
    for x in ps:
        out = np.convolve(out, _exp_trunc(x, m))
    return out


def _laplace(coef) -> float:
    """integral_0^inf e^{-t} sum_k coef_k t^k dt."""
    return float(sum(c * math.factorial(k) for k, c in enumerate(coef)))


def _normalise(p):
    p = np.asarray(p, float)
    return p / p.sum()


def expected_cost(p, m: int = 2, no_answer: float = 0.0) -> float:
    """E[T_m]: expected rollouts until some answer has appeared m times."""
    if not 0 <= no_answer < 1:
        raise ValueError("no_answer must be in [0, 1)")
    return _laplace(_poly(_normalise(p), m)) / (1 - no_answer)


def tail(p, m: int, k: int) -> float:
    """P(T_m > k) among answered draws: k! [t^k] prod_i E_{m-1}(p_i t)."""
    c = _poly(_normalise(p), m)
    return math.factorial(k) * (c[k] if k < len(c) else 0.0)


def output_law(p, m: int = 2) -> np.ndarray:
    """P(the rule returns answer i), for every i.

    Answer i wins at time t if its m-th arrival is at t and no other answer has m arrivals yet:
    density  p_i^m t^{m-1} / (m-1)!  times  prod_{j != i} E_{m-1}(p_j t).
    """
    p = _normalise(p)
    law = np.empty(len(p))
    for i, pi in enumerate(p):
        lead = np.zeros(m)
        lead[m - 1] = pi ** m / math.factorial(m - 1)
        law[i] = _laplace(np.convolve(lead, _poly(np.delete(p, i), m)))
    return law


def cost_bound(p) -> float:
    """E[T_2] <= 2 / sqrt(collision probability). Tight when the distribution is peaked."""
    p = _normalise(p)
    return 2.0 / math.sqrt(float(np.sum(p ** 2)))
