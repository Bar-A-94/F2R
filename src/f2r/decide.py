"""Decision rules: given answers in sampling order, when to stop and what to return.

Every rule takes a list of answer keys (None = the rollout produced no answer) and returns
`(answer, draws_used)`. A None always costs a draw and never counts as agreement: a truncated
rollout spends real compute and contributes nothing.

    rule                         stops when                                   source
    ---------------------------  -------------------------------------------  -----------------
    m_repeat(keys, m)            some answer has appeared m times             this work; F2R = m=2
    majority(keys)               never (fixed budget)                         self-consistency
    esc(keys, w)                 an aligned window of w draws agrees          ESC
    adaptive_consistency(k, C)   P(leader is the true mode) > C (Beta)        Adaptive-Consistency
    cisc(keys, conf, T)          never; votes weighted by exp(conf / T)       CISC
    dsc(...)                     per-question budget from a difficulty rank   DSC (cell-level)

  Ablation -- how much of the history a rule may inspect (the paper's mechanism ladder):
    afsc(keys)                   draws 1 and 2 agree, else the full budget
    consecutive(keys)            any ADJACENT pair agrees
    esc(keys, 2)                 an ALIGNED pair agrees: (1,2), (3,4), ...
    m_repeat(keys, 2)            ANY pair agrees
  F2R <= consecutive <= aligned in cost is forced by the definitions.

These are the readable reference implementations. `evaluate.py` scores them over thousands of
orderings with vectorized equivalents, and the tests check that the two agree exactly.
"""
from __future__ import annotations

import math
import statistics
from collections import Counter
from functools import lru_cache

Key = str | None


class Votes:
    """Running tally. The leader is the answer with the most votes; ties go to whichever answer
    reached that count first, so every rule is deterministic."""

    def __init__(self, keys: list[Key] = ()) -> None:
        self.n = 0
        self.counts: Counter = Counter()
        self._reached: dict = {}
        for k in keys:
            self.add(k)

    def add(self, k: Key) -> None:
        self.n += 1
        if k is not None:
            self.counts[k] += 1
            self._reached[k] = self.n

    def leader(self) -> tuple[Key, int]:
        if not self.counts:
            return None, 0
        k = max(self.counts, key=lambda x: (self.counts[x], -self._reached[x]))
        return k, self.counts[k]

    def ac_stat(self) -> float:
        """Adaptive-Consistency's statistic: P(leader is the mode) under a Beta posterior."""
        if not self.counts:
            return 0.0
        top = sorted(self.counts.values(), reverse=True) + [0]
        return p_leader(top[0] + 1, top[1] + 1)


# ---------------------------------------------------------------- the m-th repeat family

def m_repeat(keys: list[Key], m: int = 2) -> tuple[Key, int]:
    v = Votes()
    for k in keys:
        v.add(k)
        if k is not None and v.counts[k] >= m:
            return k, v.n
    return majority(keys)


def f2r(keys: list[Key]) -> tuple[Key, int]:
    """First-to-Repeat: stop at the first answer seen twice."""
    return m_repeat(keys, 2)


# ---------------------------------------------------------------- baselines

def majority(keys: list[Key]) -> tuple[Key, int]:
    """Plurality over every draw. Also the fallback of every rule that never stops."""
    return Votes(keys).leader()[0], len(keys)


def esc(keys: list[Key], w: int) -> tuple[Key, int]:
    """Early-Stopping Self-Consistency: windows (1..w), (w+1..2w), ...; stop at the first window
    whose w answers are identical."""
    for s in range(0, len(keys) - w + 1, w):
        win = keys[s:s + w]
        if win[0] is not None and all(k == win[0] for k in win):
            return win[0], s + w
    return majority(keys)


@lru_cache(maxsize=None)
def p_leader(a: int, b: int) -> float:
    """P(p > 1/2) for p ~ Beta(a, b): the Adaptive-Consistency stopping statistic, with
    a = leader votes + 1 and b = runner-up votes + 1."""
    n = a + b - 1
    tail, c = 0.0, 1.0
    for j in range(n + 1):
        if j >= a:
            tail += c
        c = c * (n - j) / (j + 1)
    return 1.0 - tail / 2.0 ** n


def adaptive_consistency(keys: list[Key], threshold: float) -> tuple[Key, int]:
    """Adaptive-Consistency (Beta criterion): after each draw from the second on, stop once the
    leader is the true mode with posterior probability above `threshold`."""
    v = Votes()
    for k in keys:
        v.add(k)
        if v.n >= 2 and v.ac_stat() > threshold:
            return v.leader()[0], v.n
    return majority(keys)


def cisc(keys: list[Key], confidence: list[float], temperature: float) -> tuple[Key, int]:
    """Confidence-Improves-Self-Consistency: each vote weighted by exp(confidence / T).
    (Softmax normalisation cancels in the argmax, so only the exponent matters.)"""
    w: Counter = Counter()
    for k, c in zip(keys, confidence):
        if k is not None:
            w[k] += math.exp(c / temperature)
    return (max(w, key=w.get) if w else None), len(keys)


# ---------------------------------------------------------------- ablation: which pairs count

def consecutive(keys: list[Key]) -> tuple[Key, int]:
    """Stop when two ADJACENT draws agree. A no-answer breaks the chain."""
    prev = None
    for i, k in enumerate(keys, 1):
        if k is not None and k == prev:
            return k, i
        prev = k
    return majority(keys)


def afsc(keys: list[Key]) -> tuple[Key, int]:
    """Only draws 1 and 2 are inspected: stop if they agree, otherwise pay the full budget."""
    if len(keys) >= 2 and keys[0] is not None and keys[0] == keys[1]:
        return keys[0], 2
    return majority(keys)


# ---------------------------------------------------------------- DSC (cell-level)

def dsc(draws: dict, rank: dict, presample: int = 4, judge_window: int = 32,
        threshold: float = 0.95, extend: int = 4, cap: int = 40, neighbours: int = 16) -> dict:
    """Difficulty-Adaptive Self-Consistency over a whole benchmark (it is not per-question).

    draws: qid -> answer keys in sampling order.  rank: qid -> difficulty (higher = harder).
    Questions are visited hardest first. Each is pre-sampled `presample` times; once the last
    `judge_window` pre-samples were all unanimous, every remaining (easier) question gets one
    sample. Otherwise the budget starts at the mean of the `neighbours` previous questions and
    grows by `extend` until the ASC criterion holds or `cap` is reached.

    -> qid -> (keys used, draws used). Score the keys with plurality.
    """
    med = statistics.median(rank.get(q, 0.5) for q in draws)    # unranked questions sit mid-pack
    order = sorted(draws, key=lambda q: -rank.get(q, med))
    out, streak = {}, 0
    for i, q in enumerate(order):
        pre = {k for k in draws[q][:presample] if k is not None}
        streak = streak + 1 if len(pre) <= 1 else 0
        if i > neighbours:
            start = round(sum(out[order[j]][1] for j in range(i - neighbours, i)) / neighbours)
        else:
            start = presample
        n = max(presample, min(start, cap))
        limit = min(cap, len(draws[q]))
        while Votes(draws[q][:n]).ac_stat() <= threshold and n < limit:
            n = min(n + extend, limit)
        out[q] = (draws[q][:n], n)
        if streak >= judge_window:
            for rest in order[i + 1:]:
                out[rest] = (draws[rest][:1], 1)
            break
    return out
