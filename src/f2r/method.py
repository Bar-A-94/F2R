"""First-to-Repeat sampling, run for real: generate only until some answer appears m times.

Sampling one rollout at a time is the definition, but it leaves the GPU idle. Instead, each round
draws  m - (votes for the current leader)  rollouts for every unfinished question. No answer can
reach m before the LAST draw of that batch, so the answer, the stop point and the rollout count
are identical to one-at-a-time sampling and nothing is generated past the stop. All unfinished
questions share each round, so the GPU sees one large batch.

    m = 2:  round 1 draws 2 per question; any question still open draws 1 per round after that.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from . import compare
from .data import Question
from .decide import Votes
from .generate import sample
from .sampling import Sampler


@dataclass
class Result:
    qid: str
    answer: str | None
    score: float           # 0/1, or the benchmark's soft metric (VQA, ANLS)
    rollouts: int          # rollouts generated for this question (= the stopping time)
    repeated: bool         # False: hit max_rollouts and fell back to plurality
    tokens: int
    trace: list[dict] = field(default_factory=list)


def run(sampler: Sampler, questions: list[Question], m: int = 2, max_rollouts: int = 64,
        seed: int = 0, repair: int = 0, log=print) -> list[Result]:
    """F2R (m = 2) or the m-th repeat rule on every question. `repair` as in
    generate.sample."""
    votes = {q.qid: Votes() for q in questions}
    keyer = {q.qid: compare.keyer(q) for q in questions}
    raw = {q.qid: {} for q in questions}            # key -> first surface form seen
    trace = {q.qid: [] for q in questions}
    open_ = questions
    for rnd in itertools.count(1):
        need = {q.qid: min(m - votes[q.qid].leader()[1], max_rollouts - votes[q.qid].n) for q in open_}
        open_ = [q for q in open_ if need[q.qid] > 0]
        if not open_:
            break
        jobs = [(q, votes[q.qid].n + j) for q in open_ for j in range(need[q.qid])]
        outs = sample(sampler, jobs, seed, repair)
        for (q, i), o in sorted(zip(jobs, outs), key=lambda x: x[0][1]):            # draw order
            a = compare.extract(o.text, q.kind)
            k = keyer[q.qid](a)
            votes[q.qid].add(k)
            raw[q.qid].setdefault(k, a)
            trace[q.qid].append({"rollout": i, "answer": a, "tokens": o.tokens,
                                 "finish_reason": o.finish_reason, "text": o.text})
        log(f"  round {rnd}: {len(jobs)} rollouts")

    results = []
    for q in questions:
        k, c = votes[q.qid].leader()
        a = raw[q.qid].get(k)
        results.append(Result(q.qid, a, compare.score(a, q), votes[q.qid].n, c >= m,
                              sum(t["tokens"] or 0 for t in trace[q.qid]), trace[q.qid]))
    return results


def solve(sampler: Sampler, problem: str, m: int = 2, max_rollouts: int = 64, kind: str = "math"):
    """One question, no reference answer -> (answer, rollouts used)."""
    r = run(sampler, [Question("q", problem, "", kind)], m, max_rollouts, log=lambda *_: None)[0]
    return r.answer, r.rollouts
