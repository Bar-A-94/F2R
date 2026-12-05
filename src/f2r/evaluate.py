"""Offline evaluation: score every rule in `decide` on pools of pre-generated rollouts.

Each question's pool is re-ordered at random many times (default 400) and every rule is run on
every ordering, so all methods are compared on exactly the same samples. Conventions follow the
paper:

  * questions with fewer than two answered rollouts are dropped -- they can never repeat;
  * scores are averaged within each model x benchmark cell, then across cells;
  * "majority at F2R's budget" uses ONE budget per cell, k = ceil(mean F2R cost in that cell);
  * when a plurality is tied, a rule is credited with the tied answers' average accuracy (the
    expectation over a random tie-break), so results do not depend on tie-break luck;
  * config families (ESC windows, AC thresholds, DSC settings) are compared on their monotone
    frontier -- the best accuracy reachable at any cost <= the budget.

The per-ordering logic here is vectorised; tests/test_evaluate.py checks it against the plain
reference rules in `decide` on random pools.
"""
from __future__ import annotations

import math
import zlib
from collections import defaultdict
from functools import lru_cache

import numpy as np

from . import decide

MS = tuple(range(2, 11))
ESC_W = (2, 3, 4, 5)
AC_THRESHOLDS = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98)
MAJ_K = (3, 4, 8, 16, 32, 64)
DSC_DEFAULT = dict(presample=4, judge_window=32, threshold=0.95)
DSC_GRID = [dict(presample=p, judge_window=j, threshold=c)
            for p in (1, 2, 4) for j in (2, 4, 8, 16, 32) for c in (0.5, 0.7, 0.9, 0.95)]


# ---------------------------------------------------------------- one question

class _Pool:
    """Integer-coded view of one question's rollouts, shared by every rule. Code K = no answer."""

    def __init__(self, keys, correct):
        uniq = sorted({k for k in keys if k is not None}, key=str)
        self.K = K = len(uniq)
        self.idx = {k: i for i, k in enumerate(uniq)} | {None: K}
        self.code = self.encode(keys)
        tot, cnt = np.zeros(K), np.zeros(K)
        for c, ok in zip(self.code, correct):
            if c < K:
                tot[c] += ok
                cnt[c] += 1
        self.kscore = np.append(tot / np.maximum(cnt, 1), 0.0)

    def encode(self, keys):
        return np.array([self.idx[k] for k in keys], dtype=int)

    def plurality(self, votes):
        """Expected accuracy of the plurality of each row of `votes` (rows, K), ties averaged.
        Votes may be weighted (CISC), hence isclose; on integer counts it is exact equality."""
        mx = votes.max(1, keepdims=True)
        tied = np.isclose(votes, mx) & (mx > 0)
        avg = (tied * self.kscore[:self.K]).sum(1) / np.maximum(tied.sum(1), 1)
        return np.where(mx[:, 0] > 0, avg, 0.0)


def orderings(rng, perms, n):
    """`perms` random orderings of n rollouts, as index arrays (perms, n)."""
    return np.argsort(rng.random((perms, n)), axis=1)


def _first(hit):
    """Index of the first True per row, and whether there was one."""
    any_ = hit.any(1)
    return np.where(any_, hit.argmax(1), -1), any_


def simulate(keys, correct, confidence=None, perms=400, seed=0, cisc_temperature=0.1, tokens=None):
    """Expected (accuracy, cost) of every rule on one question, averaged over `perms` orderings.

    confidence: optional per-rollout confidence for CISC (None where missing).
    tokens:     optional generated tokens per rollout; every arm then also reports its expected
                token cost, as (accuracy, rollouts, tokens).
    Returns {arm: (acc, cost)} plus "maj" and, with confidence, "cisc": arrays over budgets k.
    """
    pool = _Pool(keys, correct)
    N, K, P = len(keys), pool.K, perms
    assert K > 0, "no rollout has an answer: nothing to vote on"
    rng = np.random.default_rng(seed)
    perm = orderings(rng, P, N)
    order = pool.code[perm]                                             # (P, N)
    spent = None if tokens is None else np.cumsum(np.asarray(tokens, float)[perm], axis=1)
    out = {"pass1": (float(np.mean(correct)), 1.0) + _tokens(spent, np.zeros(P, int))}
    hot = order[:, :, None] == np.arange(K)                             # (P, N, K)
    running = np.cumsum(hot, axis=1, dtype=np.int16)                    # votes after each draw
    own = np.take_along_axis(running, np.minimum(order, K - 1)[..., None], 2)[..., 0]
    own = np.where(order == K, 0, own)                                  # votes of the drawn answer
    rows = np.arange(P)
    fallback = pool.plurality(running[:, -1, :])                        # nothing stopped: plurality

    def stopped_at(pos, any_, answer_code=None):
        stop = np.where(any_, pos + 1, N)
        ans = order[rows, pos] if answer_code is None else answer_code
        acc = np.where(any_, pool.kscore[ans], fallback)
        return (float(acc.mean()), float(stop.mean())) + _tokens(spent, stop - 1)

    for m in MS:                                                        # m-th repeat
        out[f"m{m}"] = stopped_at(*_first(own >= m))

    for w in ESC_W:                                                     # aligned windows
        win = order[:, :N // w * w].reshape(P, -1, w)
        hit = np.zeros((P, N), bool)
        hit[:, w - 1:N // w * w:w] = (win[..., 0] != K) & (win == win[..., :1]).all(2)
        out[f"esc{w}"] = stopped_at(*_first(hit))

    adj = np.zeros((P, N), bool)                                        # adjacent pairs
    adj[:, 1:] = (order[:, 1:] == order[:, :-1]) & (order[:, 1:] != K)
    out["consecutive"] = stopped_at(*_first(adj))

    first2 = np.zeros((P, N), bool)                                     # draws 1 and 2 only
    if N >= 2:
        first2[:, 1] = (order[:, 0] == order[:, 1]) & (order[:, 0] != K)
    out["afsc"] = stopped_at(*_first(first2))

    # Adaptive-Consistency: leader and runner-up counts after every draw
    top = np.partition(running, K - 2, axis=2) if K > 1 else np.concatenate([0 * running, running], 2)
    c1, c2 = top[..., -1], top[..., -2]
    stat = _p_leader_table(N + 1)[c1 + 1, c2 + 1]
    stat[:, 0] = 0.0                                                    # AC checks from draw 2
    # leader = most votes, ties to whichever reached that count first (as decide.Votes)
    pos = np.arange(1, N + 1)[None, :, None]
    last = np.maximum.accumulate(np.where(hot, pos, 0), axis=1)        # draw that set each count
    leader = np.argmax(running.astype(np.int64) * (N + 2) - last, axis=2)
    for t in AC_THRESHOLDS:
        idx, any_ = _first((stat > t) & (c1 > 0))
        out[f"ac{t}"] = stopped_at(idx, any_, leader[rows, np.maximum(idx, 0)])

    out["maj"] = pool.plurality(running.transpose(1, 0, 2).reshape(N * P, K)).reshape(N, P).mean(1)
    if spent is not None:
        out["maj_tokens"] = spent.mean(0)                               # expected tokens of k draws

    if confidence is not None:
        out["cisc"] = _cisc_curve(pool, confidence, P, rng, cisc_temperature)
    return out


def _tokens(spent, last):
    """() without token counts, else (expected tokens up to and including draw `last`,)."""
    return () if spent is None else (float(spent[np.arange(len(last)), last].mean()),)


def _cisc_curve(pool, confidence, P, rng, temperature):
    """CISC accuracy at every budget k, over orderings of the rollouts that have a confidence."""
    have = np.array([c is not None for c in confidence])
    code = pool.code[have]
    w = np.exp(np.array([c for c in confidence if c is not None], float) / temperature)
    n = len(code)
    if n == 0:
        return np.zeros(0)
    perm = orderings(rng, P, n)
    weighted = np.cumsum((code[perm][..., None] == np.arange(pool.K)) * w[perm][..., None], axis=1)
    return np.array([pool.plurality(weighted[:, k]).mean() for k in range(n)])


@lru_cache(maxsize=None)
def _p_leader_table(n):
    """decide.p_leader(a, b) for all 1 <= a, b <= n, as an array (index 0 unused)."""
    return np.array([[decide.p_leader(a, b) if a and b else 0.0 for b in range(n + 1)]
                     for a in range(n + 1)])


# ---------------------------------------------------------------- many questions

def evaluate(cells, perms=400, confidence=None, cisc_temperature=0.1,
             ranks=None, dsc_configs=(DSC_DEFAULT,), dsc_perms=60):
    """cells: {cell: {qid: (keys, correct[, tokens])}}  ->  list of per-question records.

    confidence: optional {cell: {qid: [conf per rollout]}} (enables CISC).
    ranks:      optional {cell: {qid: difficulty}} (enables DSC; it allocates across a cell).
    """
    records = []
    for cell, qs in sorted(cells.items()):
        recs = {}
        for qid, (keys, corr, *tok) in sorted(qs.items(), key=lambda x: str(x[0])):
            if sum(k is not None for k in keys) < 2:
                continue
            conf = (confidence or {}).get(cell, {}).get(qid)
            r = simulate(keys, corr, conf, perms, zlib.crc32(f"{cell}|{qid}".encode()), cisc_temperature,
                         tok[0] if tok else None)
            r.update(cell=cell, qid=qid, n=len(keys))
            recs[qid] = r
        if not recs:
            continue
        k = math.ceil(np.mean([r["m2"][1] for r in recs.values()]))
        for r in recs.values():
            kk = min(k, r["n"])
            spent = r.get("maj_tokens")
            r["maj_et"] = (float(r["maj"][kk - 1]), float(kk)) + (() if spent is None else (float(spent[kk - 1]),))
            r["maj_all"] = (float(r["maj"][-1]), float(r["n"])) + (() if spent is None else (float(spent[-1]),))
        if ranks and cell in ranks:
            _add_dsc(recs, qs, ranks[cell], dsc_configs, dsc_perms, cell)
        records += recs.values()
    return records


def _add_dsc(recs, qs, rank, configs, perms, cell):
    rng = np.random.default_rng(zlib.crc32(f"dsc|{cell}".encode()))
    pools = {q: _Pool(*qs[q][:2]) for q in recs}
    for cfg in configs:
        name = "dsc" + "|".join(f"{v}" for v in cfg.values())
        acc, cost = defaultdict(float), defaultdict(float)
        for _ in range(perms):
            draws = {q: [qs[q][0][i] for i in rng.permutation(len(qs[q][0]))] for q in recs}
            for q, (used, n) in decide.dsc(draws, rank, **cfg).items():
                p = pools[q]
                votes = np.bincount(p.encode(used), minlength=p.K + 1)[None, :p.K]
                acc[q] += float(p.plurality(votes)[0])
                cost[q] += n
        for q in recs:
            recs[q][name] = (acc[q] / perms, cost[q] / perms)


# ---------------------------------------------------------------- aggregation

def _by_cell(records):
    by = defaultdict(list)
    for r in records:
        by[r["cell"]].append(r)
    return by


def aggregate(records):
    """{arm: (accuracy %, rollouts[, tokens])} with per-cell averaging; curves become per-budget
    arrays."""
    by = _by_cell(records)
    arms = [a for a, v in records[0].items() if isinstance(v, tuple) and all(a in r for r in records)]
    out = {a: tuple((100 if i == 0 else 1) * np.mean([np.mean([r[a][i] for r in v]) for v in by.values()])
                    for i in range(len(records[0][a]))) for a in arms}
    for curve in ("maj", "cisc"):
        if all(curve in r and len(r[curve]) for r in records):
            n = min(len(r[curve]) for r in records)
            out[curve] = 100 * np.mean([np.mean([r[curve][:n] for r in v], 0) for v in by.values()], 0)
    return out


def frontier(points, budget):
    """Best accuracy among (accuracy, cost) configurations costing at most `budget`."""
    ok = [a for a, c, *_ in points if c <= budget + 1e-9]
    return max(ok) if ok else float("nan")


def at_budget(curve, budget):
    """Linear interpolation of a per-k accuracy curve (k = 1, 2, ...) at a real budget."""
    return float(np.interp(budget, np.arange(1, len(curve) + 1), curve))


def matched(agg, budgets):
    """Every baseline at each budget: MAJ / CISC interpolated in k, config families on their frontier."""
    fam = {"ESC": [agg[f"esc{w}"] for w in ESC_W],
           "AC": [agg[f"ac{t}"] for t in AC_THRESHOLDS],
           "DSC": [agg[a] for a in agg if a.startswith("dsc")]}
    rows = []
    for b in budgets:
        row = {"budget": b, "MAJ": at_budget(agg["maj"], b)}
        if "cisc" in agg:
            row["CISC"] = at_budget(agg["cisc"], b)
        for name, pts in fam.items():
            if pts:
                row[name] = frontier(pts, b)
        rows.append(row)
    return rows


def bootstrap_gap(records, a="m2", b="maj_et", unit="cell", B=10_000, seed=1):
    """95% CI of mean(a) - mean(b), in points.

    unit="cell":     resample model x benchmark cells (the paper's convention for pooled numbers).
    unit="question": resample questions within each cell. Only this one narrows as the number of
                     questions grows, so it is the right one for "did more questions help".
    """
    rng = np.random.default_rng(seed)
    per = [np.array([r[a][0] - r[b][0] for r in v]) for v in _by_cell(records).values()]
    point = 100 * np.mean([d.mean() for d in per])
    if unit == "cell":
        means = np.array([d.mean() for d in per])
        boot = means[rng.integers(0, len(means), (B, len(means)))].mean(1)
    else:
        boot = np.mean([d[rng.integers(0, len(d), (B, len(d)))].mean(1) for d in per], axis=0)
    lo, hi = np.percentile(100 * boot, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def hardest_third(records):
    s = sorted(records, key=lambda r: r["pass1"][0])
    return s[:len(s) // 3]


# ---------------------------------------------------------------- report

LABELS = ({"pass1": "single sample (pass@1)", "m2": "F2R (m=2)"}
          | {f"m{m}": f"m-th repeat, m={m}" for m in MS[1:]}
          | {f"esc{w}": f"ESC, window {w}" for w in ESC_W}
          | {f"ac{t}": f"Adaptive-Consistency, C={t}" for t in AC_THRESHOLDS}
          | {"consecutive": "ablation: adjacent pair", "afsc": "ablation: first two only",
             "maj_et": "majority at F2R's budget", "maj_all": "majority, all rollouts"})


def report(records, title="All questions"):
    agg = aggregate(records)
    p1, top = agg["pass1"][0], agg["maj_all"][0]
    print(f"\n{title}: {len({r['cell'] for r in records})} cells, {len(records)} questions")
    tok = len(agg["pass1"]) == 3
    print(f"  {'method':32s}{'rollouts':>9}" + (f"{'tokens':>10}" if tok else "")
          + f"{'accuracy':>10}{'gain kept':>11}")
    rows = [(label, agg[arm]) for arm, label in LABELS.items() if arm in agg]
    rows += [(f"majority, {k} votes", (agg["maj"][k - 1], k)) for k in MAJ_K if k <= len(agg["maj"])]
    for label, (acc, cost, *t) in rows:
        kept = 100 * (acc - p1) / (top - p1) if top > p1 else float("nan")
        spent = (f"{t[0]:>10,.0f}" if t else f"{'':>10}") if tok else ""
        print(f"  {label:32s}{cost:>9.2f}{spent}{acc:>10.2f}{kept:>10.1f}%")
    for arm in (a for a in agg if a.startswith("dsc")):
        print(f"  {'DSC ' + arm[3:]:32s}{agg[arm][1]:>9.2f}{agg[arm][0]:>10.2f}")

    rows = matched(agg, [agg[f"m{m}"][1] for m in MS])
    cols = [c for c in ("MAJ", "CISC", "ESC", "AC", "DSC") if c in rows[0]]
    print(f"\n  Matched budget: every baseline at the m-th repeat's cost (best config at cost <= budget)")
    print(f"  {'m':>3}{'budget':>8}{'F2R':>8}" + "".join(f"{c:>8}" for c in cols) + f"{'F2R-best':>10}")
    for m, row in zip(MS, rows):
        f = agg[f"m{m}"][0]
        best = max(v for k, v in row.items() if k in cols and not math.isnan(v))
        print(f"  {m:>3}{row['budget']:>8.2f}{f:>8.2f}"
              + "".join(f"{row[c]:>8.2f}" for c in cols) + f"{f - best:>+10.2f}")

    for unit in ("cell", "question"):
        pt, lo, hi = bootstrap_gap(records, unit=unit)
        print(f"  F2R - majority at F2R's budget: {pt:+.2f} pts, 95% CI [{lo:+.2f}, {hi:+.2f}] ({unit} bootstrap)")
    return agg
