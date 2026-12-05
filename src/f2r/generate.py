"""Generation: rollout pools, plus the extra signals two baselines need.

    generate(...)            k rollouts per question                    -> every rule in `decide`
    elicit_confidence(...)   a confidence for each existing rollout     -> CISC
    rank_difficulty(...)     the model's own easy-to-hard ranking       -> DSC

Pools are written one rollout per JSON line and are resumable.
"""
from __future__ import annotations

import base64
import json
import math
import os
import random
import re
import statistics
from collections import defaultdict

from . import compare
from .data import SHORT, Question
from .sampling import Completion, Request, Sampler, seed_for, user

BOXED = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def messages(q: Question) -> list[dict]:
    """The exact user turn the paper sent: the question, its instruction, and its image."""
    text = q.problem + (BOXED if q.kind in ("math", "mcq") else "" if q.kind == "sql" else SHORT)
    if q.image is None:
        return user(text)
    url = "data:image/png;base64," + base64.b64encode(q.image).decode()
    return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                         {"type": "text", "text": text}]}]


def rollout_request(q: Question, i: int, seed: int = 0) -> Request:
    """Rollout i of question q. Pools and the online method both build requests here, so a
    question's i-th rollout is the same sample in both."""
    return Request(messages(q), seed_for(q.qid, i, seed))


def sample(sampler: Sampler, jobs: list[tuple[Question, int]], seed: int = 0,
           repair: int = 0) -> list[Completion]:
    """Rollout i of question q for every (q, i) in `jobs`.

    repair > 0: a math / MCQ rollout that hit the token cap before answering is continued from
    its own text for up to `repair` more tokens, as in the paper. A fresh sample would be a
    different rollout; the continuation is what THIS one would have answered given room."""
    outs = sampler.sample([rollout_request(q, i, seed) for q, i in jobs])
    cut = [j for j, ((q, _), o) in enumerate(zip(jobs, outs))
           if repair and q.kind in ("math", "mcq") and o.finish_reason == "length"
           and compare.extract(o.text, q.kind) is None]
    if not cut:
        return outs
    more = sampler.sample([Request(continuation(sampler, messages(jobs[j][0]), outs[j].text),
                                   seed_for(jobs[j][0].qid, jobs[j][1], seed), max_tokens=repair,
                                   continue_final=True) for j in cut])
    for j, c in zip(cut, more):
        o = outs[j]
        outs[j] = Completion(o.text + c.text, c.finish_reason, (o.tokens or 0) + (c.tokens or 0))
    return outs


def read_jsonl(path: str):
    with open(path) as f:
        return [json.loads(line) for line in f]


def sidecar(pool_path: str, name: str) -> str:
    """results/x.jsonl -> results/x.confidence.jsonl / results/x.ranks.json"""
    return pool_path.removesuffix(".jsonl") + {"confidence": ".confidence.jsonl", "ranks": ".ranks.json"}[name]


# ---------------------------------------------------------------- rollouts

def generate(sampler: Sampler, questions: list[Question], k: int, path: str, seed: int = 0,
             repair: int = 0, chunk: int = 512, log=print) -> str:
    """Sample k rollouts per question into `path` (JSONL). Already-written rollouts are skipped,
    so a pool can be extended: k=128 on a 64-rollout pool adds a second, independent 64."""
    done = set()
    if os.path.exists(path):
        done = {(r["qid"], r["rollout"]) for r in read_jsonl(path)}
    todo = [(q, i) for q in questions for i in range(k) if (q.qid, i) not in done]
    log(f"{len(questions)} questions x {k} rollouts: {len(done)} done, {len(todo)} to go -> {path}")
    with open(path, "a") as f:
        for c in range(0, len(todo), chunk):
            batch = todo[c:c + chunk]
            for (q, i), o in zip(batch, sample(sampler, batch, seed, repair)):
                ans = compare.extract(o.text, q.kind)
                f.write(json.dumps({"qid": q.qid, "rollout": i, "kind": q.kind, "answer": ans,
                                    "key": compare.keyer(q)(ans), "score": compare.score(ans, q),
                                    "finish_reason": o.finish_reason, "tokens": o.tokens,
                                    "text": o.text}) + "\n")
            f.flush()
            log(f"  {min(c + chunk, len(todo))}/{len(todo)}")
    return path


def load_pool(path: str) -> dict:
    """A generate() file -> {qid: (keys, scores, tokens)} for `evaluate`, in ROLLOUT order.

    Files are written in batch order, which after chunking or a resume is not rollout order;
    confidences are indexed by rollout, so the two must be aligned on that index."""
    qs = defaultdict(dict)
    for r in read_jsonl(path):
        qs[r["qid"]][r["rollout"]] = r
    out = {}
    for q, d in qs.items():
        rows = [d[i] for i in sorted(d)]
        keys = [r["key"] for r in rows]
        out[q] = (keys, [float(r["score"]) for r in rows], [r["tokens"] or 0 for r in rows])
    return out


# ---------------------------------------------------------------- CISC: confidence per rollout

VERBAL = ("\n\nNow I will rate my confidence in the proposed answer on a scale of 0-100, "
          "where 0 means certainly wrong and 100 means certainly correct.\nConfidence: ")
P_TRUE = ("\n\nIs the proposed answer correct? Answer with a single digit, 1 for yes and "
          "0 for no.\nAnswer:")
CONF_RE = r"(100|[1-9][0-9]|[0-9])"   # exactly 0-100: a looser \d{1,3} lets models emit "700"


def trace_forms(text: str) -> list[str]:
    """The ways chat templates re-render a reasoning trace, most common first.

    A continuation is accepted only if the assistant turn appears verbatim in the rendered chat,
    and templates rewrite the reasoning block: Qwen renders '<think>\\nR\\n</think>\\n\\nA', GLM
    '<think>R</think>A'. Sending the template's own form also means the model conditions on
    exactly the tokens the server would build."""
    if "</think>" not in text:
        return [text]
    head, _, tail = text.partition("</think>")
    r, a = head.split("<think>")[-1], tail.lstrip("\n")
    return [f"<think>\n{r.strip()}\n</think>\n\n{a}", f"<think>{r}</think>{a}", text]


def continuation(sampler: Sampler, msgs: list[dict], text: str) -> list[dict]:
    """`msgs` plus `text` as an assistant turn the model can continue, in its template's form."""
    tok = getattr(sampler, "tokenizer", None)
    forms = trace_forms(text)
    for form in forms if tok else forms[:1]:
        try:                                     # the template must reproduce the turn verbatim
            tok.apply_chat_template([{"role": "user", "content": "x"}, {"role": "assistant", "content": form}],
                                    tokenize=False, continue_final_message=True,
                                    **(getattr(sampler, "chat_kwargs", None) or {}))
        except Exception:
            continue
        break
    return msgs + [{"role": "assistant", "content": form}]


def _p_true(tops):
    """P(yes) / (P(yes) + P(no)) at the first generated position that carries the decision."""
    for step in tops[:3]:
        yes = sum(math.exp(lp) for t, lp in step.items() if t.strip().lower() in ("1", "yes", "true"))
        no = sum(math.exp(lp) for t, lp in step.items() if t.strip().lower() in ("0", "no", "false"))
        if yes + no >= 0.10:
            return yes / (yes + no)
    return None


def elicit_confidence(sampler: Sampler, questions: list[Question], pool_path: str,
                      first: int = 16, seed: int = 0) -> str:
    """CISC confidences for the first `first` rollouts of each question.

    The confidence question is appended to the rollout the model already wrote and generation
    continues from there, so the reasoning being scored is exactly the one being voted on. The
    user turn is rebuilt with the generation instruction -- any other text would condition the
    confidence on a prompt that never produced the trace. Writes <pool>.confidence.jsonl with a
    verbal confidence and a P(True) for each rollout.
    """
    qmap = {q.qid: q for q in questions}
    rolls = [r for r in read_jsonl(pool_path) if r["rollout"] < first and r["qid"] in qmap]
    reqs = []
    for r in rolls:
        msgs = messages(qmap[r["qid"]])
        s = seed_for(r["qid"], r["rollout"], seed + 1)
        reqs.append(Request(continuation(sampler, msgs, r["text"] + VERBAL), s,
                            max_tokens=4, continue_final=True, regex=CONF_RE))
        reqs.append(Request(continuation(sampler, msgs, r["text"] + P_TRUE), s,
                            max_tokens=2, continue_final=True, regex="[01]", logprobs=20))
    outs = sampler.sample(reqs)
    out_path = sidecar(pool_path, "confidence")
    with open(out_path, "w") as f:
        for i, r in enumerate(rolls):
            v, p = outs[2 * i], outs[2 * i + 1]
            m = re.search(r"\d{1,3}", v.text or "")
            verbal = int(m.group()) / 100 if m and int(m.group()) <= 100 else None
            f.write(json.dumps({"qid": r["qid"], "rollout": r["rollout"],
                                "verbal": verbal, "p_true": _p_true(p.top_logprobs)}) + "\n")
    return out_path


def load_confidence(path: str, pool: dict, signal: str = "verbal") -> dict:
    """<pool>.confidence.jsonl -> {qid: [confidence per rollout]}, aligned with load_pool().

    Rollouts that were never asked (beyond `first`) are None and CISC leaves them out. Rollouts
    that were asked but gave no usable confidence get the question's median: unparseable
    confidences are not random -- they come disproportionately from broken, wrong rollouts -- so
    dropping them would quietly hand CISC an advantage."""
    asked = defaultdict(dict)
    for r in read_jsonl(path):
        asked[r["qid"]][r["rollout"]] = r[signal]
    out = {}
    for q, d in asked.items():
        vals = [v for v in d.values() if v is not None]
        med = statistics.median(vals) if vals else 0.5
        n = len(pool[q][0]) if q in pool else max(d) + 1
        out[q] = [(med if d[i] is None else d[i]) if i in d else None for i in range(n)]
    return out


# ---------------------------------------------------------------- DSC: difficulty ranking

RANK_PROMPT = ("Below are {n} questions. Judge how difficult each one is to answer correctly, "
               "from easiest to hardest.\n\n{body}\n\nRespond with ONLY a comma-separated list of "
               "the question numbers, ordered from EASIEST to HARDEST. Example: 3,1,4,2\n")


def _parse_order(text: str, n: int):
    """The last line that is a complete permutation of 1..n (reasoning models think in numbers)."""
    for line in reversed([l for l in (text or "").splitlines() if re.search(r"\d", l)]):
        seen = []
        for t in re.findall(r"\d+", line):
            i = int(t) - 1
            if 0 <= i < n and i not in seen:
                seen.append(i)
        if len(seen) == n:
            return seen
    return None


def rank_difficulty(sampler: Sampler, questions: list[Question], batch: int = 8, repeats: int = 5,
                    seed: int = 0, max_chars: int = 600) -> dict:
    """DSC's ranking step: shuffle into batches of `batch`, ask the model to order each batch from
    easiest to hardest, repeat `repeats` times, average the normalised positions.
    -> {qid: difficulty in [0, 1]}, 1 = hardest. The ranking never sees rollouts or answers."""
    rng = random.Random(seed)
    groups = []
    for _ in range(repeats):
        idx = list(range(len(questions)))
        rng.shuffle(idx)
        groups += [idx[s:s + batch] for s in range(0, len(idx), batch) if len(idx[s:s + batch]) > 1]
    reqs = []
    for gi, g in enumerate(groups):
        body = "\n".join(f"{j + 1}. {questions[i].problem[:max_chars]}" for j, i in enumerate(g))
        reqs.append(Request(user(RANK_PROMPT.format(n=len(g), body=body)), seed_for("rank", gi, seed),
                            max_tokens=1024))
    tot, cnt = defaultdict(float), defaultdict(int)
    for g, o in zip(groups, sampler.sample(reqs)):
        order = _parse_order(o.text, len(g))
        if order is None:
            continue
        for pos, j in enumerate(order):
            tot[g[j]] += pos / (len(g) - 1)
            cnt[g[j]] += 1
    return {q.qid: (tot[i] / cnt[i] if cnt[i] else 0.5) for i, q in enumerate(questions)}
