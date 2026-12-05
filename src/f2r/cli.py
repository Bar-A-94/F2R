"""f2r command line.

    f2r run        --model M --bench B [--m 2]    F2R for real: sample until the m-th repeat
    f2r generate   --model M --bench B --k 64     a full rollout pool, for comparing rules
    f2r confidence --model M --bench B            CISC confidences for an existing pool
    f2r rank       --model M --bench B            DSC difficulty ranking
    f2r evaluate   POOL.jsonl [...]               score every rule on your pools
    f2r theory     --p .5 .3 .2 [--m 2]           exact cost / output law for a distribution
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import asdict

import numpy as np

from .sampling import MAX_TOKENS


def _model_args(ap):
    ap.add_argument("--model", required=True,
                    help="a paper model (qwen3.5-9b, gpt-oss-20b, ...: its exact settings), or any Hub id")
    ap.add_argument("--bench", required=True, help="paper set (aime25, gpqa, textvqa, bird, ...), "
                    "hf:org/name, or .jsonl")
    ap.add_argument("--server", help="OpenAI-compatible base URL serving --model; default runs vLLM in-process")
    ap.add_argument("--tp", type=int, default=1, help="tensor parallel size (in-process only)")
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    ap.add_argument("--repair", type=int, help="tokens to continue a capped, unanswered rollout "
                    "(default: the paper's, per model)")
    ap.add_argument("--temperature", type=float, help="override the model's setting (a deviation)")
    ap.add_argument("--top-p", type=float, help="override the model's setting (a deviation)")
    ap.add_argument("--limit", type=int, help="first N questions only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")


def _table_args(ap):
    ap.add_argument("--perms", type=int, default=400, help="orderings per question")
    ap.add_argument("--only", help="regex: score only cells whose name matches (e.g. 'aime|brumo')")
    ap.add_argument("--json", help="also write the tables here")


def _setup(a):
    """Questions, a sampler with the paper's settings for this model, and the output stem."""
    from .data import load_benchmark
    from .sampling import make_sampler, model_config

    qs = load_benchmark(a.bench)[:a.limit]
    cfg = model_config(a.model, math=qs[0].kind == "math")
    cfg["sampling"] |= {k: v for k, v in (("temperature", a.temperature), ("top_p", a.top_p)) if v is not None}
    a.repair = cfg["repair"] if a.repair is None else a.repair
    extra = {"limit_mm_per_prompt": {"image": 1}} if qs[0].image is not None and not a.server else {}
    sampler = make_sampler(cfg["model"], a.server, tp=a.tp, max_tokens=a.max_tokens,
                           max_model_len=cfg["max_model_len"], sampling=cfg["sampling"],
                           chat_template_kwargs=cfg["chat_template_kwargs"],
                           reasoning_effort=cfg["reasoning_effort"], **extra)
    os.makedirs(a.out, exist_ok=True)
    stem = f"{a.model.rstrip('/').split('/')[-1]}_{os.path.basename(a.bench).removesuffix('.jsonl')}"
    return qs, sampler, os.path.join(a.out, stem)


def cmd_run(a):
    from .method import run

    qs, sampler, stem = _setup(a)
    t0 = time.time()
    res = run(sampler, qs, m=a.m, max_rollouts=a.max_rollouts, seed=a.seed, repair=a.repair)
    path = f"{stem}.f2r_m{a.m}.jsonl"
    with open(path, "w") as f:
        for r in res:
            f.write(json.dumps(asdict(r)) + "\n")
    n = len(res)
    print(f"\nm={a.m}: accuracy {100 * sum(r.score for r in res) / n:.2f}%   "
          f"rollouts/question {sum(r.rollouts for r in res) / n:.2f}   "
          f"tokens/question {sum(r.tokens for r in res) / n:,.0f}   ({time.time() - t0:.0f}s) -> {path}")


def cmd_generate(a):
    from .generate import generate

    qs, sampler, stem = _setup(a)
    path = generate(sampler, qs, a.k, f"{stem}.jsonl", seed=a.seed, repair=a.repair)
    print(f"done. score every rule with:  f2r evaluate {path}")


def cmd_confidence(a):
    from .generate import elicit_confidence

    qs, sampler, stem = _setup(a)
    print("wrote", elicit_confidence(sampler, qs, a.pool or f"{stem}.jsonl", first=a.first, seed=a.seed))


def cmd_rank(a):
    from .generate import rank_difficulty, sidecar

    qs, sampler, stem = _setup(a)
    path = sidecar(f"{stem}.jsonl", "ranks")
    _dump(rank_difficulty(sampler, qs, seed=a.seed), path)
    print("wrote", path)


def cmd_evaluate(a):
    from .evaluate import DSC_DEFAULT, DSC_GRID, evaluate
    from .generate import load_confidence, load_pool, sidecar

    cells, conf, ranks = {}, {}, {}
    lo, hi = (int(x) if x else None for x in a.slice.split(":"))
    for p in a.pools:                                  # CISC / DSC run when their sidecar exists
        cell = os.path.basename(p).removesuffix(".jsonl")
        if a.only and not re.search(a.only, cell):
            continue
        cells[cell] = {q: tuple(v[lo:hi] for v in pool) for q, pool in load_pool(p).items()}
        if os.path.exists(c := sidecar(p, "confidence")):
            conf[cell] = load_confidence(c, cells[cell], a.signal)
        if os.path.exists(r := sidecar(p, "ranks")):
            with open(r) as f:
                ranks[cell] = json.load(f)
    recs = evaluate(cells, a.perms, confidence=conf or None, cisc_temperature=a.temperature,
                    ranks=ranks or None, dsc_configs=DSC_GRID if a.dsc_sweep else (DSC_DEFAULT,))
    _finish(a, recs)


def _finish(a, recs):
    from .evaluate import hardest_third, report

    tables = {"all": report(recs, "All questions")}
    if hard := hardest_third(recs):                    # empty below three questions
        tables["hardest_third"] = report(hard, "Hardest third (lowest pass@1)")
    if a.json:
        enc = lambda d: {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()}
        _dump({name: enc(t) for name, t in tables.items()}, a.json)
        print("wrote", a.json)


def _dump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def cmd_theory(a):
    from . import theory

    p = np.array(a.p) / np.sum(a.p)
    print(f"p = {np.round(p, 4).tolist()}")
    print(f"  E[T_{a.m}] = {theory.expected_cost(p, a.m):.4f} rollouts")
    print(f"  P(returns answer i) = {np.round(theory.output_law(p, a.m), 4).tolist()}")
    if a.m == 2:
        print(f"  collision bound 2/sqrt(sum p^2) = {theory.cost_bound(p):.4f}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="f2r", description="First-to-Repeat sampling")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("run", help="F2R for real: sample until the m-th repeat")
    _model_args(s)
    s.add_argument("--m", type=int, default=2, help="stop at the m-th repeat (F2R is m=2)")
    s.add_argument("--max-rollouts", type=int, default=64, help="then fall back to plurality")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("generate", help="a full rollout pool")
    _model_args(s)
    s.add_argument("--k", type=int, default=64, help="rollouts per question (128 on a 64-pool adds a "
                   "second, independent pool)")
    s.set_defaults(fn=cmd_generate)

    s = sub.add_parser("confidence", help="CISC confidences for an existing pool")
    _model_args(s)
    s.add_argument("--pool", help="default: results/<model>_<bench>.jsonl")
    s.add_argument("--first", type=int, default=16, help="rollouts per question to score")
    s.set_defaults(fn=cmd_confidence)

    s = sub.add_parser("rank", help="DSC difficulty ranking")
    _model_args(s)
    s.set_defaults(fn=cmd_rank)

    s = sub.add_parser("evaluate", help="score every rule on your pools")
    s.add_argument("pools", nargs="+", help="f2r generate outputs")
    s.add_argument("--signal", default="verbal", choices=["verbal", "p_true"], help="CISC confidence")
    s.add_argument("--temperature", type=float, default=0.1, help="CISC softmax temperature")
    s.add_argument("--dsc-sweep", action="store_true", help="sweep 60 DSC configs (slow)")
    s.add_argument("--slice", default=":", help="rollouts to use, START:END (e.g. 64:128 = the second pool)")
    _table_args(s)
    s.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("theory", help="exact cost and output law for an answer distribution")
    s.add_argument("--p", type=float, nargs="+", required=True)
    s.add_argument("--m", type=int, default=2)
    s.set_defaults(fn=cmd_theory)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
