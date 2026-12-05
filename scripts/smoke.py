"""GPU smoke test: one model through every benchmark kind and the whole pipeline. Minutes, not a
measurement: 2 questions per set, an 8k-token cap with a 1k repair (so the repair path runs too).

    python scripts/smoke.py qwen3.5-35b-a3b --tp 1                       # every set
    python scripts/smoke.py gpt-oss-120b --tp 2 --bench aime25,mmlupro,bird

Prints one line per question and a final SUMMARY of which sets produced answers.
"""
import argparse
import json
import tempfile
import time
import traceback

from f2r.data import load_benchmark, paper_benchmarks
from f2r.evaluate import evaluate, report
from f2r.generate import elicit_confidence, generate, load_confidence, load_pool, rank_difficulty
from f2r.method import run
from f2r.sampling import VLLMSampler, model_config

N, MAX_TOKENS, REPAIR = 2, 8192, 1024
quiet = lambda *_: None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--bench", help="comma-separated (default: every paper set but gated GPQA)")
    a = ap.parse_args()
    benches = a.bench.split(",") if a.bench else [b for b in paper_benchmarks() if b != "gpqa"]
    sets = {b: load_benchmark(b)[:N] for b in benches}

    cfg, t0 = model_config(a.model), time.time()
    vision = any(qs[0].image is not None for qs in sets.values())
    s = VLLMSampler(cfg["model"], tp=a.tp, max_tokens=MAX_TOKENS, max_model_len=32768, sampling=cfg["sampling"],
                    chat_template_kwargs=cfg["chat_template_kwargs"], reasoning_effort=cfg["reasoning_effort"],
                    **({"limit_mm_per_prompt": {"image": 1}} if vision else {}))
    print(f"[{a.model}] loaded in {time.time() - t0:.0f}s", flush=True)

    ok = {}
    for b, qs in sets.items():
        try:
            for k, v in model_config(a.model, math=qs[0].kind == "math")["sampling"].items():
                setattr(s.base, k, -1 if k == "top_k" and v is None else v)     # the set's own sampling
            t = time.time()
            for r in run(s, qs, m=2, max_rollouts=6, repair=REPAIR, log=quiet):
                print(f"  [{b}] q{r.qid}: answer={str(r.answer)[:40]!r} score={r.score} rollouts={r.rollouts} "
                      f"repeated={r.repeated} tokens={r.tokens}", flush=True)
                ok[b] = ok.get(b, False) or r.answer is not None
            print(f"  [{b}] {'OK' if ok[b] else 'NO ANSWERS'} ({time.time() - t:.0f}s)", flush=True)
        except Exception:
            traceback.print_exc()
            ok[b] = False

    try:                                     # pool -> CISC confidence -> DSC rank -> evaluate
        b = benches[0]
        pool = f"{tempfile.mkdtemp()}/{b}.jsonl"
        generate(s, sets[b], 4, pool, repair=REPAIR, log=quiet)
        cells = {b: load_pool(pool)}
        conf = load_confidence(elicit_confidence(s, sets[b], pool, first=4), cells[b])
        report(evaluate(cells, perms=50, confidence={b: conf},
                        ranks={b: rank_difficulty(s, sets[b], batch=2, repeats=2)}))
        ok["pipeline"] = True
    except Exception:
        traceback.print_exc()
        ok["pipeline"] = False
    print(f"[{a.model}] SUMMARY {json.dumps(ok)} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
