"""Benchmarks, loaded from the Hugging Face Hub.

Nothing benchmark-related is stored in this repository except *which* questions the paper used:
`benchmarks.json` lists, per benchmark, the official HF dataset, the commit it was read at, the
rows in the paper's order, and the SHA-256 of every prompt (and every image) the paper sent. The
loader rebuilds each question from the official dataset and checks it against those hashes, so a
successful load is proof that you are running the paper's exact inputs.

    load_benchmark("aime25")                 # a paper set, verified
    load_benchmark("hf:MathArena/aime_2026") # any HF math set with problem/answer columns
    load_benchmark("my_questions.jsonl")     # local {qid, problem, answer, kind}
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import sqlite3
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

LETTERS = "ABCDEFGHIJ"
MCQ_SUFFIX = "\nAnswer with the option letter only."


@dataclass(frozen=True)
class Question:
    qid: str
    problem: str
    answer: str | tuple[str, ...]   # vision: every annotator's answer
    kind: str                       # answer kind, see compare: math | mcq | vqa | numeric | span | ocr | sql
    metric: str = ""                # vision scoring metric: anls | vqa | relaxed | ocr
    image: bytes | None = None      # vision: PNG
    db: str | None = None           # sql: path to the SQLite database


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def image_sha(png: bytes) -> str:
    """Hash of the decoded pixels, so re-encoding the same image does not change it."""
    from PIL import Image

    im = Image.open(io.BytesIO(png)).convert("RGB")
    return hashlib.sha256(f"{im.size}".encode() + im.tobytes()).hexdigest()


def _png(im) -> bytes:
    """What the paper sent: the image converted to RGB, as PNG."""
    from PIL import Image

    if isinstance(im, dict):
        im = im.get("bytes")
    if isinstance(im, (bytes, bytearray)):
        im = Image.open(io.BytesIO(im))
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def mcq_prompt(stem: str, options: list[str]) -> str:
    lines = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))
    return f"{stem.strip()}\n{lines}{MCQ_SUFFIX}"


# ---------------------------------------------------------------- text: per-source formatting
# Each yields (row_id, prompt, answer). These are the exact templates the paper used.

def _math(ds, problem="problem", answer="answer", rid="problem_idx"):
    for r in ds:
        yield str(r[rid]), r[problem], str(r[answer])


def _mmlupro(ds):
    for r in ds:
        yield str(r["question_id"]), mcq_prompt(r["question"], r["options"]), r["answer"]


def _supergpqa(ds):
    for r in ds:
        yield r["uuid"], mcq_prompt(r["question"], r["options"]), r["answer_letter"]


def _musr(splits):
    for name, ds in splits.items():
        for i, r in enumerate(ds):
            stem = r["narrative"].strip() + "\n\n" + r["question"].strip()
            yield f"{name}/{i}", mcq_prompt(stem, ast.literal_eval(r["choices"])), LETTERS[r["answer_index"]]


def _medqa(splits):
    for name, ds in splits.items():
        for i, r in enumerate(ds):
            opts = [r["options"][k] for k in sorted(r["options"])]
            yield f"{name}/{i}", mcq_prompt(r["question"], opts), r["answer_idx"]


FORMATTERS = {
    "math": _math,
    "math_maxwell": lambda ds: _math(ds, "Problem", "Answer", "ID"),
    "mmlupro": _mmlupro,
    "supergpqa": _supergpqa,
    "musr": _musr,
    "medqa": _medqa,
}


# ---------------------------------------------------------------- vision: one row -> question
# (problem, answers, image). The paper appended these tails when it built each set.

SHORT = "\nAnswer the question using a single word or phrase."
_CHARTQAPRO_TAIL = {"Fact Checking": "\nAnswer True, False, or Unanswerable.",
                    "Multi Choice": "\nAnswer with the option letter only."}


def _chartqapro(r):
    first = lambda x: (x[0] if x else "") if isinstance(x, (list, tuple)) else (x or "")
    tail = _CHARTQAPRO_TAIL.get(str(r.get("Question Type") or ""),
                                "\nAnswer with a single word, number, or short phrase. "
                                "If the chart does not support an answer, reply Unanswerable.")
    para = first(r.get("Paragraph"))
    a = r["Answer"]
    q = ((str(para).strip() + "\n\n") if para else "") + str(first(r["Question"])).strip() + tail
    return q, [str(x) for x in a] if isinstance(a, (list, tuple)) else [str(a)], r["image"]


VISION = {
    "docvqa": lambda r: (r["question"], [str(a) for a in r["answers"]], r["image"]),
    "ocrbench": lambda r: (r["question"], [str(r["answer"])] if isinstance(r["answer"], str)
                           else [str(a) for a in r["answer"]], r["image"]),
    "vizwiz": lambda r: (r["question"].strip() + SHORT,
                         [str(a["answer"] if isinstance(a, dict) else a) for a in r["answers"]], r["image"]),
    "chartqapro": _chartqapro,
}


def _slidevqa(spec):
    """SlideVQA keeps questions and slide images in two datasets: the image is the evidence page."""
    from huggingface_hub import hf_hub_download

    qa = _read(spec).select(spec["ids"])
    out = []
    for r, (file, row) in zip(qa, spec["pages"]):
        path = hf_hub_download(spec["corpus"], file, repo_type="dataset", revision=spec["corpus_revision"])
        out.append((r["question"]["text"].strip() + SHORT, [str(a) for a in r["answer"]["variants"]],
                    _parquet_cell(path, row, "image")))
    return out


def _parquet_cell(path, row, column):
    """One cell of a large parquet file, reading only the row group that holds it."""
    import pyarrow.parquet as pq

    f = pq.ParquetFile(path)
    for g in range(f.num_row_groups):
        n = f.metadata.row_group(g).num_rows
        if row < n:
            return f.read_row_group(g, columns=[column]).slice(row, 1).to_pylist()[0][column]
        row -= n
    raise IndexError(path)


# ---------------------------------------------------------------- BIRD: text-to-SQL

BIRD_PROMPT = ("{schema}\n\n-- External knowledge: {evidence}\n-- Question: {question}\n\n"
               "Write one SQLite query that answers the question. Reason step by step, then give "
               "the final query in a ```sql code block.")


def _bird(spec):
    """BIRD-dev questions with their databases (only the databases the questions need)."""
    from huggingface_hub import hf_hub_download, snapshot_download

    dev = {r["question_id"]: r for r in json.loads(Path(hf_hub_download(
        spec["repo"], spec["file"], repo_type="dataset", revision=spec["revision"])).read_text())}
    rows = [dev[i] for i in spec["ids"]]
    root = Path(snapshot_download(spec["repo"], repo_type="dataset", revision=spec["revision"],
                                  allow_patterns=[f"{spec['db_dir']}/{d}/*" for d in {r["db_id"] for r in rows}]))
    out = []
    for r in rows:
        db = str(root / spec["db_dir"] / r["db_id"] / f"{r['db_id']}.sqlite")
        prompt = BIRD_PROMPT.format(schema=_schema(db), evidence=r["evidence"], question=r["question"])
        out.append((prompt, r["SQL"], db))
    return out


def _schema(db):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        ddl = con.execute("SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL "
                          "AND name NOT LIKE 'sqlite_%' ORDER BY rowid").fetchall()
    finally:
        con.close()
    return "\n\n".join(d.strip() for (d,) in ddl)


def _read(spec):
    """Load the split(s) a manifest entry names, at its pinned revision."""
    from datasets import load_dataset

    kw = {"revision": spec["revision"]}
    if spec.get("files"):                                      # only this split's shards
        kw["data_files"] = {spec["split"]: spec["files"]}
    elif spec.get("config"):
        kw["name"] = spec["config"]
    splits = spec["split"] if isinstance(spec["split"], list) else [spec["split"]]
    loaded = {s: load_dataset(spec["repo"], split=s, **kw) for s in splits}
    return loaded if isinstance(spec["split"], list) else loaded[splits[0]]


def _gpqa(spec):
    """GPQA is gated and its authors ask that examples not be posted, so the manifest holds only
    hashes. Each question is found by the hash of its stem; its options are put back in the
    paper's letter order by the hash of each option."""
    want = {it["stem_sha"]: it for it in spec["items"]}
    found = {}
    for r in _read(spec):
        it = want.get(sha(r["Question"].strip()))
        if it is None:
            continue
        opts = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
        by_hash = {sha(o.strip()): o.strip() for o in opts}
        ordered = [by_hash[h] for h in it["option_sha"]]
        letter = LETTERS[it["option_sha"].index(sha(r["Correct Answer"].strip()))]
        found[it["stem_sha"]] = (mcq_prompt(r["Question"], ordered), letter)
    return [found.get(it["stem_sha"], (None, None)) for it in spec["items"]]


# ---------------------------------------------------------------- public loaders

def paper_benchmarks() -> dict:
    return json.loads(resources.files("f2r").joinpath("benchmarks.json").read_text())


def load_benchmark(name: str, verify: bool = True) -> list[Question]:
    if name.endswith(".jsonl"):
        rows = [json.loads(l) for l in Path(name).read_text().splitlines()]
        return [Question(**{"kind": "math", **r, "answer": _answer(r["answer"])}) for r in rows]
    if name.startswith("hf:"):
        return _load_hf_math(name[3:])
    specs = paper_benchmarks()
    if name not in specs:
        raise KeyError(f"unknown benchmark {name!r}; paper sets: {', '.join(specs)}, "
                       f"or 'hf:org/dataset', or a .jsonl path")
    spec, fmt = specs[name], specs[name]["format"]
    image, db = [None] * len(spec["sha256"]), [None] * len(spec["sha256"])
    if fmt == "gpqa":
        items = _gpqa(spec)
    elif fmt == "bird":
        rows = _bird(spec)
        items, db = [(p, a) for p, a, _ in rows], [d for _, _, d in rows]
    elif fmt == "slidevqa" or fmt in VISION:
        rows = _slidevqa(spec) if fmt == "slidevqa" else map(VISION[fmt], _read(spec).select(spec["ids"]))
        items, image = [], []
        for p, a, im in rows:
            items.append((p, a))
            image.append(_png(im))
    else:
        found = {rid: (p, a) for rid, p, a in FORMATTERS[fmt](_read(spec))}
        items = [found.get(rid, (None, None)) for rid in spec["ids"]]

    out = []
    for i, (prompt, ans) in enumerate(items):
        if prompt is None:
            raise ValueError(f"{name}: question {i} not found in {spec['repo']}@{spec['revision'][:8]}")
        if verify and (sha(prompt) != spec["sha256"][i]
                       or (image[i] is not None and image_sha(image[i]) != spec["image_sha256"][i])):
            raise ValueError(f"{name}: question {i} differs from the paper's input "
                             f"(the upstream dataset changed?). Pass verify=False to load anyway.")
        out.append(Question(str(i), prompt, _answer(ans), spec["kind"], spec.get("metric", ""),
                            image[i], db[i]))
    return out


def _answer(a):
    return tuple(str(x) for x in a) if isinstance(a, (list, tuple)) else str(a)


def _load_hf_math(repo: str, split: str = "train") -> list[Question]:
    """Any HF dataset with a problem/question column and an answer column."""
    from datasets import load_dataset

    ds = load_dataset(repo, split=split)
    pcol = next(c for c in ds.column_names if c.lower() in ("problem", "question"))
    acol = next(c for c in ds.column_names if c.lower() == "answer")
    return [Question(str(i), r[pcol], str(r[acol]), "math") for i, r in enumerate(ds)]
