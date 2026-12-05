"""Provenance: how src/f2r/benchmarks.json was built.

Matches every question of the paper's sets to its row in the official HF dataset, rebuilds the
input with f2r.data's formatters, and requires it to be byte-identical to what the paper sent
(text) and pixel-identical (images). Writes ids, pinned revisions and hashes -- never content.

    python scripts/build_benchmarks.py /path/to/paper/data [name ...]

The data directory mirrors the paper's: subset_<bench>.jsonl for text, full100/<bench>.jsonl
(or vlm/<bench>.jsonl) plus vlm/img/<bench>/NNNN.png for vision. BIRD is built from the Hub
alone.
"""
import json
import random
import re
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from f2r.data import (FORMATTERS, MCQ_SUFFIX, VISION, _bird, _png, _read, _slidevqa, image_sha,
                      load_benchmark, sha)

TEXT = {  # name: (repo, split, config, format, kind, paper file)
    "aime24":    ("Maxwell-Jia/AIME_2024", "train", None, "math_maxwell", "math", "aime24"),
    "aime25":    ("MathArena/aime_2025", "train", None, "math", "math", "aime25"),
    "hmmt25":    ("MathArena/hmmt_feb_2025", "train", None, "math", "math", "hmmt25"),
    "brumo25":   ("MathArena/brumo_2025", "train", None, "math", "math", "brumo25"),
    "mmlupro":   ("TIGER-Lab/MMLU-Pro", "test", None, "mmlupro", "mcq", "mmlupro_search"),
    "supergpqa": ("m-a-p/SuperGPQA", "train", None, "supergpqa", "mcq", "supergpqa"),
    "musr":      ("TAUR-Lab/MuSR", ["murder_mysteries", "object_placements", "team_allocation"],
                  None, "musr", "mcq", "musr"),
    "medqa":     ("GBaker/MedQA-USMLE-4-options", ["test", "train"], None, "medqa", "mcq", "medqa"),
    "gpqa":      ("Idavidrein/gpqa", "train", "gpqa_extended", "gpqa", "mcq", "gpqa"),
}
VISION_SETS = {  # name: (repo, split, config, format, kind, metric)
    "infovqa":    ("lmms-lab-encoder/DocVQA", "validation", "InfographicVQA", "docvqa", "span", "anls"),
    "textvqa":    ("lmms-lab-encoder/textvqa", "validation", None, "docvqa", "vqa", "vqa"),
    "ocrbench":   ("echo840/OCRBench", "test", None, "ocrbench", "ocr", "ocr"),
    "chartqapro": ("ahmed-masry/ChartQAPro", "test", None, "chartqapro", "numeric", "relaxed"),
    "vizwiz":     ("lmms-lab-encoder/VizWiz-VQA", "val", None, "vizwiz", "vqa", "vqa"),
    "slidevqa":   ("AHS-uni/slidevqa-qa", "val", None, "slidevqa", "span", "anls"),
}
FILES = {  # large repos: download only the split's shards
    "infovqa": "InfographicVQA/validation-*.parquet",
    "textvqa": "data/validation-*.parquet",
    "vizwiz": "data/val-*.parquet",
}
SLIDE_CORPUS = "AHS-uni/slidevqa-corpus"
BIRD = ("prem-research/birdbench", "validation/validation.json", "validation/dev_databases")
api = HfApi()


def rev(repo):
    return api.dataset_info(repo).sha


def gpqa_items(paper):
    """Hashes only: the stem, and each option in the paper's letter order."""
    items = []
    for r in paper:
        body = r["problem"][: -len(MCQ_SUFFIX)]
        stem, _, opts = body.partition("\nA. ")
        # options can themselves contain newlines, so split only before the next letter marker
        parts = re.split(r"\n(?=[B-D]\. )", "A. " + opts)
        assert [p[:3] for p in parts] == ["A. ", "B. ", "C. ", "D. "], r["qid"]
        items.append({"stem_sha": sha(stem.strip()), "option_sha": [sha(p[3:].strip()) for p in parts]})
    return items


def text(name, data):
    repo, split, config, fmt, kind, fname = TEXT[name]
    paper = [json.loads(l) for l in open(data / f"subset_{fname}.jsonl")]
    spec = {"repo": repo, "revision": rev(repo), "split": split, "config": config, "format": fmt,
            "kind": kind, "sha256": [sha(r["problem"]) for r in paper]}
    if fmt == "gpqa":
        spec["items"] = gpqa_items(paper)                      # gated: verified at load time
        return spec
    built = {p: rid for rid, p, _ in FORMATTERS[fmt](_read(spec))}
    spec["ids"] = [built.get(r["problem"]) for r in paper]
    missing = [r["qid"] for r, i in zip(paper, spec["ids"]) if i is None]
    if missing:
        raise SystemExit(f"{name}: no byte-identical match for paper qids {missing}")
    return spec


def vision(name, data):
    """Find each paper question's row: same prompt, same answers, same pixels."""
    repo, split, config, fmt, kind, metric = VISION_SETS[name]
    src = data / "full100" / f"{name}.jsonl"
    paper = [json.loads(l) for l in open(src if src.exists() else data / "vlm" / f"{name}.jsonl")]
    want = [(r["question"], [str(a) for a in r["answers"]],
             image_sha((data / "vlm" / "img" / name / Path(r["image_path"]).name).read_bytes()))
            for r in paper]
    spec = {"repo": repo, "revision": rev(repo), "split": split, "config": config, "format": fmt,
            "kind": kind, "metric": metric} | ({"files": FILES[name]} if name in FILES else {})
    ds = _read(spec)
    if fmt == "slidevqa":
        spec |= _slide_rows(ds, want)
    else:
        by_q = {}
        for i, q in enumerate(ds.select_columns([c for c in ds.column_names if c != "image"])):
            by_q.setdefault(_question_text(fmt, q), []).append(i)
        spec["ids"] = []
        for q, ans, px in want:
            hit = [i for i in by_q.get(q, []) if (p := VISION[fmt](ds[i]))[1] == ans
                   and image_sha(_png(p[2])) == px]
            if len(hit) != 1:
                raise SystemExit(f"{name}: {len(hit)} matches for {q[:60]!r}")
            spec["ids"].append(hit[0])
    spec["sha256"] = [sha(q) for q, _, _ in want]
    spec["image_sha256"] = [px for _, _, px in want]
    return spec


def _question_text(fmt, row):
    """The prompt a row produces, without decoding its image."""
    return VISION[fmt]({**row, "image": None})[0]


def _slide_rows(qa, want):
    import pyarrow.parquet as pq

    ids, keys = [], []
    for q, ans, _ in want:
        hit = [i for i, r in enumerate(qa) if r["question"]["text"] and
               r["question"]["text"].strip() + "\nAnswer the question using a single word or phrase." == q
               and [str(a) for a in r["answer"]["variants"]] == ans]
        if not hit:
            raise SystemExit(f"slidevqa: no qa row for {q[:60]!r}")
        r = qa[hit[0]]
        ids.append(hit[0])
        keys.append((r["document"]["id"], int(r["evidence"]["pages"][0])))
    revision = rev(SLIDE_CORPUS)
    files = sorted(f for f in api.list_repo_files(SLIDE_CORPUS, repo_type="dataset", revision=revision)
                   if f.endswith(".parquet"))
    where = {}
    for f in files:
        t = pq.read_table(hf_hub_download(SLIDE_CORPUS, f, repo_type="dataset", revision=revision),
                          columns=["document_id", "page_number"]).to_pydict()
        for row, k in enumerate(zip(t["document_id"], map(int, t["page_number"]))):
            if k in keys:
                where.setdefault(k, (f, row))
    return {"ids": ids, "corpus": SLIDE_CORPUS, "corpus_revision": revision,
            "pages": [where[k] for k in keys]}


def bird(name, data, n=100):
    """100 moderate/challenging BIRD-dev questions spanning all 11 databases, drawn with a fixed
    seed. (The paper's original draw was not preserved; this one is drawn the same way.)"""
    repo, file, db_dir = BIRD
    revision = rev(repo)
    dev = json.loads(Path(hf_hub_download(repo, file, repo_type="dataset", revision=revision)).read_text())
    pool = [r for r in dev if r["difficulty"] in ("moderate", "challenging")]
    random.Random(0).shuffle(pool)
    spec = {"repo": repo, "revision": revision, "file": file, "db_dir": db_dir, "format": "bird",
            "kind": "sql", "ids": sorted(r["question_id"] for r in pool[:n])}
    assert len({r["db_id"] for r in pool[:n]}) == 11
    spec["sha256"] = [sha(p) for p, _, _ in _bird(spec)]
    return spec


def main(data, names):
    dest = Path(__file__).resolve().parents[1] / "src" / "f2r" / "benchmarks.json"
    out = json.loads(dest.read_text()) if dest.exists() else {}
    build = {**{n: text for n in TEXT}, **{n: vision for n in VISION_SETS}, "bird": bird}
    for name in names or build:
        out[name] = build[name](name, Path(data))
        print(f"{name:10s} {len(out[name]['sha256'])} questions  {out[name]['repo']}@{out[name]['revision'][:8]}")
        dest.write_text(json.dumps(out, indent=1) + "\n")
    for name in names or build:
        if name != "gpqa":
            load_benchmark(name)                               # the round trip must verify
    print(f"wrote {dest}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
