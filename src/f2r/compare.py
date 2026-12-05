"""Answer comparison: what a rollout answered, when two answers are the same, and its score.

    extract(text, kind)    -> the final answer as written, or None
    key(answer, kind)      -> the voting key: two rollouts repeat iff their keys are equal
    score(answer, q)       -> credit in [0, 1] against the reference, by the benchmark's own metric
    keyer(q)               -> key function for one question (SQL needs the database)

The key must group answers that score identically, otherwise votes split across surface forms
("7.0" vs "7", "(B)" vs "B", "Obama" vs "obama") and F2R waits longer than it should. Keys never
see the reference answer; scoring never sees the key.

Answer kinds and their keys:
    math     LaTeX-normalised string, numbers folded           (AIME, HMMT, BRUMO)
    mcq      the option letter                                 (GPQA, MMLU-Pro, ...)
    vqa      VQA normalisation: articles, number words         (TextVQA, VizWiz)
    numeric  the value when numeric, else span                 (ChartQAPro)
    span     lower-cased, punctuation and articles dropped     (InfoVQA, SlideVQA)
    ocr      lower-cased, whitespace collapsed                 (OCRBench)
    sql      the result set the query returns when executed    (BIRD)
"""
from __future__ import annotations

import hashlib
import re
import sqlite3
import time
from functools import lru_cache

# ---------------------------------------------------------------- extraction


def extract_boxed(text):
    """Content of the LAST \\boxed{...} in `text`, brace-balanced. None if there is none."""
    if not text:
        return None
    i = text.rfind("\\boxed")
    if i == -1:
        return None
    i = text.find("{", i)
    if i == -1:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j]
    return None  # unbalanced: the rollout was cut off mid-answer


_LETTER = re.compile(r"^\W*\(?([A-J])\)?\W*$")


def _bare_letter(text):
    """An MCQ reply that is just the letter ("B", "(B)") after the reasoning."""
    tail = (text or "").split("</think>")[-1].replace("Ċ", "\n").strip()
    m = _LETTER.match(tail) if 0 < len(tail) <= 12 else None
    return m.group(1) if m else None


def _short_answer(text):
    """Vision replies: \\boxed{}, else a fenced block, else 'answer: X', else the reply itself if
    short (answers can span lines), else its last line."""
    t = (text or "").split("</think>")[-1].strip()
    if m := re.findall(r"\\boxed\{([^}]*)\}", t):
        return m[-1].strip()
    if (fences := re.findall(r"```(?:[a-zA-Z]*)?\n?(.*?)```", t, re.S)) and fences[-1].strip():
        return fences[-1].strip()
    if m := re.findall(r"(?:final answer|answer)\s*(?:is)?\s*[:\-]\s*(.+)", t, re.I):
        return m[-1].strip().strip(".*` ")
    t = t.strip("`").strip()
    if len(t) <= 200:
        return t
    lines = [l.strip() for l in t.split("\n") if l.strip() and l.strip() != "```"]
    return lines[-1] if lines else t


def _sql(text):
    """The last ```sql block (or bare ``` block) after the reasoning."""
    t = (text or "").split("</think>")[-1]
    blocks = re.findall(r"```(?:sql|SQL)?\s*\n(.*?)```", t, re.S)
    return blocks[-1].strip() if blocks and blocks[-1].strip() else None


def extract(text, kind="math"):
    if kind == "math":
        return extract_boxed(text)
    if kind == "mcq":
        return extract_boxed(text) or _bare_letter(text)
    if kind == "sql":
        return _sql(text)
    return _short_answer(text)


# ---------------------------------------------------------------- voting keys

_TEXTWRAP = re.compile(r"\\(?:text|mathrm|mathbf|textbf|mbox|texttt)\s*\{([^{}]*)\}")
_PUNCT = re.compile(r"[^\w\s%.\-/:]")
_WS = re.compile(r"\s+")
_ARTICLES = {"a", "an", "the"}
_NUMWORD = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
            "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11",
            "twelve": "12"}
_CONTRACTIONS = {"dont": "do not", "isnt": "is not", "arent": "are not", "cant": "can not",
                 "wont": "will not", "its": "it is", "thats": "that is"}


def _unwrap(s):
    """\\text{C} -> C (nested). Models often box MCQ letters this way."""
    s = str(s)
    for _ in range(3):
        t = _TEXTWRAP.sub(r"\1", s)
        if t == s:
            break
        s = t
    return s


def _num(s):
    """Fold numeric surface forms: 7.0 == 7, 1,200 == 1200, 50% == 50, $50 == 50."""
    t = str(s).strip().lower().replace(",", "").replace("$", "").replace("%", "").strip()
    t = re.sub(r"^[^\d\-+.]+|[^\d]+$", "", t)
    try:
        f = float(t)
    except ValueError:
        return None
    return str(int(f)) if f == int(f) else repr(round(f, 6))


def _base(s):
    s = _unwrap(s).strip().lower()
    s = s.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"').replace("'", "")
    return _WS.sub(" ", _PUNCT.sub(" ", s)).strip().strip(". ")


def _math_key(s):
    t = str(s).strip().rstrip(".")
    t = re.sub(r"\\left|\\right|\\!|\\,|\\;|\\ ", "", t)
    t = t.replace(" ", "").replace("$", "")
    t = re.sub(r"\\text\{([^}]*)\}", r"\1", t).lower()
    return _num(t) or t or None


def _mcq_key(s):
    t = _base(s)
    m = re.match(r"^\(?([a-z])\)?\b", t)
    return (m.group(1).upper() if m else t) or None


def _span_key(s, vqa=False):
    words = _base(s).split()
    if vqa:
        words = [_NUMWORD.get(_CONTRACTIONS.get(w, w), _CONTRACTIONS.get(w, w)) for w in words]
    out = " ".join(w for w in words if w not in _ARTICLES)
    return _num(out) or out or None


_KEY = {"math": _math_key, "mcq": _mcq_key, "span": _span_key,
        "vqa": lambda s: _span_key(s, vqa=True),
        "numeric": lambda s: _num(s) or _base(s) or None,
        "ocr": lambda s: _base(s) or None}


def key(answer, kind="math"):
    """Voting key, or None when there is no answer. A None never counts as a repeat."""
    return None if answer is None else _KEY[kind](answer)


def keyer(q):
    """The key function for one question.

    sql:  the key is the query's result set, so two different queries that return the same rows
          repeat. Computed without the reference query.
    """
    if q.kind == "sql":
        return lambda a: None if a is None else _result_key(q.db, a)
    return lambda a: key(a, q.kind)


# ---------------------------------------------------------------- scoring

def score(answer, q) -> float:
    """Credit for `answer` on question q, by the benchmark's own metric."""
    if answer is None:
        return 0.0
    if q.kind == "math":
        return float(_math_equal(answer, q.answer))
    if q.kind == "mcq":
        p = _unwrap(answer).strip().strip("().").lower()
        m = re.match(r"^([a-z])\b", p)
        return float((m.group(1) if m else p) == str(q.answer).strip().lower())
    if q.kind == "sql":
        pred = _execute(q.db, answer)
        return float(pred is not None and pred == _execute(q.db, q.answer))
    golds = [q.answer] if isinstance(q.answer, str) else list(q.answer)
    return float(_METRIC[q.metric](answer, golds))


def _math_equal(answer, gold):
    """Symbolic equivalence via math_verify; exact key match if it is not installed."""
    try:
        import math_verify
    except ImportError:
        return _math_key(answer) == _math_key(gold)
    try:
        return bool(math_verify.verify(_parse_gold(gold), math_verify.parse(f"\\boxed{{{answer}}}")))
    except Exception:
        return False


@lru_cache(maxsize=None)
def _parse_gold(gold):
    import math_verify

    return math_verify.parse(f"\\boxed{{{gold}}}")


# vision metrics, as each benchmark defines them

def _norm(s):
    s = str(s).lower().strip()
    s = re.sub(r"[‘’“”]", "'", s)
    s = re.sub(r"[.,!?;:]+$", "", s)
    return re.sub(r"\s+", " ", s)


def _lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _anls(pred, golds, tau=0.5):
    """InfoVQA / SlideVQA: normalised Levenshtein similarity, zeroed below tau."""
    p, best = _norm(pred), 0.0
    for g in map(_norm, golds):
        m = max(len(p), len(g))
        best = max(best, 1.0 - _lev(p, g) / m if m else 1.0)
    return best if best >= tau else 0.0


def _vqa(pred, golds):
    """TextVQA / VizWiz: min(#annotators agreeing / 3, 1)."""
    p = _norm(pred)
    return min(sum(_norm(g) == p for g in golds) / 3.0, 1.0)


def _float(s):
    try:
        return float(_norm(s).replace(",", "").replace("$", "").replace("%", "").strip())
    except ValueError:
        return None


def _relaxed(pred, golds, tol=0.05):
    """ChartQAPro: numbers within 5%, otherwise exact match."""
    p, pn = _norm(pred), _float(pred)
    for g in golds:
        gn = _float(g)
        if pn is not None and gn is not None:
            if abs(pn - gn) <= (tol if gn == 0 else tol * abs(gn)):
                return 1.0
        elif p == _norm(g):
            return 1.0
    return 0.0


def _ocr(pred, golds):
    """OCRBench: the reference appears in the reply."""
    p = _norm(pred)
    return float(any(g and (g == p or g in p) for g in map(_norm, golds)))


_METRIC = {"anls": _anls, "vqa": _vqa, "relaxed": _relaxed, "ocr": _ocr}


# SQL: execution against the question's database, read-only and time-limited

def _execute(db, query, timeout=30.0):
    """The set of rows `query` returns, or None if it fails or runs past `timeout` seconds."""
    return _execute_cached(db, query.strip().rstrip(";"), timeout)


@lru_cache(maxsize=4096)
def _execute_cached(db, query, timeout):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    deadline = time.monotonic() + timeout
    con.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
    try:
        return frozenset(con.execute(query).fetchall())
    except Exception:
        return None
    finally:
        con.close()


def _result_key(db, query):
    rows = _execute(db, query)
    if rows is None:
        return None                                          # an error is no answer
    return hashlib.sha1(repr(sorted(map(repr, rows))).encode()).hexdigest()[:16]
