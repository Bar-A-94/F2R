"""Answer extraction, voting keys and scoring, per answer kind."""
import sqlite3

import pytest

from f2r.compare import extract, extract_boxed, key, keyer, score
from f2r.data import Question


def q(answer, kind, **kw):
    return Question("0", "", answer, kind, **kw)


def test_extract_last_balanced_box():
    assert extract_boxed(r"first \boxed{1}, final \boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    assert extract_boxed(r"cut off \boxed{\frac{1}{") is None
    assert extract_boxed("no box") is None and extract_boxed(None) is None


def test_extract_by_kind():
    assert extract("<think>A or B?</think>\n(B)", "mcq") == "B"           # bare letter, no box
    assert extract("<think>A or B?</think>\nI think B is right", "mcq") is None
    assert extract("<think>...</think>The answer is: Paris.", "vqa") == "Paris"
    assert extract("<think>```sql\nSELECT 0```</think>\n```sql\nSELECT 1;\n```", "sql") == "SELECT 1;"


@pytest.mark.parametrize("a,b", [("7", "7.0"), ("1,200", "1200"), ("50\\%", "50"), ("\\$50", "50"),
                                 ("\\left(1,2\\right)", "(1, 2)"), ("x.", "x")])
def test_math_keys_fold_surface_forms(a, b):
    assert key(a, "math") == key(b, "math")


@pytest.mark.parametrize("a", ["B", "(B)", "b", "\\text{B}", "\\textbf{(B)}", "B. 42", "B)"])
def test_mcq_keys(a):
    assert key(a, "mcq") == "B"


@pytest.mark.parametrize("kind,a,b", [("span", "The Butler", "butler"), ("vqa", "two dogs", "2 dogs"),
                                      ("vqa", "don't", "do not"), ("numeric", "$1,200", "1200"),
                                      ("ocr", "Hello  World", "hello world")])
def test_vision_keys(kind, a, b):
    assert key(a, kind) == key(b, kind)


def test_no_answer_is_none():
    assert key(None) is None


def test_scoring():
    assert score("\\frac{1}{2}", q("0.5", "math")) == 1.0
    assert score("\\frac{1}{3}", q("0.5", "math")) == 0.0
    assert score("\\text{C}", q("C", "mcq")) == 1.0
    assert score(None, q("C", "mcq")) == 0.0
    assert score("navy", q(("navy",) * 2 + ("naval",) * 8, "vqa", metric="vqa")) == pytest.approx(2 / 3)
    assert score("1260", q(("1200",), "numeric", metric="relaxed")) == 1.0                # within 5%
    assert score("autmatic doors", q(("automatic doors",), "span", metric="anls")) > 0.9


def test_math_keys_are_surface_forms():
    assert keyer(q("", "math"))("1/2") != keyer(q("", "math"))("0.5")


def test_sql_keys_are_result_sets(tmp_path):
    db = str(tmp_path / "t.sqlite")
    con = sqlite3.connect(db)
    con.executescript("CREATE TABLE t (x INT); INSERT INTO t VALUES (1), (2), (3);")
    con.commit()
    con.close()
    k = keyer(q("SELECT x FROM t WHERE x > 1", "sql", db=db))
    assert k("SELECT x FROM t WHERE x >= 2") == k("SELECT x FROM t WHERE x IN (3, 2)")
    assert k("SELECT x FROM t") != k("SELECT x FROM t WHERE x > 1")
    assert k("SELECT nope FROM t") is None                                              # error = no answer
    assert score("SELECT x FROM t WHERE x <> 1", q("SELECT x FROM t WHERE x > 1", "sql", db=db)) == 1.0
