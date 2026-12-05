"""Pool I/O and the extra signals for CISC and DSC."""
import json
import math

import pytest

from conftest import quiet
from f2r.data import Question
from f2r.generate import (_p_true, _parse_order, continuation, generate, load_confidence, messages,
                          load_pool, rank_difficulty)
from f2r.sampling import Completion


def test_continuation_uses_the_form_the_template_renders():
    class Template:                      # stands in for a tokenizer whose template rewrites <think>
        def __init__(self, form):
            self.form = form

        def apply_chat_template(self, msgs, tokenize, continue_final_message, **kw):
            if msgs[-1]["content"] != self.form:
                raise ValueError("final message does not appear in the chat")

    class S:
        def __init__(self, form):
            self.tokenizer = Template(form)

    m = [{"role": "user", "content": "q"}]
    raw = "R\n\n</think>\n\nA"
    assert continuation(S("<think>\nR\n</think>\n\nA"), m, raw)[-1]["content"] == "<think>\nR\n</think>\n\nA"
    assert continuation(S("<think>R\n\n</think>A"), m, raw)[-1]["content"] == "<think>R\n\n</think>A"
    assert continuation(object(), m, "plain answer")[-1]["content"] == "plain answer"


def test_parse_order_takes_last_complete_permutation():
    assert _parse_order("thinking about 1 and 2...\n3,1,2", 3) == [2, 0, 1]
    assert _parse_order("2, 1\n", 3) is None
    assert _parse_order("1,1,2,3", 3) == [0, 1, 2]


def test_p_true():
    assert _p_true([{"1": math.log(0.3), "0": math.log(0.1)}]) == pytest.approx(0.75)
    assert _p_true([{"x": 0.0}]) is None


def test_generate_resumes_and_pool_is_in_rollout_order(tmp_path, scripted):
    qs = [Question("0", "Q0: ?", "1", "math")]
    path = str(tmp_path / "pool.jsonl")
    generate(scripted({"0": ["1", "2"]}), qs, 2, path, log=quiet)
    s = scripted({"0": ["3", "1"]})
    generate(s, qs, 4, path, log=quiet)                     # only rollouts 2, 3 are new
    assert sum(s.calls) == 2
    lines = open(path).read().splitlines()
    lines[0], lines[3] = lines[3], lines[0]                           # file order != rollout order
    open(path, "w").write("\n".join(lines) + "\n")
    assert load_pool(path) == {"0": (["1", "2", "3", "1"], [1.0, 0.0, 0.0, 1.0], [10] * 4)}


def test_messages_carry_instruction_and_image():
    assert messages(Question("0", "2+2?", "4", "math"))[0]["content"].endswith("\\boxed{}.")
    v = messages(Question("0", "What color?", ("red",), "vqa", "vqa", image=b"png"))[0]["content"]
    assert v[0]["image_url"]["url"] == "data:image/png;base64,cG5n"
    assert v[1]["text"] == "What color?\nAnswer the question using a single word or phrase."
    assert messages(Question("0", "schema + question", "SELECT 1", "sql"))[0]["content"] == "schema + question"


def test_load_pool_keeps_surface_keys(tmp_path, scripted):
    qs = [Question("0", "Q0: ?", "0.5", "math")]
    path = str(tmp_path / "pool.jsonl")
    generate(scripted({"0": ["1/2", "0.5", "3"]}), qs, 3, path, log=quiet)
    assert load_pool(path)["0"][0] == ["1/2", "0.5", "3"]


def test_load_confidence_imputes_median_and_leaves_unasked_out(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text("".join(json.dumps({"qid": "0", "rollout": i, "verbal": v}) + "\n"
                         for i, v in enumerate([0.2, None, 0.8, 0.6])))
    pool = {"0": (["a"] * 6, [1.0] * 6)}
    assert load_confidence(str(p), pool) == {"0": [0.2, 0.6, 0.8, 0.6, None, None]}


def test_rank_difficulty():
    qs = [Question(str(i), f"question {i}", "", "math") for i in range(4)]

    class Ranker:                                                     # always orders by true index
        def sample(self, reqs):
            outs = []
            for r in reqs:
                lines = r.messages[0]["content"].split("\n")
                shown = [int(l.split("question ")[1]) for l in lines if ". question " in l]
                order = sorted(range(len(shown)), key=lambda j: shown[j])
                outs.append(Completion(",".join(str(j + 1) for j in order)))
            return outs

    d = rank_difficulty(Ranker(), qs, batch=4, repeats=3)
    assert d == {"0": 0.0, "1": 1 / 3, "2": 2 / 3, "3": 1.0}


def test_cli_evaluate_on_a_tiny_pool(tmp_path, scripted, capsys):
    from f2r.cli import main

    qs = [Question(str(i), f"Q{i}: ?", "1", "math") for i in range(2)]   # too few for a hardest third
    path = str(tmp_path / "pool.jsonl")
    generate(scripted({q.qid: ["1", "2", "1", "1"] for q in qs}), qs, 4, path, log=quiet)
    main(["evaluate", path, "--perms", "5", "--json", str(tmp_path / "t.json")])
    assert "F2R (m=2)" in capsys.readouterr().out
    assert set(json.load(open(tmp_path / "t.json"))) == {"all"}
