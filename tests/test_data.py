"""The benchmark manifest pins every paper input; loading from the Hub reproduces them exactly."""
import pytest

from f2r.data import load_benchmark, mcq_prompt, paper_benchmarks

TEXT = ["aime24", "aime25", "hmmt25", "brumo25", "gpqa", "mmlupro", "supergpqa", "musr", "medqa"]
VISION = ["infovqa", "textvqa", "ocrbench", "chartqapro", "slidevqa", "vizwiz"]
SQL = ["bird"]
SIZES = {"slidevqa": 50, "bird": 100, **{b: 30 for b in TEXT[:4]},
         **{b: 50 for b in TEXT[4:]}, **{b: 100 for b in VISION if b != "slidevqa"}}


def test_manifest_is_complete_and_pinned():
    specs = paper_benchmarks()
    assert set(specs) == set(TEXT + VISION + SQL)
    for name, s in specs.items():
        assert len(s["revision"]) == 40, name                         # a commit, not a branch
        n = len(s["items"]) if s["format"] == "gpqa" else len(s["ids"])
        assert n == len(s["sha256"]) == SIZES[name], name
        inputs = set(zip(s["sha256"], s.get("image_sha256", s["sha256"])))
        assert len(inputs) == n, name                                 # no duplicated questions
        if name in VISION:
            assert len(s["image_sha256"]) == n and s["metric"], name


def test_mcq_prompt_format():
    assert mcq_prompt(" Which? ", ["x", "y"]) == "Which?\nA. x\nB. y\nAnswer with the option letter only."


@pytest.mark.network
@pytest.mark.parametrize("name", [b for b in TEXT + VISION + SQL if b != "gpqa"])
def test_hub_matches_paper(name):
    qs = load_benchmark(name)                                         # raises on any hash mismatch
    assert len(qs) == SIZES[name]
    assert all(q.answer not in ("", "None", ()) for q in qs)
    assert all((q.image is not None) == (name in VISION) for q in qs)
