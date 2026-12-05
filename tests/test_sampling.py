"""The model registry reproduces the paper's per-model settings."""
import json
from importlib import resources

from f2r.sampling import model_config

MODELS = [m for m in json.loads(resources.files("f2r").joinpath("models.json").read_text()) if m != "_doc"]


def test_every_model_resolves():
    assert len(MODELS) == 11
    for m in MODELS:
        c = model_config(m)
        assert "/" in c["model"] and c["repair"] > 0


def test_paper_settings():
    q = model_config("qwen3.5-9b")
    assert q["sampling"]["presence_penalty"] == 1.5                      # text and vision
    assert model_config("qwen3.5-9b", math=True)["sampling"]["presence_penalty"] == 0.0
    assert q["chat_template_kwargs"] == {"enable_thinking": True}
    oss = model_config("gpt-oss-120b")
    assert oss["reasoning_effort"] == "high" and oss["sampling"]["top_k"] is None
    assert model_config("qwen3-8b")["repair"] == 10_000                  # 40,960-token context


def test_unregistered_models_use_their_own_defaults():
    assert model_config("org/new-model") == {"model": "org/new-model", "sampling": {},
                                             "chat_template_kwargs": None, "reasoning_effort": None,
                                             "max_model_len": None, "repair": 0}
