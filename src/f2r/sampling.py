"""Model backends and the paper's per-model settings.

    VLLMSampler    vLLM in-process: no server to start.
    OpenAISampler  any OpenAI-compatible endpoint (vllm serve, SGLang, ...).
    model_config   a short name ("qwen3.5-9b") -> its Hub id and the exact settings the paper used.

Settings not given fall back to the model's generation_config.json: the ones it was tuned for.

Every request carries its own seed. Without one, identical prompts that land in the same batch
can come back byte-identical, and "64 rollouts" silently become a few samples repeated.
"""
from __future__ import annotations

import asyncio
import json
import zlib
from dataclasses import dataclass, field
from importlib import resources
from typing import Protocol

MAX_TOKENS = 30_000          # the paper's generation cap; `repair` continues past it


def model_config(name: str, math: bool = False) -> dict:
    """Hub id + sampler settings for a registered model, or for any Hub id (its own defaults)."""
    models = json.loads(resources.files("f2r").joinpath("models.json").read_text())
    m = models.get(name.lower(), {"hf": name, "sampling": {}, "repair": 0})
    kwargs = {}
    if m.get("thinking"):
        kwargs["enable_thinking"] = True
    return {"model": m["hf"], "sampling": m["sampling"] | (m.get("math", {}) if math else {}),
            "chat_template_kwargs": kwargs or None, "reasoning_effort": m.get("reasoning_effort"),
            "max_model_len": m.get("max_model_len"), "repair": m["repair"]}


def seed_for(qid: str, rollout: int, base: int = 0) -> int:
    return zlib.crc32(f"{base}|{qid}|{rollout}".encode()) & 0x7FFFFFFF


@dataclass
class Request:
    messages: list[dict]
    seed: int
    max_tokens: int | None = None        # None: the sampler's default
    continue_final: bool = False         # extend the last (assistant) message instead of replying
    regex: str | None = None             # constrain the output to this pattern
    logprobs: int = 0                    # top-k logprobs per generated token


@dataclass
class Completion:
    text: str
    finish_reason: str | None = None
    tokens: int | None = None
    top_logprobs: list[dict[str, float]] = field(default_factory=list)   # per generated token


class Sampler(Protocol):
    def sample(self, requests: list[Request]) -> list[Completion]: ...


def user(prompt: str) -> list[dict]:
    return [{"role": "user", "content": prompt}]


# ---------------------------------------------------------------- vLLM in-process

class VLLMSampler:
    def __init__(self, model: str, tp: int = 1, max_tokens: int = MAX_TOKENS, max_model_len: int | None = None,
                 sampling: dict | None = None, chat_template_kwargs: dict | None = None,
                 reasoning_effort: str | None = None, **llm_kwargs):
        from vllm import LLM

        self.llm = LLM(model=model, tensor_parallel_size=tp, max_model_len=max_model_len, **llm_kwargs)
        self.base = self.llm.get_default_sampling_params()       # the model's generation_config
        self.base.max_tokens = max_tokens
        for k, v in (sampling or {}).items():
            setattr(self.base, k, -1 if k == "top_k" and v is None else v)
        self.chat_kwargs = (chat_template_kwargs or {}) | (
            {"reasoning_effort": reasoning_effort} if reasoning_effort else {}) or None
        self.tokenizer = self.llm.get_tokenizer()

    def _params(self, r: Request):
        p = self.base.clone()
        p.seed = r.seed
        if r.max_tokens:
            p.max_tokens = r.max_tokens
        if r.logprobs:
            p.logprobs = r.logprobs
        if r.regex:
            from vllm.sampling_params import StructuredOutputsParams

            p.structured_outputs = StructuredOutputsParams(regex=r.regex)
        return p

    def sample(self, requests: list[Request]) -> list[Completion]:
        out: list[Completion | None] = [None] * len(requests)
        for cont in (False, True):                                 # the flag is per call in vLLM
            idx = [i for i, r in enumerate(requests) if r.continue_final == cont]
            if not idx:
                continue
            res = self.llm.chat([requests[i].messages for i in idx],
                                sampling_params=[self._params(requests[i]) for i in idx],
                                chat_template_kwargs=self.chat_kwargs,
                                add_generation_prompt=not cont, continue_final_message=cont,
                                use_tqdm=len(idx) > 32)
            for i, o in zip(idx, res):
                g = o.outputs[0]
                tops = [{lp.decoded_token: lp.logprob for lp in step.values()} for step in (g.logprobs or [])]
                out[i] = Completion(g.text, g.finish_reason, len(g.token_ids), tops)
        return out


# ---------------------------------------------------------------- OpenAI-compatible server

class OpenAISampler:
    def __init__(self, model: str, base_url: str, api_key: str = "EMPTY", max_tokens: int = MAX_TOKENS,
                 concurrency: int = 256, sampling: dict | None = None,
                 chat_template_kwargs: dict | None = None, reasoning_effort: str | None = None):
        self.client_kwargs = dict(base_url=base_url, api_key=api_key, timeout=3600, max_retries=3)
        self.model, self.max_tokens, self.concurrency = model, max_tokens, concurrency
        sampling = {k: (-1 if k == "top_k" and v is None else v) for k, v in (sampling or {}).items()}
        self.top = {k: sampling.pop(k) for k in ("temperature", "top_p") if k in sampling}
        self.extra = sampling                                       # top_k, min_p, penalties
        if chat_template_kwargs:
            self.extra["chat_template_kwargs"] = chat_template_kwargs
        if reasoning_effort:                                        # gpt-oss: a top-level field
            self.extra["reasoning_effort"] = reasoning_effort

    @property
    def tokenizer(self):
        """The served model's tokenizer, for its chat template (loaded on first use)."""
        if not hasattr(self, "_tokenizer"):
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model)
        return self._tokenizer

    @property
    def chat_kwargs(self):
        return self.extra.get("chat_template_kwargs")

    async def _one(self, client, sem, r: Request) -> Completion:
        extra = {"seed": r.seed, **self.extra}
        if r.continue_final:
            extra |= {"continue_final_message": True, "add_generation_prompt": False}
        if r.regex:
            extra["structured_outputs"] = {"regex": r.regex}
        kw = {"logprobs": True, "top_logprobs": r.logprobs} if r.logprobs else {}
        async with sem:
            res = await client.chat.completions.create(
                model=self.model, messages=r.messages, max_tokens=r.max_tokens or self.max_tokens,
                extra_body=extra, **self.top, **kw)
        c = res.choices[0]
        # A server with a reasoning parser splits the trace off; put it back so the text is the
        # whole generation, as vLLM in-process returns it.
        reasoning = getattr(c.message, "reasoning_content", None) or ""
        text = (reasoning + "\n" + (c.message.content or "")) if reasoning else (c.message.content or "")
        tops = [{t.token: t.logprob for t in step.top_logprobs}
                for step in (c.logprobs.content if c.logprobs and c.logprobs.content else [])]
        return Completion(text, c.finish_reason, res.usage.completion_tokens if res.usage else None, tops)

    def sample(self, requests: list[Request]) -> list[Completion]:
        from openai import AsyncOpenAI

        async def run():                       # one client per event loop: asyncio.run makes a new one
            async with AsyncOpenAI(**self.client_kwargs) as client:
                sem = asyncio.Semaphore(self.concurrency)
                return await asyncio.gather(*[self._one(client, sem, r) for r in requests])
        return asyncio.run(run())


def make_sampler(model: str, server: str | None = None, tp: int = 1, max_model_len: int | None = None,
                 **kw) -> Sampler:
    """A running server if `server` is given, else vLLM in-process (where tp / max_model_len apply)."""
    if server:
        return OpenAISampler(model, server, **kw)
    return VLLMSampler(model, tp=tp, max_model_len=max_model_len, **kw)
