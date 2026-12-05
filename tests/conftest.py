import pytest

from f2r.sampling import Completion


class ScriptedSampler:
    """Answers each question by replaying a fixed script, one entry per rollout in rollout order:
    an answer (boxed), None (no answer), or ("cut", answer): the rollout hits the token cap
    unanswered, and a continuation of it answers `answer`."""

    def __init__(self, scripts):
        self.scripts, self.used, self.calls, self.pending = scripts, {q: 0 for q in scripts}, [], {}

    def sample(self, requests):
        self.calls.append(len(requests))
        out = []
        for r in requests:
            q = self._qid(r.messages[0]["content"])
            if r.continue_final:
                out.append(Completion(f" so \\boxed{{{self.pending.pop(q)}}}", "stop", 5))
                continue
            a = self.scripts[q][self.used[q]]
            self.used[q] += 1
            if isinstance(a, tuple):
                self.pending[q] = a[1]
                out.append(Completion("let me think", "length", 10))
            else:
                out.append(Completion("no idea" if a is None else f"so \\boxed{{{a}}}", "stop", 10))
        return out

    def _qid(self, prompt):
        if len(self.scripts) == 1:
            return next(iter(self.scripts))
        return next(q for q in self.scripts if prompt.startswith(f"Q{q}:"))


def quiet(*_):
    pass


@pytest.fixture
def scripted():
    return ScriptedSampler
