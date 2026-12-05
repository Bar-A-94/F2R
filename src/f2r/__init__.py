"""First-to-Repeat sampling: draw answers one at a time and stop at the first repeat.

    import f2r
    f2r.f2r(["12", "7", "12"])                 # -> ("12", 3)
    f2r.theory.expected_cost([.5, .3, .2])     # -> 2.8, exactly

    from f2r.sampling import VLLMSampler
    f2r.solve(VLLMSampler("Qwen/Qwen3-4B"), "What is 17 * 23?")

Baselines and ablations live in `f2r.decide`; the offline evaluator in `f2r.evaluate`.
"""
from . import decide, evaluate, theory
from .data import Question, load_benchmark
from .decide import f2r, m_repeat
from .method import run, solve

__version__ = "0.1.0"
