<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f2027,50:203a43,100:2c5364&height=190&section=header&text=First-to-Repeat%20Sampling%20%F0%9F%94%81&fontSize=46&fontColor=ffffff&fontAlignY=36&animation=fadeIn&desc=Adaptive%20Majority%20Voting%20at%20a%20Fraction%20of%20the%20Cost&descSize=15&descAlignY=58" width="100%" />

<a href="https://2027.eacl.org/"><img src="https://2027.eacl.org/assets/images/logos/eacl_2027_logo.png" width="200" alt="EACL 2027" /></a>

**EACL 2027 · Main Conference**

**Bar Alon<sup>1</sup> · Din Alon<sup>2</sup> · Lior Wolf<sup>1</sup>**<br/>
<sub><sup>1</sup>Blavatnik School of Computer Science, Tel Aviv University · <sup>2</sup>Department of Electrical and Computer Engineering, Technion</sub>

<br/>

<img src="https://img.shields.io/badge/Paper-coming%20soon-30363d?style=for-the-badge&logo=bookstack&logoColor=white" />
<img src="https://img.shields.io/badge/arXiv-coming%20soon-30363d?style=for-the-badge&logo=arxiv&logoColor=B31B1B" />
<img src="https://img.shields.io/badge/Python-3.10+-30363d?style=for-the-badge&logo=python&logoColor=FFD43B" />
<img src="https://img.shields.io/badge/License-MIT-30363d?style=for-the-badge" />

</div>

<br/>

> [!NOTE]
> **Majority voting pays its full budget on every question, even when the model keeps giving the same answer.**
> **First-to-repeat sampling (F2R)** draws rollouts one at a time and stops the moment some answer appears twice. No threshold, no confidence estimate, no training. It stops after **2.64 rollouts** and recovers **79.5%** of majority voting's gain over pass@1, at **4% of its cost**.

<p align="center">
  <img src="assets/figure1.png" width="480" alt="First-to-repeat sampling overview" />
  <br/>
  <sub><b>Figure 1.</b> Rollouts are drawn one at a time until an answer appears twice, and that answer is returned. Here the third rollout repeats the first, so F2R stops after three, while majority voting draws all 64 regardless.</sub>
</p>

## 🔁 First-to-repeat sampling

Self-consistency samples a fixed budget of *N* rollouts (typically 32 to 64) per question and returns the most frequent answer. But modern models have **extremely peaked answer distributions**: the median question produces only one or two distinct answers across 64 rollouts. Most of that budget buys copies.

F2R lets the question set its own budget:

1. 🎲 **Sample** one rollout at a time.
2. 👀 **Watch** for an answer that has already been seen.
3. 🛑 **Stop at the first repeat** and return it.

Two rollouts suffice when the model is confident; a spread of candidates automatically buys more. A rollout with no parseable answer costs a draw but never forms a repeat.

The rule is:

- **Bounded:** among any *n* + 1 rollouts some answer must repeat.
- **Anytime:** it can be capped at any budget, returning the plurality so far.
- **Batchable:** drawing *b* rollouts at a time returns the same answer as drawing one at a time, so it trades sequential rounds for parallelism without touching accuracy.

**The *m*-th repeat.** Stopping when some answer reaches *m* votes (F2R is *m* = 2) traces a cost-accuracy curve toward majority voting. A single integer spans the range from the cheapest useful rule to full majority accuracy: at **m = 5** it is on par with 64-vote majority voting using **11% of its rollouts**.

## 📐 Theory

Unlike threshold and window heuristics, F2R is exactly analysable. Embedding sampling in a Poisson process gives its output law and expected cost as one-dimensional integrals:

```math
\Pr(\mathrm{F2R}=a_i) = \int_0^\infty \frac{p_i^2\,t}{1+p_i t}\, e^{-t} \prod_j (1+p_j t)\, dt,
\qquad
\mathbb{E}[T] = \int_0^\infty e^{-t} \prod_j (1+p_j t)\, dt
```

- 💰 **Cost.** $\mathbb{E}[T] \le 2/\sqrt{P_2}$, where $P_2 = \sum_i p_i^2$ is the chance two rollouts agree, as in the birthday problem.
- 📉 **Geometric tail.** $\Pr(T > k) \le (1-P_2)^{k-1}$, so a budget cap is never really binding.
- 🤝 **Agreement with majority voting.** F2R returns the modal answer with probability at least $\max\{p_1^2(3-2p_1),\ 1-3\rho(1-p_1)/p_1\}$, with $\rho = p_2/p_1$.
- 🎯 **Where the gap lives.** The accuracy gap to majority voting factorizes into *how often the two rules disagree* times *how much it costs when they do*. Empirically they move in opposite directions: the rules diverge most often where diverging matters least.

## 📊 Results

15 benchmarks (math competitions, knowledge, medicine, reasoning and vision), 8 open-weight models from 4B to 120B (Qwen3, Qwen3.5, DeepSeek, gpt-oss), 96 model–benchmark pairs, 4,405 questions, 64 rollouts each. Every method is re-aggregated from the same rollouts.

### F2R beats every method at matched budget

| *m* | rollouts | **F2R<sub>m</sub>** | Majority | CISC-V | CISC-P | DSC |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 2 | 2.64 | **79.82** | 78.20 | 77.90 | 78.21 | 78.53 |
| 3 | 4.14 | **80.37** | 79.44 | 78.96 | 79.24 | 80.07 |
| 5 | 7.10 | **80.72** | 79.94 | 79.87 | 80.03 | 80.63 |
| 10 | 14.10 | 80.88 | 80.49 | 80.70 | 80.65 | **80.89** |
| — | 64.00 | | 80.89 *(MAJ<sub>64</sub>)* | | | |

A single rollout scores 75.67 and 64-vote majority voting 80.89. F2R recovers 4.15 of those 5.22 points with 2.64 rollouts; majority voting with **three** rollouts recovers only 2.53. Adaptive-Consistency needs 11.41 rollouts at its published default and ESC needs 4.39; F2R needs no hyperparameter at all.

<p align="center">
  <img src="assets/figure2.png" width="100%" alt="Accuracy against rollouts spent, per model and domain" />
  <br/>
  <sub><b>Figure 2.</b> Accuracy against rollouts spent, for each model and each domain within it, with no averaging across either. F2R is the leftmost point of every frontier.</sub>
</p>

### The harder the question, the bigger the win

| | Middle third: rollouts | accuracy | Hardest third: rollouts | accuracy |
|---|:-:|:-:|:-:|:-:|
| pass@1 | 1.00 | 94.43 | 1.00 | 33.40 |
| **F2R** | **2.14** | **98.89** | **3.85** | **43.05** |
| MAJ<sub>3</sub> | 3.00 | 98.56 | 3.00 | 37.73 |
| MAJ<sub>4</sub> | 4.00 | 98.83 | 4.00 | 39.46 |
| MAJ<sub>64</sub> | 64.00 | 99.68 | 64.00 | 46.46 |

The easiest third is already solved by a single rollout (100%). On the hardest third, F2R spends fewer rollouts than MAJ<sub>4</sub> and scores 3.6 points higher.

### Frontier models and open-ended outputs

| | Frontier models<sup>†</sup>: rollouts | accuracy | BIRD text-to-SQL: rollouts | accuracy |
|---|:-:|:-:|:-:|:-:|
| pass@1 | 1.00 | 88.63 | 1.00 | 59.24 |
| **F2R** | **2.27** | **93.14** | **2.37** | **61.08** |
| MAJ<sub>3</sub> | 3.00 | 92.68 | 3.00 | 60.75 |
| F2R, *m* = 5 | 5.86 | 93.54 | 6.36 | 61.65 |
| MAJ<sub>64</sub> | 64.00 | 93.59 | 64.00 | 62.33 |

<sub><sup>†</sup> Qwen3.8-27B, Qwen3.8-Flash-Next and GLM-5.3-Flash. On BIRD, two queries repeat when they return the same result set: models write ~37 distinct SQL strings per question that execute to only ~2.2 distinct results.</sub>

### Ablation: any pair counts

| Stopping pair | rollouts | vs. majority at same budget |
|---|:-:|:-:|
| First two only | 15.56 | +0.13 |
| Aligned pair (ESC, *w* = 2) | 4.39 | +0.72 |
| Adjacent pair | 3.60 | +1.25 |
| **Any pair (F2R)** | **2.64** | **+1.62** |

Accepting a repeat *anywhere* in the sequence is what buys the efficiency, not accepting one at all.

## 🗂️ Project structure

```
F2R/
│
├── src/f2r/                    # Core library
│   ├── method.py               # F2R, batched, stops exactly at the m-th repeat
│   ├── decide.py               # Every stopping rule, as a plain function of an answer sequence
│   ├── evaluate.py             # Offline evaluator: all rules on a rollout pool, matched budgets
│   ├── theory.py               # Exact expected cost, tail and output law of the m-th repeat rule
│   ├── generate.py             # Rollout pools, plus the signals CISC and DSC need
│   ├── sampling.py             # Model backends: vLLM in-process or any OpenAI-compatible server
│   ├── compare.py              # Answer extraction and scoring: math, MCQ, VQA, SQL execution
│   ├── data.py                 # Benchmarks from the Hugging Face Hub, verified against the paper
│   ├── cli.py                  # The `f2r` command
│   ├── models.json             # The paper's models and their sampling settings
│   └── benchmarks.json         # The paper's benchmarks, pinned to exact revisions
│
├── tests/                      # Test suite
├── scripts/                    # Benchmark manifest and a GPU smoke test
└── pyproject.toml
```

## ⚙️ Setup

Requires **Python 3.10+**.

```bash
git clone https://github.com/Bar-A-94/F2R.git && cd F2R
pip install -e ".[vllm]"        # in-process vLLM backend
pip install -e ".[server]"      # or: any OpenAI-compatible server
```

## 🚀 Usage

<details open>
<summary><b>1️⃣ Run F2R on a model and benchmark</b></summary>

<br/>

```bash
f2r run --model qwen3.5-9b --bench aime25                    # F2R (m = 2)
f2r run --model qwen3.5-9b --bench gpqa --m 5                # stop at the 5th repeat
f2r run --model Qwen/Qwen3-4B --bench aime25                 # any Hugging Face model
f2r run --model gpt-oss-20b --bench aime25 --server http://localhost:8000/v1   # a running server
```

</details>

<details open>
<summary><b>2️⃣ Reproduce the comparison against the baselines</b></summary>

<br/>

Generate 64 rollouts once, then score every stopping rule on the same pool:

```bash
f2r generate   --model qwen3.5-9b --bench aime25 --k 64      # results/qwen3.5-9b_aime25.jsonl
f2r confidence --model qwen3.5-9b --bench aime25             # optional: enables CISC
f2r rank       --model qwen3.5-9b --bench aime25             # optional: enables DSC
f2r evaluate results/qwen3.5-9b_aime25.jsonl                 # every rule, matched budgets, CIs
```

</details>

<details open>
<summary><b>3️⃣ From Python</b></summary>

<br/>

```python
import f2r
from f2r.sampling import VLLMSampler

f2r.f2r(["12", "7", "12"])                                   # ('12', 3): answer, rollouts used
f2r.theory.expected_cost([.5, .3, .2], m=2)                  # 2.8, exactly
f2r.solve(VLLMSampler("Qwen/Qwen3-4B"), "What is 17 * 23?")  # (answer, rollouts used)
```

</details>

> [!TIP]
> `m` is the only knob, and it is optional. **m = 2** (F2R) is the cheapest useful rule; **m = 5** is on par with 64-vote majority voting at 11% of the cost.

## 📝 Citation

```bibtex
Coming soon.
```

## 💬 Contact

Questions? Open an [issue](../../issues) or reach out.

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:2c5364,50:203a43,100:0f2027&height=100&section=footer" width="100%" />
