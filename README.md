# PhaseEvo

PhaseEvo optimizes the prompts of an LLM program with an evolutionary search. It keeps a small
population of candidate prompts and improves it with LLM-written mutations, applied in three
phases that go from coarse to fine:

1. **Feedback** rewrites a prompt from its own failing examples and the metric's feedback on them.
2. **Group / cross-over** recombines prompts already in the population, while keeping it diverse.
3. **Semantic** paraphrases prompts to refine their wording.

A phase lasts as long as it keeps raising the best score, then the next one starts. It implements
[arXiv:2402.11347](https://arxiv.org/abs/2402.11347), first posted as "PhaseEvo: Towards Unified In-Context
Prompt Optimization for Large Language Models" and since retitled "SEE: Strategic Exploration and
Exploitation for Cohesive In-Context Prompt Optimization".

The core library has **no dependencies**. Bring any `str -> str` function as your LM. DSPy is an optional extra.

## Installation

```bash
pip install phaseevo            # core
pip install "phaseevo[dspy]"    # DSPy optimizer (DSPy >= 3.5)
pip install "phaseevo[litellm]" # pass a model name such as "openai/gpt-4.1" as the reflection LM
```

## Quick start

```python
import phaseevo


def task_lm(text: str) -> str: ...  # your model
def metric(example, output):  # a score, or (score, feedback)
    ok = output.strip() == example["answer"]
    return float(ok), "Correct." if ok else f"Expected {example['answer']}."


result = phaseevo.optimize(
    seed_candidate={"prompt": "Answer the question."},
    trainset=train,
    valset=val,
    adapter=phaseevo.PromptAdapter(task_lm, metric),
    reflection_lm="openai/gpt-4.1",  # or any str -> str callable
    max_metric_calls=500,
)
print(result.best_score, result.best_candidate["prompt"])
```

[`examples/quickstart.py`](examples/quickstart.py) runs offline with a toy LM.

### With DSPy

```python
import dspy
from phaseevo.adapters.dspy import PhaseEvo


def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    ok = gold.answer == pred.answer
    return dspy.Prediction(score=float(ok), feedback="Correct." if ok else f"Expected {gold.answer}.")


optimizer = PhaseEvo(metric, reflection_lm=dspy.LM("openai/gpt-4.1", temperature=1.0), auto="medium")
optimized = optimizer.compile(program, trainset=train, valset=val)
```

PhaseEvo only changes instructions. Demos, signatures and program structure are left alone, so you can
combine it with DSPy's few-shot optimizers. Metrics written for `dspy.GEPA` work unchanged. If the metric
takes `pred_name` and `pred_trace`, PhaseEvo asks it for feedback on each predictor separately.

### Your own system

Implement two methods and pass the object as `adapter`:

```python
class MyAdapter:
    def evaluate(self, candidate: dict[str, str], batch, capture_traces=False) -> list[phaseevo.Rollout]: ...
    def make_reflective_dataset(self, candidate, batch, rollouts, component) -> list[dict]: ...
```

`evaluate` runs the candidate on each example and returns a `Rollout(score, feedback, error, trace)`.
`make_reflective_dataset` turns failing rollouts into records the reflection LM reads. This is the same
shape as GEPA's adapter.

## How the budget works

`max_metric_calls` counts rollouts, meaning one example scored by one candidate. It is a hard cap: PhaseEvo
never starts an evaluation that wouldn't fit. Each round draws `feedback_batch_size` training examples
(12 by default). Every proposal has to beat its parent on those examples, and the best `max_promotions`
(1 by default) then get a full validation pass. Reflection calls are not metric calls. To cap them, set
`max_reflection_calls`.

To approximate the original paper's schedule, use `feedback_batch_size=0, max_promotions=0,
population_size=8, init_population_size=8, max_rounds=10, selection="topk", feedback_retries=0,
cycle_phases=False`.

[docs/design.md](docs/design.md) covers the algorithm, the stop rules, and how this implementation differs from the paper.

## Development

```bash
uv sync --all-extras --group dev
uv run ruff check && uv run ruff format --check && uv run mypy && uv run pytest
```

The tests need no network and no API keys.

## Citation

If you use PhaseEvo, please cite the paper (see [CITATION.cff](CITATION.cff)):

```bibtex
@article{cui2024see,
  title   = {SEE: Strategic Exploration and Exploitation for Cohesive In-Context Prompt Optimization},
  author  = {Cui, Wendi and Li, Zhuohang and Sun, Hao and Lopez, Damien and Das, Kamalika and Malin, Bradley and Kumar, Sricharan and Zhang, Jiaxin},
  journal = {arXiv preprint arXiv:2402.11347},
  year    = {2024}
}
```

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and [SECURITY.md](SECURITY.md).
Licensed under [Apache-2.0](LICENSE).
