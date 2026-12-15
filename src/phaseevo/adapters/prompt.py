"""Optimize one plain prompt for any ``str -> str`` task model."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from phaseevo.adapter import Candidate, Rollout

#: A metric returns a score, or ``(score, feedback)``.
Metric = Callable[[Any, str], "float | tuple[float, str]"]


class PromptAdapter:
    """Run ``task_lm(render(prompt, example))`` and score the output with ``metric(example, output)``.

    Examples are dicts with an ``"input"`` key by default; pass ``render`` for anything else.
    A task model or metric that raises scores ``failure_score`` for that example. The
    reflection LM sees each failing example as is, without its ``"answer"`` key, which it
    sees as ``Expected``; a dict holding only ``"input"`` is shown as that input.
    """

    def __init__(
        self,
        task_lm: Callable[[str], str],
        metric: Metric,
        render: Callable[[str, Any], str] | None = None,
        component: str = "prompt",
        failure_score: float = 0.0,
        num_threads: int = 1,
    ):
        self.task_lm = task_lm
        self.metric = metric
        self.render = render or (lambda prompt, example: f"{prompt}\n\n{example['input']}")
        self.component = component
        self.failure_score = failure_score
        self.num_threads = num_threads

    def describe(self, component: str) -> str:
        return "A prompt prepended to each task input; the model's reply is scored."

    def _run(self, prompt: str, example: Any) -> Rollout:
        try:
            output = self.task_lm(self.render(prompt, example))
        except Exception as exc:
            return Rollout(self.failure_score, error=f"{type(exc).__name__}: {exc}")
        try:
            scored = self.metric(example, output)
        except Exception as exc:
            return Rollout(self.failure_score, error=f"metric: {type(exc).__name__}: {exc}", trace=output)
        score, feedback = scored if isinstance(scored, tuple) else (scored, None)
        return Rollout(float(score), feedback, trace=output)

    def evaluate(self, candidate: Candidate, batch: Sequence[Any], capture_traces: bool = False) -> list[Rollout]:
        prompt = candidate[self.component]
        if self.num_threads == 1:
            return [self._run(prompt, x) for x in batch]
        with ThreadPoolExecutor(self.num_threads) as pool:
            return list(pool.map(lambda x: self._run(prompt, x), batch))

    def make_reflective_dataset(
        self, candidate: Candidate, batch: Sequence[Any], rollouts: Sequence[Rollout], component: str
    ) -> list[dict[str, Any]]:
        records = []
        for example, r in zip(batch, rollouts, strict=True):
            record = {"Input": _shown_input(example), "Generated Output": r.trace, "Score": r.score}
            if isinstance(example, dict) and "answer" in example:
                record["Expected"] = example["answer"]
            if r.feedback:
                record["Feedback"] = r.feedback
            records.append(record)
        return records


def _shown_input(example: Any) -> Any:
    """The example without its answer. Not re-rendered: a template ``render`` with an empty prompt drops the input."""
    if not isinstance(example, dict):
        return example
    shown = {k: v for k, v in example.items() if k != "answer"}
    return shown["input"] if set(shown) == {"input"} else shown
