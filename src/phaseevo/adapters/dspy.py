"""DSPy integration: optimize the instructions of a DSPy program's predictors.

``pip install 'phaseevo[dspy]'``. Use :class:`PhaseEvo` as a DSPy optimizer, or
:class:`DSPyAdapter` with :func:`phaseevo.optimize` directly.
"""

from __future__ import annotations

import hashlib
import inspect
import logging
import math
import threading
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any, Literal

import dspy
from dspy.teleprompt import Teleprompter
from dspy.utils.parallelizer import ParallelExecutor

from phaseevo.adapter import Candidate, Rollout
from phaseevo.api import optimize

logger = logging.getLogger(__name__)

_AUTO_CANDIDATES = {"light": 6, "medium": 12, "heavy": 18}


def auto_budget(num_preds: int, num_candidates: int, valset_size: int, minibatch: int = 35, full_every: int = 5) -> int:
    """Metric calls behind an ``auto`` preset; the same formula as ``dspy.GEPA``'s, so presets cost the same."""
    trials = int(max(2 * (num_preds * 2) * math.log2(num_candidates), 1.5 * num_candidates))
    total = valset_size + num_candidates * 5 + trials * minibatch
    return total + ((trials + 1) // full_every + 1 + (1 if trials < full_every else 0)) * valset_size


def _score_and_feedback(output: Any) -> tuple[float, str | None]:
    """A metric returns a number or ``dspy.Prediction(score=..., feedback=...)``."""
    if isinstance(output, dspy.Prediction):
        return float(output.score), output.get("feedback")
    return float(output), None


def _takes_predictor_feedback(metric: Callable[..., Any]) -> bool:
    """Whether ``metric`` takes GEPA's ``(gold, pred, trace, pred_name, pred_trace)``."""
    try:
        params = inspect.signature(metric).parameters.values()
    except (TypeError, ValueError):
        return False
    return len([p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]) >= 5


class DSPyAdapter:
    """Runs a DSPy program with a candidate's instructions and scores it with a DSPy metric.

    The metric is called as ``metric(gold, pred)`` and may return a number or a
    ``dspy.Prediction(score=..., feedback=...)``. A metric written for ``dspy.GEPA``,
    taking ``(gold, pred, trace, pred_name, pred_trace)``, is scored as
    ``metric(gold, pred, None, None, None)`` and is also asked for feedback per
    predictor when its failures are reflected on; those calls are not budgeted.
    """

    def __init__(
        self, student: dspy.Module, metric: Callable[..., Any], num_threads: int = 1, failure_score: float = 0.0
    ):
        self.student = student
        self.metric = metric
        self.num_threads = num_threads
        self.failure_score = failure_score
        self.per_predictor = _takes_predictor_feedback(metric)

    def seed_candidate(self) -> Candidate:
        return {name: pred.signature.instructions for name, pred in self.student.named_predictors()}

    def build_program(self, candidate: Candidate) -> dspy.Module:
        program = self.student.deepcopy()
        for name, pred in program.named_predictors():
            if name in candidate:
                pred.signature = pred.signature.with_instructions(candidate[name])
        return program

    def describe(self, component: str) -> str:
        for name, pred in self.student.named_predictors():
            if name == component:
                sig = pred.signature
                return f"Predictor '{name}' maps ({', '.join(sig.input_fields)}) to ({', '.join(sig.output_fields)})."
        return f"Predictor '{component}'."

    def _run(self, program: dspy.Module, names: dict[int, str], example: dspy.Example) -> Rollout:
        try:
            with dspy.context(trace=[]):
                prediction = program(**example.inputs())
                trace = list(dspy.settings.trace)
        except Exception as exc:
            return Rollout(self.failure_score, error=f"{type(exc).__name__}: {exc}")
        try:
            extra = (None, None, None) if self.per_predictor else ()  # GEPA's metrics may lack defaults
            score, feedback = _score_and_feedback(self.metric(example, prediction, *extra))
        except Exception as exc:
            return Rollout(self.failure_score, error=f"metric: {type(exc).__name__}: {exc}")
        return Rollout(score, feedback, trace=(prediction, trace, names))

    def evaluate(self, candidate: Candidate, batch: Sequence[Any], capture_traces: bool = False) -> list[Rollout]:
        program = self.build_program(candidate)
        names = {id(pred): name for name, pred in program.named_predictors()}
        if self.num_threads == 1 or len(batch) <= 1:
            return [self._run(program, names, x) for x in batch]
        executor = ParallelExecutor(
            num_threads=self.num_threads, max_errors=len(batch) + 1, disable_progress_bar=True, provide_traceback=False
        )
        rollouts: list[Rollout] = executor.execute(lambda x: self._run(program, names, x), list(batch))
        return rollouts

    def make_reflective_dataset(
        self, candidate: Candidate, batch: Sequence[Any], rollouts: Sequence[Rollout], component: str
    ) -> list[dict[str, Any]]:
        records = []
        for example, r in zip(batch, rollouts, strict=True):
            prediction, trace, names = r.trace
            feedback = r.feedback
            if self.per_predictor:
                pred_trace = [t for t in trace if names.get(id(t[0])) == component]
                try:
                    feedback = _score_and_feedback(self.metric(example, prediction, trace, component, pred_trace))[1]
                except Exception:
                    logger.debug(
                        "Per-predictor feedback for %r failed; using the program-level feedback.",
                        component,
                        exc_info=True,
                    )
                feedback = feedback or r.feedback
            outputs = dict(prediction.items())
            labels = {k: v for k, v in example.labels().items() if k in outputs}
            record: dict[str, Any] = {"Inputs": dict(example.inputs()), "Expected": labels}
            record |= {"Generated Outputs": outputs, "Score": r.score}
            if feedback:
                record["Feedback"] = feedback
            records.append(record)
        return records


def reflection_callable(lm: dspy.LM, seed: int | None = 0) -> Callable[[str], str]:
    """Wrap a ``dspy.LM`` as ``str -> str``.

    A repeated request gets a fresh sample instead of the cached first answer: each
    repeat passes its own ``rollout_id``, derived from ``seed``, so a rerun with the
    same seed replays from DSPy's cache. At temperature 0 the cache is used as is.
    """
    counts: Counter[str] = Counter()
    lock = threading.Lock()

    def call(prompt: str) -> str:
        if lm.kwargs.get("temperature") == 0:
            return _text(lm(prompt)[0])
        key = hashlib.sha256(prompt.encode()).hexdigest()
        with lock:
            n = counts[key]
            counts[key] += 1
        rollout_id = int(hashlib.sha256(f"{seed}:{n}:{key}".encode()).hexdigest()[:12], 16)
        return _text(lm(prompt, rollout_id=rollout_id)[0])

    return call


def _text(output: Any) -> str:
    """The text of one LM output: DSPy returns a dict, not a string, when a response also has reasoning."""
    if isinstance(output, dict):
        return str(output.get("text") or "")
    return str(output)


class PhaseEvo(Teleprompter):
    """PhaseEvo as a DSPy optimizer: evolves the instructions of ``student``'s predictors.

    Example:
        ```python
        optimizer = PhaseEvo(metric=metric, reflection_lm=dspy.LM("openai/gpt-4.1", temperature=1.0))
        optimized = optimizer.compile(program, trainset=trainset, valset=valset)
        ```

    Args:
        metric: ``metric(gold, pred)`` returning a number or ``dspy.Prediction(score=..., feedback=...)``.
        reflection_lm: LM that writes new instructions. Defaults to ``dspy.settings.lm``.
        auto: Budget preset, the same number of metric calls as the same ``dspy.GEPA`` preset.
        max_metric_calls: Exact budget, overriding ``auto``.
        num_threads: Threads for evaluation and reflection. Defaults to ``dspy.settings.num_threads``.
        failure_score: Score of an example whose program or metric raised.
        track_stats: Attach the :class:`phaseevo.Result` as ``detailed_results`` on the returned program.
        **kwargs: Any other :func:`phaseevo.optimize` argument, e.g. ``max_score`` or ``feedback_batch_size``.
    """

    def __init__(
        self,
        metric: Callable[..., Any],
        reflection_lm: dspy.LM | None = None,
        auto: Literal["light", "medium", "heavy"] | None = "medium",
        max_metric_calls: int | None = None,
        num_threads: int | None = None,
        failure_score: float = 0.0,
        track_stats: bool = False,
        seed: int | None = 0,
        **kwargs: Any,
    ):
        if max_metric_calls is None and auto not in _AUTO_CANDIDATES:
            raise ValueError(f"Set max_metric_calls, or auto to one of {list(_AUTO_CANDIDATES)}.")
        self.metric = metric
        self.reflection_lm = reflection_lm
        self.auto = auto
        self.max_metric_calls = max_metric_calls
        self.num_threads = num_threads
        self.failure_score = failure_score
        self.track_stats = track_stats
        self.seed = seed
        self.kwargs = kwargs

    def compile(
        self,
        student: dspy.Module,
        *,
        trainset: list[dspy.Example],
        teacher: dspy.Module | None = None,
        valset: list[dspy.Example] | None = None,
        **_: Any,
    ) -> dspy.Module:
        if teacher is not None:
            raise ValueError("PhaseEvo does not use a teacher program.")
        lm = self.reflection_lm or dspy.settings.lm
        if lm is None:
            raise ValueError("PhaseEvo needs a reflection LM: pass reflection_lm or configure dspy.settings.lm.")
        num_threads = self.num_threads or dspy.settings.num_threads or 1
        adapter = DSPyAdapter(student, self.metric, num_threads=num_threads, failure_score=self.failure_score)
        seed_candidate = adapter.seed_candidate()
        if not seed_candidate:
            raise ValueError("The student program has no predictors to optimize.")
        budget = self.max_metric_calls or auto_budget(
            len(seed_candidate), _AUTO_CANDIDATES[str(self.auto)], len(valset or trainset)
        )
        result = optimize(
            seed_candidate,
            trainset,
            adapter,
            reflection_callable(lm, self.seed),
            budget,
            valset,
            num_threads=num_threads,
            seed=self.seed,
            **self.kwargs,
        )
        program = adapter.build_program(result.best_candidate)
        program._compiled = True
        if self.track_stats:
            program.detailed_results = result
        return program
