"""The interface between PhaseEvo and the system it optimizes.

PhaseEvo never runs a model itself. An :class:`Adapter` runs a candidate on a
batch of examples and scores it, and turns failures into records the reflection
LM can read. Everything else -- the population, the phases, the budget -- is
PhaseEvo's.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

#: A candidate maps each component name (a predictor, a prompt slot) to its text.
Candidate = dict[str, str]


@dataclass
class Rollout:
    """The outcome of running one candidate on one example.

    Attributes:
        score: Higher is better, at most the run's ``max_score``.
        feedback: The metric's natural-language verdict. The feedback phase
            reflects on it, so return one when you can.
        error: Set when the example could not be run or scored. Errored rollouts
            keep whatever score the adapter gave them but are never shown to
            the reflection LM: they carry no output to learn from.
        trace: Anything the adapter wants back in :meth:`Adapter.make_reflective_dataset`.
    """

    score: float
    feedback: str | None = None
    error: str | None = None
    trace: Any = field(default=None, repr=False)


@runtime_checkable
class Adapter(Protocol):
    """What PhaseEvo needs from the system being optimized.

    ``evaluate`` must return one :class:`Rollout` per example, in order, and
    should not raise for a single bad example: score it low and set
    ``Rollout.error``. Raise only for failures that would recur on every call,
    such as bad credentials.
    """

    def evaluate(self, candidate: Candidate, batch: Sequence[Any], capture_traces: bool = False) -> list[Rollout]:
        """Run ``candidate`` on ``batch``; ``capture_traces`` is True when the rollouts may be reflected on."""
        ...

    def make_reflective_dataset(
        self, candidate: Candidate, batch: Sequence[Any], rollouts: Sequence[Rollout], component: str
    ) -> list[dict[str, Any]]:
        """One JSON-serializable record per failing example, for rewriting ``component``.

        The keys are up to you; ``{"Inputs": ..., "Expected": ..., "Generated Outputs": ...,
        "Feedback": ...}`` works well. Every value is shown to the reflection LM as fenced data.
        """
        ...


def describe(adapter: Adapter, component: str) -> str:
    """A one-line description of ``component`` for the meta-prompts, if the adapter offers one."""
    fn = getattr(adapter, "describe", None)
    return fn(component) if callable(fn) else f"Component '{component}'."
