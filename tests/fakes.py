"""A toy task that needs no network: a prompt solves example ``x`` if it mentions ``rule{x % 5}``."""

from __future__ import annotations

import random
import re
from collections.abc import Sequence
from typing import Any

from phaseevo import Rollout

RULES = 5


class RuleAdapter:
    """Scores 1 when the prompt names the example's rule, with feedback saying which rule was missing."""

    def __init__(self, error_on: set[int] | None = None, score_scale: float = 1.0):
        self.error_on = error_on or set()
        self.score_scale = score_scale
        self.calls = 0

    def evaluate(self, candidate: dict[str, str], batch: Sequence[Any], capture_traces: bool = False) -> list[Rollout]:
        self.calls += len(batch)
        out = []
        for x in batch:
            if x in self.error_on:
                out.append(Rollout(0.0, error="boom"))
                continue
            rule = f"rule{x % RULES}"
            ok = rule in candidate["prompt"]
            out.append(Rollout(self.score_scale * ok, None if ok else f"Missing {rule}.", trace=x))
        return out

    def make_reflective_dataset(self, candidate, batch, rollouts, component):
        # Copies the error text, so a test can tell whether errored rollouts reach a critique.
        pairs = zip(batch, rollouts, strict=True)
        return [{"Input": x, "Score": r.score, "Feedback": r.feedback or r.error} for x, r in pairs]

    def describe(self, component: str) -> str:
        return "Toy prompt."


class RuleLM:
    """A reflection LM: critiques name the missing rules; every rewrite adds one rule to the prompt."""

    def __init__(self, seed: int = 0, fail: bool = False):
        self.rng = random.Random(seed)
        self.fail = fail
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if self.fail:
            raise ConnectionError("down")
        if prompt.startswith("You are a quick improver. Given an existing prompt and a series"):
            return "Add: " + " ".join(sorted(set(re.findall(r"Missing (rule\d)", prompt))))
        current = re.findall(r"rule\d", prompt)
        wanted = re.findall(r"Add: ([\w ]+)", prompt)
        rule = wanted[0].split()[0] if wanted else f"rule{self.rng.randrange(RULES)}"
        return f"Here is the improved prompt:\n```\nSolve it. {' '.join(sorted(set(current)))} {rule}\n```"
