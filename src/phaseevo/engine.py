"""The PhaseEvo search: a population of candidates evolved in coarse-to-fine phases.

1. **Feedback** rewrites a component from the candidate's own failing examples.
2. **Group / cross-over** recombines texts already in the population.
3. **Semantic** paraphrases for wording refinements.

A phase ends on the first unproductive round after the ones it tolerates. Each
round mutates one component, taking them in turn. New proposals are screened
on a training minibatch against their parent, and only the best
``max_promotions`` earn a full validation pass.
"""

from __future__ import annotations

import contextvars
import itertools
import logging
import math
import random
import statistics
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Literal

from phaseevo.adapter import Adapter, Candidate, Rollout, describe
from phaseevo.proposer import LM, Proposer, ReflectionError, format_cases

logger = logging.getLogger(__name__)

FEEDBACK_CASES = 4  # failing cases shown per critique, as in the original
DISTINCT = 0.1  # below this distance from the leader, a candidate is a near-duplicate
MAX_STALLED_ROUNDS = 3

# (operator, mode) per phase, and how many unproductive rounds each phase tolerates.
PHASES: list[list[tuple[str, str]]] = [
    [("feedback", "")],
    [("group", "EDA_Index"), ("group", "EDA"), ("crossover", "Distinct"), ("crossover", "")],
    [("semantic", "")],
]

_ids = itertools.count()


@dataclass
class Member:
    """A candidate and what PhaseEvo has measured about it."""

    candidate: Candidate
    origin: str = "seed"
    parent_id: int | None = None
    id: int = field(default_factory=lambda: next(_ids))
    score: float = math.nan
    rollouts: list[Rollout] = field(default_factory=list, repr=False)  # on the selection set
    batch: tuple[list[Any], list[Rollout]] | None = field(default=None, repr=False)  # last training minibatch

    @property
    def key(self) -> tuple[tuple[str, str], ...]:
        return tuple(sorted(self.candidate.items()))

    def child(self, component: str, text: str, origin: str) -> Member:
        return Member({**self.candidate, component: text}, origin=origin, parent_id=self.id)


@dataclass
class CandidateSummary:
    candidate: Candidate
    score: float
    origin: str
    id: int
    parent_id: int | None


@dataclass
class Result:
    """What :func:`phaseevo.optimize` returns."""

    best_candidate: Candidate
    best_score: float
    candidates: list[CandidateSummary]  # the final population, best first
    metric_calls: int
    reflection_calls: int
    stop_reason: str
    history: list[dict[str, Any]]


class Engine:
    def __init__(
        self,
        adapter: Adapter,
        reflection_lm: LM,
        max_metric_calls: int,
        *,
        max_rounds: int = 200,
        population_size: int = 5,
        init_population_size: int = 3,
        feedback_batch_size: int = 12,
        max_promotions: int = 1,
        selection: Literal["lexicase", "topk"] = "lexicase",
        feedback_retries: int = 4,
        cycle_phases: bool = True,
        improve_threshold: float = 0.01,
        max_score: float = 1.0,
        max_reflection_calls: int | None = None,
        max_field_chars: int = 2000,
        num_threads: int = 1,
        seed: int | None = 0,
    ):
        for name, value, low in (
            ("max_metric_calls", max_metric_calls, 1),
            ("max_rounds", max_rounds, 0),
            ("population_size", population_size, 1),
            ("init_population_size", init_population_size, 1),
            ("feedback_batch_size", feedback_batch_size, 0),
            ("max_promotions", max_promotions, 0),
            ("feedback_retries", feedback_retries, 0),
            ("max_field_chars", max_field_chars, 1),
            ("num_threads", num_threads, 1),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < low:
                raise ValueError(f"{name} must be an integer >= {low}, not {value!r}.")
        if selection not in ("lexicase", "topk"):
            raise ValueError("selection must be 'lexicase' or 'topk'.")
        self.adapter = adapter
        self.proposer = Proposer(reflection_lm)
        self.budget = max_metric_calls
        self.max_rounds = max_rounds
        self.population_size = population_size
        self.init_population_size = init_population_size
        self.feedback_batch_size = feedback_batch_size
        self.max_promotions = max_promotions
        self.selection = selection
        self.retries = [feedback_retries, 4, 0]
        self.cycle_phases = cycle_phases
        self.improve_threshold = improve_threshold
        self.max_score = max_score
        self.max_reflection_calls = max_reflection_calls
        self.max_field_chars = max_field_chars
        self.num_threads = num_threads
        self.rng = random.Random(seed)
        self.used = 0
        self.seen: set[tuple[tuple[str, str], ...]] = set()
        self.stalled = 0
        self.screens = 0  # proposals run on a screen
        self.skips = 0  # proposals skipped because their parent was already perfect on the batch

    # ------------------------------------------------------------ evaluation
    def fits(self, cost: int) -> bool:
        return self.used + cost <= self.budget

    def _evaluate(self, member: Member, batch: Sequence[Any], capture_traces: bool) -> list[Rollout]:
        self.used += len(batch)
        rollouts = self.adapter.evaluate(member.candidate, batch, capture_traces)
        if len(rollouts) != len(batch):
            raise ValueError(f"The adapter returned {len(rollouts)} rollouts for {len(batch)} examples.")
        for r in rollouts:
            if not math.isfinite(r.score) or r.score > self.max_score + 1e-9:
                raise ValueError(f"The adapter scored an example {r.score}; scores must be finite and <= max_score.")
        return rollouts

    def full_pass(self, member: Member) -> None:
        member.rollouts = self._evaluate(member, self.valset, capture_traces=not self.feedback_batch_size)
        member.score = _mean(member.rollouts)
        self.seen.add(member.key)

    def perfect(self, score: float) -> bool:
        return score >= self.max_score - 1e-9

    # ------------------------------------------------------------- the search
    def run(self, seed: Candidate, trainset: Sequence[Any], valset: Sequence[Any], components: list[str]) -> Result:
        self.trainset, self.valset = list(trainset), list(valset)
        self.components = components
        self.B = min(self.feedback_batch_size, len(self.trainset))
        n_val = len(self.valset)
        self.round_floor = (2 * self.B if self.B else 0) + n_val  # parent and child on the batch, then a full pass
        if not self.fits(n_val + self.round_floor):
            raise ValueError(
                f"max_metric_calls={self.budget} cannot pay for the seed's validation pass ({n_val}) plus one round "
                f"({self.round_floor}); raise it or use a smaller valset."
            )

        history: list[dict[str, Any]] = []
        population = self._initialize(Member(dict(seed)))
        phase, misses, cursor = 0, 0, 0
        stop = f"reached max_rounds={self.max_rounds}"
        for round_idx in range(self.max_rounds):
            if self.perfect(population[0].score):
                stop = "the leader reached max_score"
                break
            if phase >= len(PHASES):
                if not self.cycle_phases:
                    stop = "all phases exhausted"
                    break
                phase, misses = 0, 0
            if not self.fits(self.round_floor):
                stop = "budget exhausted"
                break
            if self.max_reflection_calls is not None and self.proposer.calls >= self.max_reflection_calls:
                stop = f"reached max_reflection_calls={self.max_reflection_calls}"
                break
            if self.stalled >= MAX_STALLED_ROUNDS:
                stop = "every member is perfect on the whole training set, so no proposal can pass the screen"
                break

            component = components[cursor % len(components)]
            cursor += 1
            op, mode = self.rng.choice(PHASES[phase])
            prev = population[0].score
            try:
                proposals, offspring = self._round(op, mode, population, component)
            except ReflectionError:
                if not self.proposer.successes:
                    raise  # it never worked: a setup problem, not an outage
                stop = "the reflection LM kept failing"
                logger.warning("Stopping early: %s.", stop)
                break
            except Exception as exc:  # keep what was found, e.g. when a key expires mid-run
                stop = f"error: {type(exc).__name__}: {exc}"
                logger.exception("Stopping early and returning the best candidate so far.")
                break
            population = self._select(population + offspring)
            best = population[0].score
            logger.info(
                "round %d | phase %d | %s[%s] on %s | proposals=%d promoted=%d | best=%.4f | calls=%d",
                round_idx, phase, op, mode, component, proposals, len(offspring), best, self.used,
            )  # fmt: skip
            history.append(
                {"round": round_idx, "phase": phase, "operator": f"{op}[{mode}]", "component": component,
                 "proposals": proposals, "promoted": len(offspring), "best": best, "metric_calls": self.used}
            )  # fmt: skip
            if (best - prev) / max(abs(prev), 1e-4) < self.improve_threshold:
                phase, misses = (phase, misses + 1) if misses < self.retries[phase] else (phase + 1, 0)

        leader = population[0]
        return Result(
            best_candidate=dict(leader.candidate),
            best_score=leader.score,
            candidates=[CandidateSummary(dict(m.candidate), m.score, m.origin, m.id, m.parent_id) for m in population],
            metric_calls=self.used,
            reflection_calls=self.proposer.calls,
            stop_reason=stop,
            history=history,
        )

    def _initialize(self, seed: Member) -> list[Member]:
        """Score the seed, then grow it by paraphrasing every member (1, 2, 4, ...) up to ``init_population_size``."""
        self.full_pass(seed)
        if all(r.error is not None for r in seed.rollouts):
            raise RuntimeError(f"Every example of the seed's validation pass failed; first: {seed.rollouts[0].error}")
        if self.perfect(seed.score):
            return [seed]
        members = [seed]
        while len(members) < self.init_population_size:
            if self.max_reflection_calls is not None and self.proposer.calls >= self.max_reflection_calls:
                break
            sources = members[: self.init_population_size - len(members)]
            try:
                grown = self._map(self._paraphrase_all, sources)
            except ReflectionError:
                if not self.proposer.successes:
                    raise
                break
            fresh = [m for m in grown if m is not None and m.key not in {x.key for x in members}]
            if not fresh:
                break
            members += fresh
        variants = members[1:]
        if not variants:
            return [seed]
        batch, bars = self._mine([seed], reserve=self.round_floor)
        survivors = self._promote(variants, seed, batch, bars, ties_pass=True, cap=0, reserve=self.round_floor)
        return self._select([seed, *survivors])

    def _paraphrase_all(self, member: Member) -> Member | None:
        texts = dict(member.candidate)
        for name in self.components:
            new = self.proposer.paraphrase(describe(self.adapter, name), texts[name])
            if new:
                texts[name] = new
        return Member(texts, origin="init", parent_id=member.id) if texts != member.candidate else None

    def _round(self, op: str, mode: str, population: list[Member], component: str) -> tuple[int, list[Member]]:
        """Propose, screen and promote. Returns ``(proposals made, members promoted)``."""
        batch: list[Any] | None = None
        bars: dict[int, float] = {}
        if op == "feedback":
            batch, bars = self._mine(population)
            proposals = self._feedback(population, component, mined=set(bars) if self.B else None)
        else:
            proposals = getattr(self, f"_{op}")(population, component, mode)
        fresh, keys = [], set()
        for m in proposals:
            if m.key not in self.seen and m.key not in keys:
                keys.add(m.key)
                fresh.append(m)
        if op != "feedback" and fresh:
            parents = [p for p in population if p.id in {m.parent_id for m in fresh}]
            batch, bars = self._mine(parents)
        screens_before, skips_before = self.screens, self.skips
        offspring = self._promote(fresh, population[0], batch, bars)
        stalled = not offspring and self.skips > skips_before and self.screens == screens_before
        self.stalled = self.stalled + 1 if stalled and self._all_perfect_on_train(population) else 0
        return len(proposals), offspring

    def _all_perfect_on_train(self, population: list[Member]) -> bool:
        """Whether no member can be improved: the batch is the whole training set and every member aces it.

        A member that was never mined counts as improvable. When the training set fits in one batch,
        every mined batch is the whole set and a member's text never changes, so its result stays valid.
        """
        if not 0 < len(self.trainset) <= self.B:
            return False
        return all(m.batch is not None and all(self.perfect(r.score) for r in m.batch[1]) for m in population)

    def _mine(self, parents: list[Member], reserve: int = 0) -> tuple[list[Any] | None, dict[int, float]]:
        """Run ``parents`` on a fresh training minibatch: failure evidence and screening bars in one pass."""
        if not self.B or not parents:
            return None, {}
        batch = self.rng.sample(self.trainset, self.B)
        bars: dict[int, float] = {}
        for parent in parents:
            if not self.fits(self.B + self.B + len(self.valset) + reserve):
                break
            rollouts = self._evaluate(parent, batch, capture_traces=True)
            parent.batch = (batch, rollouts)
            bars[parent.id] = _mean(rollouts)
        return (batch, bars) if bars else (None, {})

    def _promote(
        self,
        fresh: list[Member],
        leader: Member,
        batch: list[Any] | None,
        bars: dict[int, float],
        ties_pass: bool = False,
        cap: int | None = None,
        reserve: int = 0,
    ) -> list[Member]:
        """Screen ``fresh`` against each parent's bar on ``batch``, then give the best a full pass."""
        cap = self.max_promotions if cap is None else cap
        n_val = len(self.valset)
        if self.B and batch is None:
            return []
        screened: list[tuple[float, Member]] = []
        for m in fresh:
            if batch is None:  # no screening configured: every proposal competes for a full pass
                screened.append((0.0, m))
                continue
            bar = bars[m.parent_id] if m.parent_id in bars else bars.get(leader.id)
            if bar is None:
                continue
            if not ties_pass and self.perfect(bar):
                self.skips += 1  # a perfect parent cannot be strictly beaten
                continue
            if not self.fits(len(batch) + n_val + reserve):
                break
            self.screens += 1
            score = _mean(self._evaluate(m, batch, capture_traces=False))
            if score < bar or (score == bar and not ties_pass):
                self.seen.add(m.key)
                continue
            screened.append((score, m))
        if batch is None:
            self.rng.shuffle(screened)
        else:
            screened.sort(key=lambda pair: pair[0], reverse=True)
        promoted = []
        for _, m in screened[:cap] if cap else screened:
            if not self.fits(n_val + reserve):
                break
            self.full_pass(m)
            promoted.append(m)
        return promoted

    # ------------------------------------------------------------- operators
    def _map(self, fn: Callable[[Any], Any], items: Sequence[Any]) -> list[Any]:
        if self.num_threads == 1 or len(items) <= 1:
            return [fn(x) for x in items]
        # Run each job in a copy of the caller's context, so context-local settings
        # such as ``dspy.context(lm=...)`` reach the adapter and the reflection LM.
        ctx = contextvars.copy_context()
        with ThreadPoolExecutor(min(self.num_threads, len(items))) as pool:
            return list(pool.map(lambda x: ctx.copy().run(fn, x), items))

    def _failures(self, member: Member, use_batch: bool) -> tuple[list[Any], list[Rollout]]:
        if use_batch:
            batch, rollouts = member.batch or ([], [])
        else:
            batch, rollouts = self.valset, member.rollouts
        failing = lambda r: r.score < self.max_score - 1e-9 and r.error is None  # noqa: E731
        pairs = [(x, r) for x, r in zip(batch, rollouts, strict=True) if failing(r)]
        pairs = pairs[:FEEDBACK_CASES]
        return [x for x, _ in pairs], [r for _, r in pairs]

    def _feedback(self, population: list[Member], component: str, mined: set[int] | None) -> list[Member]:
        context = describe(self.adapter, component)
        parents = [m for m in population if mined is None or m.id in mined]
        evidence = [self._failures(m, use_batch=mined is not None) for m in parents]
        jobs = [(m, ex, ro) for m, (ex, ro) in zip(parents, evidence, strict=True) if ex]

        def propose(job: tuple[Member, list[Any], list[Rollout]]) -> str | None:
            m, examples, rollouts = job
            records = self.adapter.make_reflective_dataset(m.candidate, examples, rollouts, component)
            cases = format_cases(records, self.max_field_chars)
            return self.proposer.feedback(context, m.candidate[component], cases)

        texts = self._map(propose, jobs)
        return [m.child(component, t, "feedback") for (m, _, _), t in zip(jobs, texts, strict=True) if t]

    def _semantic(self, population: list[Member], component: str, mode: str) -> list[Member]:
        context = describe(self.adapter, component)
        texts = self._map(lambda m: self.proposer.paraphrase(context, m.candidate[component]), population)
        return [m.child(component, t, "semantic") for m, t in zip(population, texts, strict=True) if t]

    def _group(self, population: list[Member], component: str, mode: str) -> list[Member]:
        leader, pool = population[0], list(population)
        if "EDA" in mode:  # drop near-duplicates of the leader
            scale = self._scale(population)
            pool = [leader] + [m for m in pool[1:] if _distance(leader, m, component, scale) >= DISTINCT]
        ranked = mode == "EDA_Index"
        if not ranked:
            self.rng.shuffle(pool)
        texts = [m.candidate[component] for m in pool]
        text = self.proposer.synthesize(describe(self.adapter, component), texts, ranked)
        return [leader.child(component, text, f"group[{mode or 'plain'}]")] if text else []

    def _crossover(self, population: list[Member], component: str, mode: str) -> list[Member]:
        if len(population) < 2:
            return []
        leader = population[0]
        if mode == "Distinct":
            scale = self._scale(population)
            other = max(population[1:], key=lambda m: _distance(leader, m, component, scale))
        else:
            other = population[1]
        text = self.proposer.crossover(
            describe(self.adapter, component), leader.candidate[component], other.candidate[component]
        )
        return [leader.child(component, text, f"crossover[{mode or 'plain'}]")] if text else []

    @staticmethod
    def _scale(population: list[Member]) -> float:
        scores = [r.score for m in population for r in m.rollouts if r.error is None]
        return (max(scores) - min(scores)) if scores and max(scores) > min(scores) else 1.0

    # ------------------------------------------------------------- selection
    def _select(self, pool: list[Member]) -> list[Member]:
        """Best mean first; the rest by top-k or epsilon-lexicase, then re-ranked by mean."""
        unique: dict[tuple[tuple[str, str], ...], Member] = {}
        for m in pool:
            if not math.isnan(m.score):
                unique.setdefault(m.key, m)
        ranked = sorted(unique.values(), key=lambda m: m.score, reverse=True)
        if self.selection == "topk" or len(ranked) <= self.population_size:
            return ranked[: self.population_size]
        rest, picks = ranked[1:], list[Member]()
        while rest and len(picks) < self.population_size - 1:
            winner = self._lexicase(rest)
            picks.append(winner)
            rest.remove(winner)
        return [ranked[0], *sorted(picks, key=lambda m: m.score, reverse=True)]

    def _lexicase(self, members: list[Member]) -> Member:
        """One epsilon-lexicase draw; epsilon is the median absolute deviation on each example."""
        survivors = list(members)
        order = list(range(min(len(m.rollouts) for m in survivors)))
        self.rng.shuffle(order)
        for case in order:
            if len(survivors) == 1:
                break
            scores = [m.rollouts[case].score for m in survivors]
            median = statistics.median(scores)
            epsilon = statistics.median([abs(s - median) for s in scores])
            survivors = [m for m in survivors if m.rollouts[case].score >= max(scores) - epsilon]
        return self.rng.choice(survivors)


def _mean(rollouts: Sequence[Rollout]) -> float:
    return sum(r.score for r in rollouts) / len(rollouts) if rollouts else 0.0


def _distance(a: Member, b: Member, component: str, scale: float) -> float:
    """Mean absolute gap between per-example scores (Hamming distance for 0/1 scores), else lexical distance."""
    va, vb = [r.score for r in a.rollouts], [r.score for r in b.rollouts]
    if va and len(va) == len(vb):
        return sum(abs(x - y) for x, y in zip(va, vb, strict=True)) / (len(va) * scale)
    return 1.0 - SequenceMatcher(None, a.candidate[component], b.candidate[component]).ratio()
