from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from phaseevo.adapter import Adapter, Candidate
from phaseevo.engine import Engine, Result
from phaseevo.lm import resolve_lm
from phaseevo.proposer import LM


def optimize(
    seed_candidate: Candidate,
    trainset: Sequence[Any],
    adapter: Adapter,
    reflection_lm: LM | str,
    max_metric_calls: int,
    valset: Sequence[Any] | None = None,
    *,
    components: list[str] | None = None,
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
) -> Result:
    """Evolve the texts in ``seed_candidate`` with PhaseEvo.

    Args:
        seed_candidate: Component name -> starting text.
        trainset: Examples whose failures the feedback phase reflects on, and that screen proposals.
        adapter: Runs and scores candidates; see :class:`phaseevo.Adapter`.
        reflection_lm: ``str -> str`` callable that writes new texts, or a LiteLLM model name
            (needs ``pip install phaseevo[litellm]``). A strong model at non-zero temperature works best.
        max_metric_calls: Budget in rollouts (one example scored by one candidate). A hard cap.
        valset: Examples candidates are selected on. Defaults to ``trainset``.
        components: Which components to evolve, in round-robin order. Defaults to all of them.
        max_rounds: Ceiling on evolution rounds.
        population_size: Candidates kept after each round.
        init_population_size: Size of the initial population, grown from the seed by paraphrasing.
        feedback_batch_size: Training examples drawn per round, both as failure evidence and as the screen
            proposals must pass. 0 reflects on validation results and gives every proposal a full pass,
            as the original PhaseEvo does.
        max_promotions: Proposals per round that may earn a full validation pass; 0 means no cap.
        selection: ``"lexicase"`` keeps the best mean scorer plus specialists; ``"topk"`` keeps the best means.
        feedback_retries: Unproductive rounds the feedback phase tolerates before moving on.
        cycle_phases: Restart at the feedback phase when the schedule is exhausted.
        improve_threshold: Relative gain in the best score below which a round counts as unproductive.
        max_score: The score of a perfect example. The search stops when the leader averages it.
        max_reflection_calls: Cap on reflection LM requests, checked between rounds.
        max_field_chars: Longest text copied from any one field of a failing case into a critique.
        num_threads: Threads for issuing reflection calls in parallel. Adapters parallelize evaluation themselves.
        seed: Seed for operator choice and sampling. ``None`` draws fresh randomness.

    Returns:
        A :class:`phaseevo.Result` whose ``best_candidate`` is the best texts found.
    """
    if not seed_candidate:
        raise ValueError("seed_candidate must name at least one component.")
    if not trainset:
        raise ValueError("trainset must contain at least one example.")
    if valset is not None and not valset:
        raise ValueError("valset, when given, must contain at least one example.")
    components = list(components or seed_candidate)
    if unknown := [c for c in components if c not in seed_candidate]:
        raise ValueError(f"components not in seed_candidate: {unknown}")
    engine = Engine(
        adapter,
        resolve_lm(reflection_lm),
        max_metric_calls,
        max_rounds=max_rounds,
        population_size=population_size,
        init_population_size=init_population_size,
        feedback_batch_size=feedback_batch_size,
        max_promotions=max_promotions,
        selection=selection,
        feedback_retries=feedback_retries,
        cycle_phases=cycle_phases,
        improve_threshold=improve_threshold,
        max_score=max_score,
        max_reflection_calls=max_reflection_calls,
        max_field_chars=max_field_chars,
        num_threads=num_threads,
        seed=seed,
    )
    return engine.run(seed_candidate, trainset, valset if valset is not None else trainset, components)
