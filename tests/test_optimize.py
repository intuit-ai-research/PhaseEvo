import pytest

import phaseevo
from phaseevo import PromptAdapter, ReflectionError, Rollout, optimize
from phaseevo.engine import Engine, Member
from tests.fakes import RuleAdapter, RuleLM

TRAIN, VAL = list(range(20)), list(range(100, 110))
SEED = {"prompt": "Solve it."}


def run(**kw):
    kw.setdefault("max_metric_calls", 600)
    adapter = kw.pop("adapter", RuleAdapter())
    return optimize(SEED, TRAIN, adapter, kw.pop("lm", RuleLM()), valset=VAL, **kw), adapter


def test_improves_on_the_seed_within_budget():
    result, adapter = run()
    assert result.best_score > 0.0
    assert result.metric_calls == adapter.calls <= 600
    assert result.candidates[0].candidate == result.best_candidate
    assert result.history and result.stop_reason


def test_reaches_a_perfect_prompt_and_stops():
    result, _ = run(max_metric_calls=5000)
    assert result.best_score == 1.0
    assert result.stop_reason == "the leader reached max_score"


@pytest.mark.parametrize("budget", [44, 75, 133, 250])
def test_budget_is_a_hard_cap(budget):
    result, adapter = run(max_metric_calls=budget)
    assert adapter.calls == result.metric_calls <= budget


def test_same_seed_replays():
    a, _ = run(seed=3)
    b, _ = run(seed=3)
    assert a.best_candidate == b.best_candidate and a.history == b.history


def test_threads_do_not_change_the_result():
    a, _ = run(num_threads=1)
    b, _ = run(num_threads=4)
    assert a.history == b.history


def test_budget_too_small_for_one_round():
    with pytest.raises(ValueError, match="cannot pay"):
        run(max_metric_calls=20)


def test_perfect_seed_costs_no_reflection():
    lm = RuleLM()
    result = optimize({"prompt": " ".join(f"rule{i}" for i in range(5))}, TRAIN, RuleAdapter(), lm, 100, VAL)
    assert result.best_score == 1.0 and result.reflection_calls == 0 and not lm.prompts


def test_broken_reflection_lm_raises():
    with pytest.raises(ReflectionError):
        run(lm=RuleLM(fail=True))


def test_score_above_max_score_raises():
    with pytest.raises(ValueError, match="max_score"):
        run(adapter=RuleAdapter(score_scale=2.0), max_metric_calls=5000)


def test_seed_that_always_errors_raises():
    with pytest.raises(RuntimeError, match="Every example"):
        run(adapter=RuleAdapter(error_on=set(VAL)))


def test_errored_rollouts_are_not_shown_to_the_reflection_lm():
    lm = RuleLM()
    run(lm=lm, adapter=RuleAdapter(error_on={0, 1, 2, 3, 4}))
    critiques = [p for p in lm.prompts if "Cases where it gets wrong" in p]
    assert critiques and all("boom" not in p for p in critiques)


@pytest.mark.parametrize("selection", ["topk", "lexicase"])
def test_population_is_bounded_and_ranked(selection):
    result, _ = run(selection=selection, population_size=3, max_metric_calls=2000)
    scores = [c.score for c in result.candidates]
    assert len(scores) <= 3 and scores == sorted(scores, reverse=True)


def test_reference_schedule_without_minibatches():
    result, _ = run(
        feedback_batch_size=0, max_promotions=0, population_size=8, init_population_size=8,
        max_rounds=10, selection="topk", feedback_retries=0, cycle_phases=False, max_metric_calls=5000,
    )  # fmt: skip
    assert result.best_score > 0.0 and len(result.history) <= 10


def test_max_reflection_calls_is_respected_between_rounds():
    result, _ = run(max_reflection_calls=6, max_metric_calls=5000)
    assert result.stop_reason.startswith("reached max_reflection_calls") or result.best_score == 1.0
    assert result.reflection_calls <= 6 + 2 * 5  # at most one round over the cap


def test_argument_checks():
    with pytest.raises(ValueError):
        optimize({}, TRAIN, RuleAdapter(), RuleLM(), 100)
    with pytest.raises(ValueError):
        optimize(SEED, [], RuleAdapter(), RuleLM(), 100)
    with pytest.raises(ValueError, match="components"):
        optimize(SEED, TRAIN, RuleAdapter(), RuleLM(), 100, components=["nope"])
    with pytest.raises(ValueError, match="population_size"):
        Engine(RuleAdapter(), RuleLM(), 100, population_size=0)
    with pytest.raises(TypeError):
        optimize(SEED, TRAIN, RuleAdapter(), 42, 100)  # type: ignore[arg-type]


def test_lexicase_keeps_a_specialist():
    engine = Engine(RuleAdapter(), RuleLM(), 100, population_size=2)
    generalist = [Member({"p": f"g{i}"}, score=0.5, rollouts=[Rollout(0.5), Rollout(0.5)]) for i in range(3)]
    specialist = Member({"p": "s"}, score=0.45, rollouts=[Rollout(0.9), Rollout(0.0)])
    leader = Member({"p": "best"}, score=0.6, rollouts=[Rollout(0.6), Rollout(0.6)])
    picks = {engine._select([leader, *generalist, specialist])[1].candidate["p"] for _ in range(20)}
    assert "s" in picks


def test_prompt_adapter_end_to_end():
    def task_lm(text: str) -> str:
        return "yes" if "rule" in text else "no"

    adapter = PromptAdapter(task_lm, lambda ex, out: (float(out == ex["answer"]), f"wanted {ex['answer']}"))
    data = [{"input": str(i), "answer": "yes"} for i in range(6)]
    result = optimize({"prompt": "Answer."}, data, adapter, RuleLM(), max_metric_calls=200)
    assert result.best_score == 1.0


def test_prompt_adapter_scores_crashes_as_failures():
    def broken(_: str) -> str:
        raise RuntimeError("no")

    rollouts = PromptAdapter(broken, lambda e, o: 1.0, failure_score=-1).evaluate({"prompt": "x"}, [{"input": "a"}])
    assert rollouts[0].score == -1 and rollouts[0].error


def test_version():
    assert isinstance(phaseevo.__version__, str)


def test_prompt_adapter_shows_the_input_to_a_template_render():
    render = lambda prompt, ex: prompt.format(question=ex["q"])  # noqa: E731
    adapter = PromptAdapter(lambda t: "no", lambda ex, out: (0.0, "expected yes"), render=render)
    cand, batch = {"prompt": "Answer the question: {question}"}, [{"q": "Is the sky blue?", "answer": "yes"}]
    record = adapter.make_reflective_dataset(cand, batch, adapter.evaluate(cand, batch), "prompt")[0]
    assert record["Input"] == {"q": "Is the sky blue?"} and record["Expected"] == "yes"
    plain = PromptAdapter(lambda t: "no", lambda ex, out: 0.0)
    batch = [{"input": "2+2?", "answer": "4"}]
    assert plain.make_reflective_dataset(SEED, batch, plain.evaluate(SEED, batch), "prompt")[0]["Input"] == "2+2?"
