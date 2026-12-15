import pytest

dspy = pytest.importorskip("dspy")

from phaseevo.adapters.dspy import DSPyAdapter, PhaseEvo, auto_budget, reflection_callable  # noqa: E402
from tests.fakes import RuleLM  # noqa: E402


class Echo(dspy.Module):
    """Answers 'yes' once its instructions mention a rule; no LM needed."""

    def __init__(self):
        super().__init__()
        self.answer = dspy.Predict("question -> answer")

    def forward(self, question):
        if question == "crash":
            raise RuntimeError("bad input")
        ok = "rule" in self.answer.signature.instructions
        return dspy.Prediction(answer="yes" if ok else "no")


def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    ok = gold.answer == pred.answer
    return dspy.Prediction(score=float(ok), feedback="ok" if ok else f"{pred_name or 'program'}: expected yes")


def data(n):
    return [dspy.Example(question=str(i), answer="yes").with_inputs("question") for i in range(n)]


class FakeLM:
    """Duck-types the part of dspy.LM that reflection_callable uses."""

    def __init__(self, temperature=1.0):
        self.kwargs = {"temperature": temperature}
        self.rule_lm = RuleLM()
        self.rollout_ids = []

    def __call__(self, prompt, rollout_id=None):
        self.rollout_ids.append(rollout_id)
        return [self.rule_lm(prompt)]


def test_compile_returns_an_optimized_copy():
    student = Echo()
    before = student.answer.signature.instructions
    optimized = PhaseEvo(metric, reflection_lm=FakeLM(), max_metric_calls=300, track_stats=True).compile(
        student, trainset=data(8), valset=data(4)
    )
    assert student.answer.signature.instructions == before
    assert "rule" in optimized.answer.signature.instructions
    assert optimized.detailed_results.best_score == 1.0


def test_adapter_scores_crashes_and_builds_records():
    adapter = DSPyAdapter(Echo(), metric, failure_score=-1.0)
    batch = [*data(1), dspy.Example(question="crash", answer="yes").with_inputs("question")]
    rollouts = adapter.evaluate(adapter.seed_candidate(), batch, capture_traces=True)
    assert rollouts[0].score == 0.0 and rollouts[1].score == -1.0 and rollouts[1].error
    records = adapter.make_reflective_dataset(adapter.seed_candidate(), batch[:1], rollouts[:1], "answer")
    assert records[0]["Expected"] == {"answer": "yes"} and records[0]["Feedback"] == "answer: expected yes"
    assert "question" in adapter.describe("answer")


def test_threaded_evaluation_matches_serial():
    adapter = DSPyAdapter(Echo(), metric, num_threads=4)
    serial = DSPyAdapter(Echo(), metric)
    cand = {"answer": "Use rule1."}
    assert [r.score for r in adapter.evaluate(cand, data(6))] == [r.score for r in serial.evaluate(cand, data(6))]


def test_repeats_get_fresh_rollout_ids_except_at_temperature_zero():
    lm = FakeLM()
    call = reflection_callable(lm, seed=0)
    call("same")
    call("same")
    assert len(set(lm.rollout_ids)) == 2
    cold = FakeLM(temperature=0)
    reflection_callable(cold)("same")
    assert cold.rollout_ids == [None]


def test_auto_budget_matches_gepa_presets():
    assert auto_budget(1, 6, 10) == 420 and auto_budget(1, 12, 10) == 740 and auto_budget(1, 18, 500) == 4535


def test_needs_a_budget():
    with pytest.raises(ValueError):
        PhaseEvo(metric, auto=None)


def test_gepa_metric_without_defaults_works():
    def gepa_metric(gold, pred, trace, pred_name, pred_trace):
        ok = gold.answer == pred.answer
        return dspy.Prediction(score=float(ok), feedback=f"{pred_name or 'program'}: {'ok' if ok else 'expected yes'}")

    optimized = PhaseEvo(gepa_metric, reflection_lm=FakeLM(), max_metric_calls=300, track_stats=True).compile(
        Echo(), trainset=data(8), valset=data(4)
    )
    assert optimized.detailed_results.best_score == 1.0


class DictLM(FakeLM):
    """Answers the way dspy.LM does when a response also carries reasoning: a dict per output."""

    def __init__(self, text, temperature=1.0):
        super().__init__(temperature)
        self.text = text

    def __call__(self, prompt, rollout_id=None):
        self.rollout_ids.append(rollout_id)
        return [{"text": self.text, "reasoning_content": "Let me look at the failures."}]


@pytest.mark.parametrize("temperature", [0, 1.0])
@pytest.mark.parametrize("text", ["```\nAnswer in one word.\n```", "Answer in one word."])
def test_reasoning_outputs_yield_only_their_text(text, temperature):
    from phaseevo.proposer import clean_proposal

    out = reflection_callable(DictLM(text, temperature))("p")
    assert out == text and clean_proposal(out) == "Answer in one word."


def test_dspy_context_reaches_per_predictor_feedback_in_threads():
    import threading

    seen = []

    def judged(gold, pred, trace=None, pred_name=None, pred_trace=None):
        if pred_name:
            seen.append((dspy.settings.lm.model, threading.current_thread() is threading.main_thread()))
        return metric(gold, pred, trace, pred_name, pred_trace)

    class Rules(dspy.Module):  # needs every rule, so feedback rounds run
        def __init__(self):
            super().__init__()
            self.answer = dspy.Predict("question -> answer")

        def forward(self, question):
            ok = f"rule{int(question) % 5}" in self.answer.signature.instructions
            return dspy.Prediction(answer="yes" if ok else "no")

    with dspy.context(lm=dspy.LM("openai/judge-in-context")):
        PhaseEvo(judged, reflection_lm=FakeLM(), max_metric_calls=1500, num_threads=4).compile(
            Rules(), trainset=data(20), valset=data(10)
        )
    assert seen and {model for model, _ in seen} == {"openai/judge-in-context"}
