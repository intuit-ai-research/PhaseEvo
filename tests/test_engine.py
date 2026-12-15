"""Unit tests of the search logic: the screen, promotion, recombination, stop rules."""

import re

import pytest

from phaseevo import Rollout, optimize
from phaseevo.engine import Engine, Member
from tests.fakes import RuleAdapter, RuleLM


def engine(batch_size=5, **kw):
    e = Engine(RuleAdapter(), kw.pop("lm", RuleLM()), kw.pop("budget", 1000), feedback_batch_size=batch_size, **kw)
    e.trainset, e.valset, e.B, e.components = list(range(batch_size)), list(range(100, 105)), batch_size, ["prompt"]
    return e


def screened(cap):
    """A parent at 0.2 on the batch, and children that tie, lose, and win by one and two rules."""
    e = engine(max_promotions=cap)
    parent = Member({"prompt": "rule0"})
    batch = list(range(5))
    kids = {
        name: parent.child("prompt", text, "feedback")
        for name, text in [
            ("tie", "rule1"),
            ("worse", "none"),
            ("better", "rule0 rule1"),
            ("best", "rule0 rule1 rule2"),
        ]
    }
    promoted = e._promote(list(kids.values()), parent, batch, {parent.id: 0.2})
    names = {m.id: name for name, m in kids.items()}
    return [names[m.id] for m in promoted], e


def test_screen_rejects_ties_and_losers():
    promoted, e = screened(cap=0)  # 0: every child that passes the screen gets a full pass
    assert sorted(promoted) == ["best", "better"]
    assert e.screens == 4


def test_promotion_cap_keeps_the_best_screened_child():
    promoted, _ = screened(cap=1)
    assert promoted == ["best"]


def member(text, scores):
    return Member({"prompt": text}, score=sum(scores) / len(scores), rollouts=[Rollout(s) for s in scores])


class Recorder:
    def __init__(self):
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return "```\nrecombined\n```"


def test_distinct_crossover_pairs_the_leader_with_the_farthest_member():
    lm = Recorder()
    e = engine(lm=lm)
    leader = member("LEADER", [1, 1, 1, 0])
    near = member("NEAR", [1, 1, 0, 0])  # one example apart
    far = member("FAR", [0, 0, 0, 1])  # every example apart
    children = e._crossover([leader, near, far], "prompt", "Distinct")
    assert "FAR" in lm.prompts[0] and "NEAR" not in lm.prompts[0]
    assert children[0].parent_id == leader.id and children[0].candidate["prompt"] == "recombined"


def test_plain_crossover_pairs_the_two_best():
    lm = Recorder()
    engine(lm=lm)._crossover([member("A", [1, 1]), member("B", [1, 0]), member("C", [0, 1])], "prompt", "")
    assert "B" in lm.prompts[0] and "C" not in lm.prompts[0]


@pytest.mark.parametrize("mode", ["EDA", "EDA_Index"])
def test_eda_group_drops_near_duplicates_of_the_leader(mode):
    lm = Recorder()
    leader = member("LEADER", [1] * 10 + [0] * 10)
    twin = member("TWIN", [1] * 10 + [0] * 10)  # distance 0
    other = member("OTHER", [0] * 10 + [1] * 10)
    engine(lm=lm)._group([leader, twin, other], "prompt", mode)
    assert "* LEADER" in lm.prompts[0] and "* OTHER" in lm.prompts[0] and "TWIN" not in lm.prompts[0]


class StallLM:
    """Critiques name the missing rules; the first ``bad`` rewrites add nothing, later ones add the rules.

    Recombination always writes a text that solves train examples 0 and 1 but nothing on the validation set.
    """

    def __init__(self, bad):
        self.bad, self.n = bad, 0

    def __call__(self, p):
        if p.startswith("You are a quick improver. Given an existing prompt and a series"):
            return "Add: " + " ".join(sorted(set(re.findall(r"Missing (rule\d)", p))))
        if p.startswith("You are a quick improver. Given an existing prompt and feedbacks"):
            self.n += 1
            cur = re.search(r"## Existing prompt\n(.*?)\n\n## Feedbacks", p, re.S).group(1)
            if self.n <= self.bad:
                return f"```\n{cur} try{self.n}\n```"
            add = re.findall(r"Add: ([\w ]+)", p)[0]
            return f"```\n{cur} {add}\n```"
        if p.startswith("You are a mutator. Given a prompt"):
            return "```\nP rule0 rule1\n```"
        return f"```\nG{len(p)} rule0 rule1\n```"


@pytest.mark.parametrize("bad", [5, 8])
def test_a_perfect_leader_does_not_stop_a_population_that_can_still_improve(bad):
    # The trainset fits in one batch; the leader soon aces it, but "S rule2" still fails half of it.
    result = optimize({"prompt": "S rule2"}, [0, 1, 5, 6], RuleAdapter(), StallLM(bad), 2000, valset=[100, 101, 102])
    assert result.best_score == 1.0
    assert result.stop_reason == "the leader reached max_score"


def test_a_population_that_aces_the_trainset_stops():
    # Every candidate solves train examples 0 and 1; none can be screened, and none solves the validation set.
    class Stuck(StallLM):
        def __call__(self, p):
            return f"```\nV{len(p)} rule0 rule1\n```"

    result = optimize({"prompt": "S rule0 rule1"}, [0, 1], RuleAdapter(), Stuck(0), 5000, valset=[102, 103])
    assert result.stop_reason.startswith("every member is perfect on the whole training set")
    assert len(result.history) < 20 and result.metric_calls < 5000


def test_identical_proposals_are_screened_once():
    class Same:
        def __call__(self, p):
            critique = p.startswith("You are a quick improver. Given an existing prompt and a series")
            return "Add: rule1" if critique else "```\nrule0 rule1\n```"

    e = Engine(RuleAdapter(), Same(), 2000, init_population_size=1, max_rounds=10, feedback_batch_size=10)
    e.run({"prompt": "rule0"}, list(range(10)), list(range(100, 110)), ["prompt"])
    assert e.screens == 1


class FailsAfter(RuleAdapter):
    def __init__(self, n):
        super().__init__()
        self.left = n

    def evaluate(self, candidate, batch, capture_traces=False):
        self.left -= 1
        if self.left < 0:
            raise TimeoutError("key expired")
        return super().evaluate(candidate, batch, capture_traces)


def test_an_adapter_error_mid_run_returns_the_best_so_far():
    train, val = list(range(20)), list(range(100, 110))
    clean = optimize({"prompt": "Solve it."}, train, RuleAdapter(), RuleLM(), 5000, val)
    calls = len(clean.history) + 8  # enough evaluations for init and a few rounds, fewer than the full run
    result = optimize({"prompt": "Solve it."}, train, FailsAfter(calls), RuleLM(), 5000, val)
    assert result.stop_reason == "error: TimeoutError: key expired"
    assert result.best_score > 0.0


class OutageLM(RuleLM):
    def __init__(self, ok_calls):
        super().__init__()
        self.ok_calls = ok_calls

    def __call__(self, prompt):
        if len(self.prompts) >= self.ok_calls:
            self.prompts.append(prompt)
            raise ConnectionError("down")
        return super().__call__(prompt)


def test_a_reflection_outage_mid_run_returns_the_best_so_far():
    result = optimize({"prompt": "Solve it."}, list(range(20)), RuleAdapter(), OutageLM(6), 5000, list(range(100, 110)))
    assert result.stop_reason == "the reflection LM kept failing"
    assert result.best_score > 0.0
