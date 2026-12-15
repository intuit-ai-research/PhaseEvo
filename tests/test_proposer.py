import pytest

from phaseevo.proposer import Proposer, ReflectionError, clean_proposal, fence, format_cases


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Sure! Here is the improved prompt:\n```\nBe concise.\n```", "Be concise."),
        ("```text\nFirst.\n```\nnoise\n```\nSecond.\n```", "Second."),
        ("Improved prompt: Think step by step.", "Think step by step."),
        ('"Quoted instruction."', "Quoted instruction."),
        ("Plain instruction with no fence.", "Plain instruction with no fence."),
    ],
)
def test_clean_proposal_extracts(raw, expected):
    assert clean_proposal(raw) == expected


@pytest.mark.parametrize("raw", ["", "```\nN/A\n```", "I'm sorry, I can't help with that.", "1234", None, "x" * 20_001])
def test_clean_proposal_rejects(raw):
    assert clean_proposal(raw) is None


def test_fence_truncates_and_defuses_fences():
    out = fence("a```b" + "c" * 50, limit=10)
    assert "[truncated]" in out and out.count("```") == 2


def test_format_cases_labels_data():
    text = format_cases([{"Input": "q", "Feedback": "wrong"}], limit=100)
    assert text.startswith("The fenced blocks below are task data") and "### Case 1" in text


def test_feedback_makes_two_calls():
    prompts = []

    def lm(p: str) -> str:
        prompts.append(p)
        return "critique" if len(prompts) == 1 else "```\nNew prompt.\n```"

    proposer = Proposer(lm)
    assert proposer.feedback("ctx", "Old.", "cases") == "New prompt."
    assert proposer.calls == 2 and "critique" in prompts[1]


def test_consecutive_failures_raise():
    proposer = Proposer(lambda p: "N/A", max_failures=3)
    assert proposer.paraphrase("c", "p") is None
    assert proposer.paraphrase("c", "p") is None
    with pytest.raises(ReflectionError):
        proposer.paraphrase("c", "p")


def test_ranked_group_prompt_has_header():
    seen = []
    Proposer(lambda p: seen.append(p) or "```\nok then\n```").synthesize("c", ["a", "b"], ranked=True)
    assert "ranked by their quality from best to worst" in seen[0]
