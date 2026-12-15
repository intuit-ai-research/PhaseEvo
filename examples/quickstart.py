"""Runs offline: a toy task model that answers correctly once the prompt states the rule.

Swap `task_lm` and `reflection_lm` for real models, for example
`phaseevo.litellm_lm("openai/gpt-4.1", temperature=1.0)`.
"""

import re

import phaseevo

data = [{"input": f"{a} + {b}", "answer": str((a + b) % 10)} for a in range(5, 10) for b in range(5)]


def task_lm(text: str) -> str:
    a, b = map(int, re.findall(r"(\d+) \+ (\d+)", text)[-1])
    return str((a + b) % 10) if "last digit" in text else str(a + b)


def metric(example: dict, output: str) -> tuple[float, str]:
    ok = output.strip() == example["answer"]
    return float(ok), "Correct." if ok else f"Expected {example['answer']}, got {output}. Only the last digit counts."


def reflection_lm(prompt: str) -> str:
    return "```\nAdd the numbers and reply with only the last digit of the sum.\n```"


result = phaseevo.optimize(
    seed_candidate={"prompt": "Add the numbers."},
    trainset=data[:15],
    valset=data[15:],
    adapter=phaseevo.PromptAdapter(task_lm, metric),
    reflection_lm=reflection_lm,
    max_metric_calls=200,
)
print(f"{result.best_score:.2f} after {result.metric_calls} metric calls ({result.stop_reason})")
print(result.best_candidate["prompt"])
