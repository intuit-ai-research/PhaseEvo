from __future__ import annotations

from typing import Any

from phaseevo.proposer import LM


def litellm_lm(model: str, **kwargs: Any) -> LM:
    """A ``str -> str`` LM backed by LiteLLM, e.g. ``litellm_lm("openai/gpt-4.1", temperature=1.0)``."""
    try:
        import litellm
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("Passing a model name needs LiteLLM: pip install 'phaseevo[litellm]'.") from exc

    def call(prompt: str) -> str:
        response = litellm.completion(model=model, messages=[{"role": "user", "content": prompt}], **kwargs)
        return response.choices[0].message.content or ""

    return call


def resolve_lm(lm: LM | str) -> LM:
    if isinstance(lm, str):
        return litellm_lm(lm)
    if not callable(lm):
        raise TypeError(f"reflection_lm must be a str -> str callable or a model name, not {type(lm).__name__}.")
    return lm
