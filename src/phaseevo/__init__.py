"""PhaseEvo: phased evolutionary prompt optimization.

``phaseevo.optimize`` evolves any set of named texts through an :class:`Adapter`.
DSPy users can import :class:`phaseevo.adapters.dspy.PhaseEvo` instead.
"""

from importlib.metadata import PackageNotFoundError, version

from phaseevo.adapter import Adapter, Candidate, Rollout
from phaseevo.adapters.prompt import PromptAdapter
from phaseevo.api import optimize
from phaseevo.engine import CandidateSummary, Result
from phaseevo.lm import litellm_lm
from phaseevo.proposer import ReflectionError

try:
    __version__ = version("phaseevo")
except PackageNotFoundError:  # pragma: no cover - running from a source tree
    __version__ = "0.0.0.dev0"

__all__ = [
    "Adapter",
    "Candidate",
    "CandidateSummary",
    "PromptAdapter",
    "ReflectionError",
    "Result",
    "Rollout",
    "__version__",
    "litellm_lm",
    "optimize",
]
