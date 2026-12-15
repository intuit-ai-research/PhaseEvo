# Changelog

All notable changes are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed
- The stall stop no longer ends a run while a non-leader member can still improve on a one-batch trainset (#1).
- `DSPyAdapter` scores `dspy.GEPA` metrics whose `trace`, `pred_name` and `pred_trace` have no defaults (#2).
- `reflection_callable` keeps only the text of DSPy outputs that also carry reasoning (#3).
- Threaded reflection jobs run in the caller's context, so `dspy.context(...)` reaches per-predictor feedback (#5).
- `PromptAdapter` shows the reflection LM the example itself, so template-style `render`s keep their input (#6).
- `CITATION.cff` validates against CFF 1.2.0 (#7).

### Tests
- Unit tests of the screen, promotion cap, dedup, Distinct cross-over, EDA grouping and the mid-run stop rules (#4).

## [0.1.0a1]

### Added
- `phaseevo.optimize`: the phased search (feedback, group / cross-over, semantic) over any set of named texts.
- `Adapter` protocol and `Rollout`, `PromptAdapter` for a single prompt, and `litellm_lm`.
- `phaseevo.adapters.dspy.PhaseEvo`, a DSPy (>= 3.5) optimizer, and `DSPyAdapter`.
