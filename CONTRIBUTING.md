# Contributing

Thanks for helping. All contributions go through a fork and a pull request.

1. Open an issue first for anything beyond a small fix, so we can agree on the approach.
2. Branch as `feature/<issue>-<short-name>` or `bugfix/<issue>-<short-name>`, and rebase on `main` rather than merging it.
3. Write commits that say what changed and why, and reference the issue (`Fixes #123`).

## Before you open the PR

```bash
uv sync --all-extras --group dev
uv run ruff check && uv run ruff format --check && uv run mypy && uv run pytest
```

- Every change comes with tests. Tests must not need network access or API keys; use the fakes in `tests/fakes.py`.
- Coverage stays at or above 85%.
- Public functions get Google-style docstrings.
- User-visible changes get a line under `[Unreleased]` in `CHANGELOG.md`.
- Keep the core dependency-free. Anything that needs a third-party package goes in an extra.

## Review

A maintainer from `.github/CODEOWNERS` reviews within 5 business days. Ask questions in GitHub Discussions,
and report bugs in Issues.

By contributing, you agree that your contributions will be licensed under the Apache-2.0 license.
