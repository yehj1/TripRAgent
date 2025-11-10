# Repository Guidelines

## Project Structure & Module Organization
- `src/triprag/` contains all runtime code; keep agents, retrievers, and prompt helpers in dedicated subpackages with `__init__.py` exports.
- `configs/` holds YAML presets (`base.yaml`, `dev.yaml`, etc.); treat them as the single source of truth for model choice, vector-store endpoints, and feature flags.
- `tests/` mirrors `src/` with `unit/` and `integration/` slices so every module (`src/triprag/retrievers/faiss_store.py`) has a matching test file.
- `data/` stores tiny, sanitized fixtures only; reference large corpora or secrets through config paths rather than committing them.
- `assets/` is for diagrams, prompt captures, and runbooks referenced by documentation or PRs.

## Build, Test, and Development Commands
- `python -m pip install -r requirements.txt` installs locked dependencies for both runtime and tooling.
- `python -m triprag.cli demo_paris` runs the sample itinerary workflow end-to-end for smoke testing.
- `pytest -m "not slow"` covers unit suites; run `pytest -m slow` before merging changes that touch external systems.
- `ruff check src tests` and `black src tests` keep lint and formatting aligned with CI.

## Coding Style & Naming Conventions
- Use 4-space indentation, 110-character soft limit, and type hints on public functions; prefer dataclasses for payload contracts.
- Modules/functions/variables follow `snake_case`, classes use `PascalCase`, and constants are `SCREAMING_SNAKE_CASE` with agent files named `*_agent.py`.
- Prompt files stay declarative (Jinja or YAML) and live under `src/triprag/prompts/` or `src/triprag/prompts/snippets/` for shared fragments.

## Testing Guidelines
- `pytest --cov=src/triprag --cov-report=term-missing` is the baseline target; keep coverage ≥85 % on touched files.
- Name tests after behaviors (`test_planner_returns_sorted_routes`) and place reusable data in `tests/fixtures/` to avoid live calls.
- Live or flaky suites require `@pytest.mark.live` and are opt-in via `PYTEST_ADDOPTS=-m live` during manual verification.

## Commit & Pull Request Guidelines
- Follow Conventional Commits (`feat: add beach reranker`, `fix: guard empty city query`) with ≤72-character subjects and descriptive bodies.
- Every PR needs a clear summary, test evidence (command + status), linked issue, and mention of config or secret updates.
- Rebase before requesting review, keep diffs focused, and open follow-up issues instead of landing TODOs.

## Security & Configuration Tips
- Keep API keys in a local `.env` loaded via settings classes; only `.env.example` is checked in.
- Redact PII from fixtures, screenshots, and logs before adding them to `data/` or `assets/`.
- Rotate LLM/vector-store credentials quarterly and document the secret names inside `configs/README.md` so deployment scripts stay synced.
- Preferred language: Simplified Chinese (zh-CN). All responses, commit messages, and code comments in Chinese.
