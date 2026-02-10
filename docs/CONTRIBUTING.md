# Contributing to pyFitting

This project is intended to stay modular and reusable as a headless analysis engine.
`NanoOrganizer` (GUI) is expected to consume `pyFitting` as a downstream dependency.

## Scope and Architecture

- Keep `pyFitting` GUI-free and analysis-focused.
- Preserve clear module boundaries:
  - `core`: interfaces/types/results
  - `data`: containers and preprocessing
  - `models`: model definitions and parameter logic
  - `loss`: objective functions
  - `optimizers`: optimization strategies
  - `evaluation`: fit metrics
  - `workflow`: orchestration (`Fitter`)
- Prefer adding new behavior by extending interfaces, not by tightly coupling modules.
- Avoid circular imports and hidden cross-module side effects.

## NanoOrganizer Integration Guardrails

- Treat `pyFitting` as a stable backend API for GUI-driven workflows.
- Keep public API outputs serialization-friendly (dicts, arrays, DataFrames).
- Do not add GUI dependencies (`PyQt`, `Tk`, etc.) to this package.
- Put integration-specific adapters outside core modules when possible.

## Code Standards

- Follow existing code style and naming.
- Keep functions single-purpose and explicit about inputs/outputs.
- Add brief comments only where logic is non-obvious.
- Prefer backward-compatible changes to public API.

## Test Standards

- All non-trivial changes should include or update tests.
- Add regression tests for every bug fix.
- Keep tests deterministic (fixed random seeds).
- Cover both nominal behavior and failure/validation paths.
- Run before submitting:

```bash
pytest -q
```

## Documentation Standards

- Update docs with behavior changes in the same PR.
- At minimum, update relevant:
  - `README.md` for user-facing behavior
  - `docs/API_REFERENCE.md` for API changes
  - `docs/TESTING.md` for test strategy updates
- Keep examples runnable and aligned with current API.

## Pull Request Checklist

- [ ] Code changes are modular and scoped.
- [ ] Tests added/updated and passing locally.
- [ ] Docs updated for any user-visible/API behavior.
- [ ] Backward compatibility considered (or clearly documented if breaking).
