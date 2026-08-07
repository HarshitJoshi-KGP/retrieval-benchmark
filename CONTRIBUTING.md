# Contributing to retrieval-benchmark

Thanks for considering a contribution! This project aims to stay small, correct,
and easy to extend — please keep that in mind when proposing changes.

## Development setup

```bash
git clone https://github.com/HarshitJoshi-KGP/retrieval-benchmark.git
cd retrieval-benchmark
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

Optional extras (install only what you need):

```bash
pip install -e ".[dense]"     # torch, sentence-transformers, faiss-cpu
pip install -e ".[sparse]"    # pyserini (requires a JVM)
pip install -e ".[api]"       # fastapi, uvicorn
pip install -e ".[analysis]"  # matplotlib, seaborn, scipy, statsmodels
pip install -e ".[all]"       # everything above + dev tools
```

## Common tasks

A `Makefile` wraps the commands below:

```bash
make install     # editable install with dev extras
make test        # pytest -q
make lint         # ruff check
make format       # ruff format
make typecheck   # mypy
make ci          # lint + typecheck + test, same as CI
```

## Before opening a PR

1. **Add or update tests.** New retrievers, indexes, metrics, or fusion methods
   should ship with unit tests in `tests/unit/`. Bug fixes should include a
   regression test.
2. **Run the full local CI equivalent**: `make ci`. All four checks
   (ruff, mypy, pytest) run in GitHub Actions on every push and PR — please
   don't rely on CI to find lint/type errors for you.
3. **Keep the abstraction boundaries.** New components should implement the
   relevant `Protocol` in `core/protocols.py` and register themselves via the
   appropriate registry (`retriever_registry`, `index_registry`,
   `embedder_registry`, `metric_registry`, `fusion_registry`, `dataset_registry`)
   rather than being special-cased in the runner or API layer.
4. **Don't invent benchmark numbers.** If your change affects `paper/` or
   `examples/demo_report/`, regenerate them by actually running
   `scripts/run_benchmark.py` — never hand-edit result tables.
5. **Keep PRs focused.** Prefer several small PRs over one large one;
   unrelated formatting-only changes make review harder.

## Code style

- Formatting and linting: [ruff](https://docs.astral.sh/ruff/) (`make format`, `make lint`).
- Type hints are required on new public functions/methods; `mypy --strict` runs in CI.
- Prefer `from __future__ import annotations` at the top of new modules (existing convention).
- Docstrings: short one-line summary is enough for private helpers; public
  classes/functions in `core/`, `retrievers/`, `evaluation/`, and `api/` should
  document parameters and return shape, following the existing style.

## Reporting bugs / requesting features

Please use the issue templates under `.github/ISSUE_TEMPLATE/`. For bugs,
include:

- Python version, OS, and installed extras (`dense`/`sparse`/`api`/`analysis`)
- The exact command or config that reproduces the issue
- Full traceback, if any

## Code of Conduct

By participating in this project you agree to abide by the
[Code of Conduct](CODE_OF_CONDUCT.md).
