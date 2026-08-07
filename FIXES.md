# CI/CD and Streamlit Cloud Deployment Fixes

## ROOT CAUSE of the ModuleNotFoundError (fixed 2026-08-07)

Every previous round of fixes (sys.path tweaks, requirements.txt reordering,
removing `-e .`) was treating a symptom, not the cause, and none of them
could have worked. The real bug was in **`.gitignore`**:

```
data/
```

This is an *unanchored* gitignore pattern, so Git treats it as "ignore any
directory named `data`, at any depth" -- not just a root-level `data/`
folder. That silently matched and excluded **`src/retrieval_benchmark/data/`**
(`__init__.py`, `base.py`, `beir.py`, `registry.py`, `subsample.py`) from
every `git add` / commit. The package existed locally the whole time, which
is why local testing looked fine, but it was never actually pushed to
GitHub -- so on Streamlit Cloud the `retrieval_benchmark` package existed
(hence `from retrieval_benchmark.core.result import RetrievalResult` on the
line before the crash worked fine) but its `data` submodule did not, hence:

```
File "app_streamlit.py", line 37, in <module>
    from retrieval_benchmark.data import get_dataset
ModuleNotFoundError
```

**Fix:** anchor the generated-output patterns in `.gitignore` to the repo
root with a leading `/` (`/data/`, `/artifacts/`, `/reports/`, `/results/`,
`/logs/`) so they only match top-level folders and can never again shadow a
same-named package/module anywhere under `src/` or `tests/`. Verified with
`git check-ignore -v` against every file under `src/`, `tests/`, and
`scripts/` -- nothing is ignored except `__pycache__/` and other genuinely
generated files.

**Lesson for next time:** if a "package not found" error survives a fix
that looks correct, check `git status` / `git check-ignore -v <path>` on
the specific missing module before touching import code or dependency
lists again -- the code can be perfectly correct locally and still never
reach the deployed repo.

## Everything below is prior, secondary hygiene -- kept, still valid

## 1. Dependencies Fixes

### Added to `[project.dependencies]` (core):
- `matplotlib>=3.8` - Required by reporting module for plot generation

### Added to `[project.dev]` (testing):
- `matplotlib>=3.8`, `seaborn>=0.13`, `scipy>=1.11`, `types-PyYAML>=6.0`, `types-setuptools>=65.0`

### `requirements.txt` (Streamlit Cloud):
- Lists all runtime deps explicitly (no `-e .`) so install doesn't depend on
  the package build step succeeding.
- `app_streamlit.py` inserts `src/` onto `sys.path` at startup as the
  mechanism that actually makes `retrieval_benchmark` importable on
  Streamlit Cloud. This part was already correct -- see root cause above
  for why it still failed.

## 2. Import Organization Fixes (E402)
- `app_streamlit.py` / `scripts/run_benchmark.py`: `sys.path.insert()` moved
  before package imports; inline `import time` moved to module level.

## 3. Type Checking Configuration (MyPy)
- `ignore_missing_imports = true`, module-specific overrides for untyped
  third-party packages (uvicorn, streamlit, faiss, sentence_transformers,
  torch, pyserini, scipy, seaborn, matplotlib).
- `disallow_untyped_defs = false`, `disallow_incomplete_defs = false`.

## 4. `.streamlit/config.toml`
- Headless mode, logging level, and theme defaults for Cloud deployment.

## Files Modified (this round)
1. `.gitignore` -- anchored patterns so `src/retrieval_benchmark/data/` is
   never again excluded from version control. **This was the actual bug.**
