# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
once it reaches 1.0.

## [Unreleased]

### Added
- Repository hygiene: `LICENSE`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`,
  `SECURITY.md`, issue/PR templates, `CHANGELOG.md`.
- GitHub Actions CI workflow (ruff, mypy, pytest, build validation).
- `Makefile` with `install`, `test`, `lint`, `format`, `typecheck`, `ci`,
  `benchmark`, and `serve` targets.
- `examples/demo_report/` as a small, intentionally-committed example output
  (figures, metrics.csv, report.md) separate from the gitignored `artifacts/`
  directory that holds ad hoc experiment runs.

### Changed
- Expanded `.gitignore` to explicitly cover `reports/`, `logs/`, and other
  generated output alongside the existing `artifacts/` entry.
- Removed dead `DenseRetriever._search_one` helper (unused since `search()`
  batches query embedding directly).

### Removed
- Committed `__pycache__/`, `.pytest_cache/`, and `*.egg-info/` directories
  (these are build/test artifacts and are now solely gitignored, not tracked).
- Raw per-experiment `artifacts/benchmarks/exp_*` dumps from version control
  (regenerable via `scripts/run_benchmark.py`; not meant to be committed).

## [0.1.0] - Initial milestone (M0–M9)

- Core protocols, registries, immutable `ExperimentResult` model.
- Data layer with BEIR dataset registry + seeded subsampling.
- Embedding layer (SentenceTransformers + mock embedder) with caching.
- Sparse (BM25), dense (FAISS Flat/IVF/HNSW + NumPy fallback), and hybrid
  (RRF, weighted, linear interpolation) retrievers.
- Full metric suite (Recall@K, Precision@K, MRR, MAP, nDCG@K, Hit Rate) plus
  system metrics (latency percentiles, QPS, memory) and statistical analysis
  (bootstrap CIs, paired t-test, Wilcoxon).
- Reporting (CSV/JSON/Markdown, plots) and artifact management.
- FastAPI service (`/search`, `/benchmark`, `/metrics`, `/health`).
- LaTeX paper skeleton under `paper/`.
