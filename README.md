# Retrieval System Benchmarking & Scaling Study

[![CI](https://github.com/HarshitJoshi-KGP/retrieval-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/HarshitJoshi-KGP/retrieval-benchmark/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-black)](https://docs.astral.sh/ruff/)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

**Framework for comparing sparse, dense, and hybrid retrieval methods across increasing corpus sizes.**

This is **not** another RAG chatbot. It is a rigorous benchmarking and scaling
study platform designed for:

- Reproducible information retrieval experiments
- Publication-quality evaluation and analysis
- Production-style search infrastructure research
- Clean software engineering practices suitable for graduate admissions,
  research internships, and ML Systems / Search Infrastructure interviews

---

## Table of Contents

- [Motivation](#motivation)
- [Status](#status)
- [Key Features](#key-features)
- [Architecture](#architecture)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Streamlit Dashboard](#streamlit-dashboard)
- [Results: BEIR SciFact](#results-beir-scifact)
- [Example Output](#example-output)
- [API Usage](#api-usage)
- [Project Structure](#project-structure)
- [Configuration & Sweeps](#configuration--sweeps)
- [Reproducibility](#reproducibility)
- [Paper](#paper)
- [Research Motivation & Design Principles](#research-motivation--design-principles)
- [Development](#development)
- [Future Work](#future-work)
- [Citation](#citation)
- [Contributing](#contributing)
- [License](#license)

---

## Motivation

Most public "retrieval benchmark" code is either (a) a single Colab notebook
that only proves one embedding model works on one dataset once, or (b) buried
inside a much larger RAG framework where you can't isolate the retrieval
layer to actually measure it. Neither answers the question a search/IR team
actually has:

> *As my corpus grows from 1K → 100K → 1M documents, how do quality
> (Recall/nDCG/MRR), latency (P50/P95), throughput (QPS), memory, and index
> build time trade off across BM25, dense, and hybrid retrieval — and are the
> differences I'm seeing statistically significant, or noise?*

This project exists to answer that question directly, with the same rigor
you'd want in a systems paper: fixed seeds, config hashing, git SHA + hardware
capture per run, bootstrap confidence intervals, and paired significance
tests — not just a leaderboard screenshot.

## Status

| Milestone | Description | Status |
|-----------|-------------|--------|
| M0 | Project skeleton, core abstractions, registries, result model, experiment tracking, structured logging, hardware capture | **Done** |
| M1 | Data layer + Dataset registry | **Done** |
| M2 | Embedding layer + Model registry | **Done** |
| M3 | Sparse retriever (BM25 / Pyserini) | **Done** |
| M4 | Dense retriever + FAISS indexes | **Done** |
| M5 | Hybrid fusion + parameter sweeps | **Done** |
| M6 | Full metric suite + statistical analysis | **Done** |
| M7 | Reporting, plots, artifact management | **Done** |
| M8 | FastAPI service | **Done** |
| M9 | Paper skeleton + reproducibility hardening | **Done** |
| M10 | Full BEIR-scale (100K+) run with real embedding models on GPU | Planned — see [Future Work](#future-work) |

## Key Features

- **Sparse:** BM25 (pure-Python, dependency-free) with an optional Pyserini/Lucene backend path
- **Dense:** SentenceTransformers (BGE, E5, MiniLM) + FAISS Flat / IVF / HNSW, with an automatic NumPy-exact fallback when FAISS isn't installed
- **Hybrid:** Reciprocal Rank Fusion (RRF), Weighted Score Fusion, Linear Interpolation
- **Datasets:** BEIR registry (SciFact, FiQA, NFCorpus, …) with seeded subsampling, plus a synthetic offline dataset for dependency-free testing
- **Metrics:** Recall@K, Precision@K, MRR, MAP, nDCG@K, Hit Rate — plus system metrics (latency percentiles, QPS, peak memory, index build time)
- **Statistics:** Bootstrap confidence intervals, paired t-test, Wilcoxon signed-rank test
- **Tracking:** Config hash, git SHA, hardware snapshot (CPU/GPU/RAM), versioned artifacts per experiment
- **API:** FastAPI service (`/search`, `/benchmark`, `/metrics`, `/health`)
- **Reports:** CSV, JSON, Markdown, and publication-quality plots generated automatically

## Architecture

Dependencies flow in one direction — data feeds embeddings, embeddings feed
indexes, indexes feed retrieval, retrieval feeds evaluation, and every stage
is captured by the experiment tracker. Every box below is a `Protocol` +
`Registry` pair (see [`core/protocols.py`](src/retrieval_benchmark/core/protocols.py)),
so adding a new dataset, embedder, index, retriever, fusion method, or metric
never requires touching the runner.

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Dataset   │ ──▶ │  Embedder   │ ──▶ │    Index    │ ──▶ │  Retriever  │
│ (BEIR /     │     │ (Sentence-  │     │ (FAISS Flat/│     │ (Sparse /   │
│ synthetic)  │     │ Transformer │     │ IVF/HNSW /  │     │ Dense /     │
│             │     │  / mock)    │     │ NumPy exact)│     │ Hybrid)     │
└─────────────┘     └─────────────┘     └─────────────┘     └──────┬──────┘
                                                                    │
                                                                    ▼
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Reporting  │ ◀── │  Analysis   │ ◀── │ Evaluation  │ ◀── │ QueryResult │
│ (CSV/JSON/  │     │ (Bootstrap  │     │ (Recall/MRR/│     │  (per-query │
│  Markdown/  │     │  CI, paired │     │  nDCG/MAP/  │     │  ranked docs│
│  plots)     │     │  t-test,    │     │  Hit Rate + │     │  + latency) │
│             │     │  Wilcoxon)  │     │  system m.) │     │             │
└─────────────┘     └─────────────┘     └─────────────┘     └─────────────┘
        ▲
        │
┌───────┴─────────────────────────────────────────────────────────────────┐
│                        ExperimentTracker                                │
│   config hash · git SHA · hardware snapshot · seed · wall-clock time    │
└───────────────────────────────────────────────────────────────────────  ┘
```

The hybrid retriever composes a sparse + a dense retriever and a fusion
strategy rather than being a separate implementation — see
[`retrievers/hybrid/hybrid_retriever.py`](src/retrieval_benchmark/retrievers/hybrid/hybrid_retriever.py).

## Installation

```bash
git clone https://github.com/HarshitJoshi-KGP/retrieval-benchmark.git
cd retrieval-benchmark

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # core + tests, no heavy ML deps required
```

Install only the extras you need:

```bash
pip install -e ".[dense]"     # torch, sentence-transformers, faiss-cpu
pip install -e ".[sparse]"    # pyserini (requires a JVM)
pip install -e ".[api]"       # fastapi, uvicorn
pip install -e ".[analysis]"  # matplotlib, seaborn, scipy, statsmodels
pip install -e ".[all]"       # everything above, including dev tools
```

The core install has **no torch/faiss/pyserini dependency** — the test suite
and the demo benchmark below run entirely offline via a mock embedder and a
synthetic dataset, so you can validate the framework before installing any
heavy ML dependencies.

## Quick Start

```bash
# Unit tests (offline, no extras required)
pytest tests/unit -q
# or: make test

# End-to-end demo benchmark (offline, mock embeddings)
python scripts/run_benchmark.py \
  --dataset synthetic-scifact \
  --retrievers bm25 dense hybrid \
  --corpus-sizes 50 100 \
  --top-k 10 \
  --output artifacts/reports/demo
# or: make benchmark

# API server
retrieval-benchmark serve --port 8000
# or: uvicorn retrieval_benchmark.api.app:app --port 8000
# or: make serve
```

## Streamlit Dashboard

An interactive dashboard (`app_streamlit.py`) is included for exploring the
same bm25/dense/hybrid comparison from a browser instead of the CLI --
pick retrievers, corpus sizes, and metrics, and see the metrics table,
quality/latency/throughput charts, and a live search box update in
response. It uses the same offline mock embedder and synthetic dataset as
the CLI quick-start above, so it needs no downloads or API keys.

Run it locally:

```bash
pip install -e ".[streamlit]"
streamlit run app_streamlit.py
```

Deploy it on [Streamlit Community Cloud](https://streamlit.io/cloud) for
free:

1. Push this repo to GitHub (see [Installation](#installation) above).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with
   GitHub, and click **New app**.
3. Pick this repo/branch, and set **Main file path** to `app_streamlit.py`.
4. Deploy. Streamlit Cloud installs from `requirements.txt` at the repo
   root automatically -- no extra configuration needed.

## Results: BEIR SciFact

Real-data run on the full SciFact test split (300 queries, 5,183 documents), using
`all-MiniLM-L6-v2` embeddings, a FAISS Flat index and RRF (k = 60). Per-query
nDCG@10 is compared with paired t-tests and Wilcoxon signed-rank tests; 95% CIs
come from a 1,000-resample bootstrap. The BM25 and MiniLM scores match published
BEIR/MTEB figures (~0.665 and ~0.645), which cross-checks the pipeline.

Embedder `all-MiniLM-L6-v2`, index `faiss_flat`, RRF k=60, candidates=100. 95% CIs: percentile bootstrap, 1000 resamples.

| Method | nDCG@10 [95% CI] | Recall@100 [95% CI] | Search ms/query |
|---|---|---|---|
| BM25 | 0.662 [0.618, 0.706] | 0.883 [0.847, 0.915] | 9.40 |
| Dense (all-MiniLM-L6-v2) | 0.645 [0.598, 0.690] | 0.925 [0.895, 0.955] | 5.00 |
| Hybrid (RRF) | 0.688 [0.642, 0.731] | 0.954 [0.930, 0.976] | 9.55 |

| Comparison (nDCG@10) | Diff [95% CI] | Paired t p | Wilcoxon p | Better / worse / tied |
|---|---|---|---|---|
| Hybrid (RRF) vs BM25 | +0.025 [+0.005, +0.047] | 0.0154 | 0.00705 | 62 / 28 / 210 |
| Hybrid (RRF) vs Dense (all-MiniLM-L6-v2) | +0.043 [+0.015, +0.070] | 0.00423 | 0.00186 | 87 / 37 / 176 |
| Dense (all-MiniLM-L6-v2) vs BM25 | -0.017 [-0.057, +0.019] | 0.379 | 0.256 | 67 / 73 / 160 |

Files: [`examples/scifact_report/`](examples/scifact_report/) (summary, per-query scores).
Reproduce:

```bash
curl -O https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
unzip scifact.zip -d data/
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dense,analysis]"
python scripts/run_scifact_eval.py --data-dir data/scifact --embedder all-MiniLM-L6-v2 --output examples/scifact_report
```

## Example Output

The command above (with a slightly larger synthetic corpus) produces a
Markdown report, a metrics CSV, and publication-style plots. A checked-in
copy lives under [`examples/demo_report/`](examples/demo_report/) — this is a
small, static example kept in version control on purpose (unlike
`artifacts/`, which holds ad hoc runs and is gitignored).

**Benchmark summary** (synthetic SciFact corpus, mock 384-dim embedder, top-5):

| Retriever | Corpus | Recall@10 | MRR | nDCG@10 | P50 lat (ms) | QPS |
|---|---|---|---|---|---|---|
| BM25 | 40 docs | 1.000 | 1.000 | 1.000 | 0.05 | 17,958 |
| BM25 | 80 docs | 1.000 | 1.000 | 1.000 | 0.09 | 10,423 |
| Dense (mock embedder + NumPy flat) | 40 docs | 0.067 | 0.133 | 0.070 | 0.16 | 6,284 |
| Dense (mock embedder + NumPy flat) | 80 docs | 0.067 | 0.120 | 0.065 | 0.18 | 5,438 |
| Hybrid (BM25 + Dense, RRF) | 40 docs | 0.400 | 0.465 | 0.338 | 0.30 | 2,983 |
| Hybrid (BM25 + Dense, RRF) | 80 docs | 0.233 | 0.370 | 0.223 | 0.48 | 1,838 |

Full table (all metrics) and figures: [`examples/demo_report/report.md`](examples/demo_report/report.md).

> **Read these numbers correctly:** the "dense" row above uses a random
> **mock** embedder (see [`embeddings/mock.py`](src/retrieval_benchmark/embeddings/mock.py)),
> not a real sentence-transformer model — this demo is a *pipeline
> correctness check*, not a claim that BM25 beats dense retrieval. BM25
> scoring 1.0 here is expected: the synthetic corpus is small and
> lexically distinctive by construction. Run with `--embedder bge-small`
> (requires the `dense` extra) against a real BEIR dataset for a
> meaningful quality comparison — see [Future Work](#future-work).

## API Usage

```bash
curl -s http://localhost:8000/health | jq
```

```bash
curl -s -X POST http://localhost:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"climate science","retriever":"bm25","dataset":"synthetic-scifact","top_k":5}'
```

```bash
curl -s -X POST http://localhost:8000/benchmark \
  -H 'Content-Type: application/json' \
  -d '{
        "dataset": "synthetic-scifact",
        "retrievers": ["bm25", "dense", "hybrid"],
        "corpus_sizes": [50, 100],
        "top_k": 10
      }'
```

```bash
curl -s http://localhost:8000/metrics | jq
```

See [`api/schemas.py`](src/retrieval_benchmark/api/schemas.py) for the full
request/response models.

## Project Structure

```
retrieval-benchmark/
├── .github/                 # Issue/PR templates, CI workflow
├── configs/                 # YAML configs (dataset, embedder, index, retriever, sweep)
├── src/retrieval_benchmark/
│   ├── core/                # Protocols, Registry, Result model, Exceptions
│   ├── data/                # Dataset registry, BEIR loaders, subsampling
│   ├── embeddings/          # Model registry, SentenceTransformers, cache, mock
│   ├── indexes/             # FAISS Flat/IVF/HNSW, NumPy exact
│   ├── retrievers/          # Sparse, Dense, Hybrid + fusion
│   ├── evaluation/          # Plugin metrics + system metrics
│   ├── experiments/         # Tracker, parameter sweeper
│   ├── analysis/            # Bootstrap CI, significance tests
│   ├── reporting/           # Plots, Markdown, CSV/JSON, artifacts
│   ├── api/                 # FastAPI app
│   └── utils/               # Logging, seed, hardware
├── scripts/run_benchmark.py # CLI entry point for the end-to-end pipeline
├── examples/demo_report/    # Small, checked-in example output (see above)
├── paper/                   # LaTeX paper skeleton
├── docker/                  # Dockerfile + docker-compose for the API service
├── tests/unit/               # Offline-first unit tests (mock embedder + synthetic data)
└── artifacts/                # Ad hoc experiment outputs — gitignored, regenerate locally
```

## Configuration & Sweeps

List-valued YAML fields expand into a Cartesian product of concrete
experiment configs:

```yaml
retriever: [bm25, dense, hybrid]
corpus_size: [1000, 10000, 100000]
top_k: [10, 100]
```

See [`configs/sweep/example_sweep.yaml`](configs/sweep/example_sweep.yaml)
and [`experiments/sweeper.py`](src/retrieval_benchmark/experiments/sweeper.py).
The root [`configs/config.yaml`](configs/config.yaml) composes
dataset/embedder/index/retriever/fusion/metric defaults, following the same
`defaults:` list pattern as Hydra-style configs.

## Reproducibility

Every experiment records, via [`ExperimentTracker`](src/retrieval_benchmark/experiments/tracker.py):

- Experiment ID & configuration hash
- Git commit SHA & branch (when run inside a git repo)
- Python / NumPy / PyTorch / FAISS / CUDA versions
- CPU model, GPU model, RAM
- Random seed & wall-clock time
- Artifact paths under `artifacts/{kind}/{experiment_id}/`

**Seed handling:** a single `--seed` (default `42`) flows through dataset
subsampling, bootstrap resampling, and any stochastic index construction
(e.g. HNSW). Re-running the same config + seed should reproduce the same
`config_hash` and, on the same hardware, the same quality metrics.

Docker (runs the API service in a container):

```bash
docker compose -f docker/docker-compose.yml up --build
```

## Paper

A LaTeX skeleton lives under [`paper/`](paper/):

- Introduction, Related Work, Methodology, Experimental Setup
- **Results** — placeholder tables/figures, explicitly marked as such; fill
  in from `artifacts/reports/` after running real experiments. This
  repository does not invent or pre-fill experimental numbers.
- Discussion, Error Analysis, Limitations, Future Work

```bash
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
# or: make paper
```

## Research Motivation & Design Principles

1. **Clean architecture** — dependency direction: data → embeddings → indexes → retrieval → evaluation → tracking
2. **Registries & protocols** — extend without modifying the runner
3. **Immutable results** — hierarchical `ExperimentResult` model
4. **Config-driven** — YAML + parameter sweeps, Cartesian expansion
5. **Research-grade metrics** — quality metrics + systems metrics + statistical significance, not just point estimates
6. **Offline-first tests** — mock embedder + synthetic dataset, so `pytest tests/unit` never needs network access or GPU hardware
7. **Honest reporting** — placeholders stay placeholders until real experiments are run; see the [Example Output](#example-output) caveat above

## Development

```bash
make install       # editable install, core + dev extras
make test          # pytest -q
make lint          # ruff check
make format        # ruff format (auto-fix)
make typecheck     # mypy --strict on src/
make ci            # lint + typecheck + test — same checks as GitHub Actions
```

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the full developer setup guide,
coding conventions, and PR checklist. CI (`.github/workflows/ci.yml`) runs
ruff, mypy, pytest (3.10/3.11/3.12), an end-to-end smoke test of the
quick-start command, and a build/package validation on every push and PR.

## Future Work

- Full-scale runs (100K–1M docs) on real BEIR datasets with real embedding
  models (BGE/E5) on GPU, replacing the mock-embedder demo numbers above
- Exhaustive IVF/HNSW hyperparameter sweeps (currently reasonable defaults,
  not tuned — see `paper/sections/08_limitations.tex`)
- Wired-up Pyserini/Lucene indexing path for a true sparse baseline beyond
  pure-Python BM25
- Multilingual BEIR evaluation (current scope is English-centric)
- Domain-adaptive fine-tuning comparison (current scope is off-the-shelf models only)

## Citation

If you use this framework in academic work, please cite it via the paper
skeleton under `paper/` once results are filled in, or reference the
repository directly:

```bibtex
@software{retrieval_benchmark,
  title  = {Retrieval System Benchmarking \& Scaling Study},
  author = {{Retrieval Benchmark Contributors}},
  year   = {2026},
  url    = {https://github.com/HarshitJoshi-KGP/retrieval-benchmark},
  license = {Apache-2.0}
}
```

## Contributing

Contributions are welcome! Please read [`CONTRIBUTING.md`](CONTRIBUTING.md)
for the development setup, coding conventions, and PR checklist, and
[`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) for community expectations.
Security issues should be reported per [`SECURITY.md`](SECURITY.md), not as
public issues.

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
