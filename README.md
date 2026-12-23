# Retrieval Benchmark

[![CI](https://github.com/HarshitJoshi-KGP/retrieval-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/HarshitJoshi-KGP/retrieval-benchmark/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/demo-Streamlit-ff4b4b.svg)](https://appapppy-kqkzmn9ykbbpssjr86qvxx.streamlit.app/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

Compares three ways to search a document collection: by words (BM25), by meaning (dense vectors), and by
both (hybrid). It reports whether each difference is statistically significant, not only which score is
higher.

## Results on real data

BEIR SciFact: 300 scientific claims searched against 5,183 abstracts, using `all-MiniLM-L6-v2` embeddings,
an exact FAISS index and reciprocal rank fusion (k = 60).

| Method | nDCG@10 [95% CI] | Recall@100 [95% CI] | ms per query |
|---|---|---|---|
| BM25 | 0.662 [0.618, 0.706] | 0.883 [0.847, 0.915] | 9.4 |
| Dense | 0.645 [0.598, 0.690] | 0.925 [0.895, 0.955] | 5.0 |
| **Hybrid** | **0.688 [0.642, 0.731]** | **0.954 [0.930, 0.976]** | 9.6 |

| Comparison | nDCG@10 difference [95% CI] | Wilcoxon p | Queries better / worse / tied |
|---|---|---|---|
| Hybrid and BM25 | +0.025 [+0.005, +0.047] | 0.007 | 62 / 28 / 210 |
| Hybrid and dense | +0.043 [+0.015, +0.070] | 0.002 | 87 / 37 / 176 |
| Dense and BM25 | −0.017 [−0.057, +0.019] | 0.26 | 67 / 73 / 160 |

* Hybrid is better than either method alone, by a small but significant margin.
* Dense and BM25 are not significantly different here.
* The BM25 and dense scores match published BEIR figures (about 0.665 and 0.645), which checks the pipeline.

[Summary and per-query scores](examples/scifact_report/)

## How it works

```
dataset → embedder → index → retriever → metrics → significance tests → report
             └─────── each step is a plug-in behind a small interface ───────┘
```

| Part | Options |
|---|---|
| Retrievers | BM25 in plain Python, dense, hybrid |
| Fusion | reciprocal rank fusion, weighted scores, linear interpolation |
| Indexes | FAISS Flat, IVF and HNSW, or exact search in NumPy |
| Datasets | BEIR (SciFact, FiQA, NFCorpus and others), or a small synthetic set that works offline |
| Metrics | nDCG, recall, precision, MRR, MAP, hit rate, latency, throughput, memory, build time |
| Statistics | bootstrap intervals, paired t-test, Wilcoxon signed-rank test |

Every run records its settings, seed, git commit and hardware. To add a dataset, index or metric, register a
class; the runner does not change.

## Run

```bash
pip install -e ".[dev]"            # small install, no PyTorch or FAISS
python scripts/run_benchmark.py --dataset synthetic-scifact --retrievers bm25 dense hybrid \
  --corpus-sizes 50 100 --top-k 10 --output artifacts/reports/demo
```

This quick start uses **random vectors in place of a real embedding model**. It shows that the pipeline works;
its dense and hybrid scores mean nothing.

To reproduce the SciFact results:

```bash
curl -O https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
unzip scifact.zip -d data/
pip install -e ".[dense,analysis]"
python scripts/run_scifact_eval.py --data-dir data/scifact --embedder all-MiniLM-L6-v2 --output examples/scifact_report
```

### Dashboard

```bash
pip install -r requirements.txt
streamlit run app_streamlit.py
```

Opens on the SciFact results above, and can run the pipeline live on the synthetic set. To host it on Streamlit
Community Cloud, set the main file to `app_streamlit.py`. No secrets needed.

### API

```bash
pip install -e ".[api]"
uvicorn retrieval_benchmark.api.app:app --port 8000      # docs at http://127.0.0.1:8000/docs
curl -X POST localhost:8000/search -H 'Content-Type: application/json' \
  -d '{"query": "climate science", "retriever": "bm25", "dataset": "synthetic-scifact", "top_k": 5}'
```

## Test

```bash
pip install -e ".[dev,api,analysis,streamlit]" httpx httpx2
pytest tests/unit -q
```

The tests run offline.

## Project layout

```
src/retrieval_benchmark/   data, embeddings, indexes, retrievers, evaluation, analysis, reporting, api
scripts/                   run_benchmark.py, run_scifact_eval.py
configs/                   YAML settings; lists expand into parameter sweeps
examples/                  scifact_report (real data), demo_report (synthetic)
paper/                     LaTeX outline with placeholder results
```

## Limitations

* One dataset, one small embedding model and English only.
* The planned study of how each method scales past 100,000 documents has not been run.
* IVF and HNSW use default settings, not tuned ones.
* The Lucene (Pyserini) BM25 path is not connected.

See [CONTRIBUTING.md](CONTRIBUTING.md) for development. Licensed under [Apache 2.0](LICENSE).
