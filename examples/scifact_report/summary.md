# SciFact results (300 test queries, 5183 docs)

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
