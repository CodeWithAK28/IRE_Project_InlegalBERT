# Retrieval results (IndicLegalQA test split)

Judgment-level: Hit@k, MRR@10, nDCG@10 (higher is better). Passage-level: P-Hit@1. DRM@5 = share of the top-5 passages from a wrong judgment (lower is better).


## Queries: all (n=1997)

| Method | hit@1 | hit@5 | hit@10 | mrr@10 | ndcg@10 | p_hit@1 | drm@5 |
|---|---|---|---|---|---|---|---|
| BM25 [plain] | 0.594 | 0.733 | 0.782 | 0.653 | 0.684 | 0.344 | 0.623 |
| BM25 [SAC] | 0.695 | 0.808 | 0.845 | 0.742 | 0.767 | 0.423 | 0.427 |

## Queries: named (n=893)

| Method | hit@1 | hit@5 | hit@10 | mrr@10 | ndcg@10 | p_hit@1 | drm@5 |
|---|---|---|---|---|---|---|---|
| BM25 [plain] | 0.705 | 0.819 | 0.856 | 0.751 | 0.776 | 0.362 | 0.507 |
| BM25 [SAC] | 0.933 | 0.980 | 0.991 | 0.953 | 0.962 | 0.538 | 0.104 |

## Queries: unnamed (n=1104)

| Method | hit@1 | hit@5 | hit@10 | mrr@10 | ndcg@10 | p_hit@1 | drm@5 |
|---|---|---|---|---|---|---|---|
| BM25 [plain] | 0.504 | 0.664 | 0.722 | 0.574 | 0.609 | 0.330 | 0.716 |
| BM25 [SAC] | 0.503 | 0.669 | 0.726 | 0.572 | 0.609 | 0.331 | 0.688 |

**Best overall (MRR@10): BM25 [SAC]**
