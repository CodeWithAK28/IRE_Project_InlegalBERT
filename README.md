# Legal IR Project: InLegalBERT Dense + Hybrid Retrieval

You type a legal query. The system returns the matching Supreme Court judgments from the
IndicLegalQA corpus (preprocessed output: 9,986 passages from 1,253 judgments). For each
judgment it also shows the passages that matched.

```
query ──► query processing (rules: citations, "phrases", stop words)
            │
            ├──► InLegalBERT dense  (cosine on mean-pooled embeddings)  ┐
            └──► BM25 sparse        (unigrams + bigrams + sec_302_ipc)  ┴─► hybrid fusion ─► best passage per judgment ─► ranked judgments
```

## 1. Setup (once)

```bash
cd legal_ir_project
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Put preprocessed file at `data/IndicLegalQA_preprocessed.json`. A copy is already included.
You can also pass `--data path/to/legal_entities_lookup.csv`.

The first run downloads InLegalBERT (`law-ai/InLegalBERT`, about 440 MB) from HuggingFace.
It then embeds all passages once, which takes about 5–10 min on a CPU and under 1 min on a GPU,
and caches the embeddings in `cache/`. Later runs start in a few seconds.

## 2. Run it

```bash
# quick check that everything is installed (BM25 only, no model download)
python main.py search "dowry death u/s 304B IPC" --no-dense

# interactive search (hybrid InLegalBERT + BM25)
python main.py

# single queries
python main.py search "cheque dishonour Section 138 NI Act" --k 5
python main.py search "\"dying declaration\" conviction of husband for murder of wife" --mode dense
python main.py search "anticipatory bail economic offence" --mode hybrid --alpha 0.6

# web demo: search, see the ranked judgments, rate the ranking (http://127.0.0.1:8000)
python main.py serve
python main.py feedback                                   # summary of the collected ratings

# evaluation: BM25 vs InLegalBERT dense vs hybrid (writes results/)
python main.py evaluate

# OPTIONAL: fine-tune InLegalBERT for retrieval on the train questions, then re-evaluate
python main.py finetune --epochs 1
python main.py evaluate --model models/inlegalbert-legalqa
python main.py --model models/inlegalbert-legalqa          # search with the fine-tuned model
```

Commands inside interactive mode:

| command | effect |
|---|---|
| `:mode dense` / `:mode bm25` / `:mode hybrid` | switch retriever |
| `:alpha 0.7` | dense weight in hybrid |
| `:fusion rrf` | Reciprocal Rank Fusion instead of weighted score fusion |
| `:k 10` | number of judgments to show |
| `:compare <query>` | top-k from BM25, dense and hybrid side by side |
| `:feedback` | Mean Feedback Score so far, per retriever and query type |
| `:quit` | exit |

After each search you are asked to rate the ranking (Enter skips; `--no-feedback` turns it off).

Query tips: put exact phrases in `"quotes"`. Cite sections any way you like (`u/s 302 IPC`,
`Section 302 of the Indian Penal Code`, `S. 302 IPC`); they all normalize to `sec_302_ipc`.

## 3. How it works

| Step | File | What it does |
|---|---|---|
| Query and text processing | `legal_ir/text_utils.py` | Follows preprocessing plan: citation normalization (`u/s 304B & 498A of the IPC` → `sec_304b_ipc sec_498a_ipc`), `Order VII Rule 11` → `order_7_rule_11`, `Article 226` → `art_226`, "quoted" phrase tokens, legal stop words, unigrams + bigrams, abbreviation expansion for the dense query (`IPC` → `IPC (Indian Penal Code)`, as in `answer_enriched`) |
| Corpus + **SAC** | `legal_ir/corpus.py` | One passage per answer. Each passage is prefixed with a ~150-character fingerprint of its judgment (case name, year, statutes, main issue). This is **Summary-Augmented Chunking** from the base paper. |
| Dense | `legal_ir/dense.py` | InLegalBERT, mean pooling, L2-normalized, cosine similarity, embeddings cached |
| Sparse | `legal_ir/sparse.py` | Okapi BM25 (k1=1.5, b=0.75) on the same tokens. BM25 can replace it if it exposes `scores(tokens) -> np.ndarray`. |
| Hybrid | `legal_ir/retriever.py` | Top-200 candidates from each retriever, min-max normalized, `alpha·dense + (1−alpha)·bm25` (or RRF). Adds a citation boost when the query's section numbers are cited in a judgment and a phrase boost for exact quoted phrases. Passages are then aggregated to judgments by MaxP (best passage score). |
| Evaluation | `legal_ir/evaluate.py` | Held-out 20% of the dataset questions (seed 42; questions are never indexed) |
| Fine-tuning (optional) | `legal_ir/finetune.py` | Contrastive (InfoNCE) training on the train questions only. Passages from the same judgment are masked so they are not counted as negatives. |

### Metrics (`results/`)

* **Hit@1/3/5/10, MRR@10, nDCG@10**: was the correct judgment returned, and at what rank?
* **P-Hit@1/10**: was the exact answer passage retrieved?
* **DRM@k (Document-Level Retrieval Mismatch, from the base paper)**: the share of the top-k
  passages that come from the wrong judgment. Lower is better.
* Each metric is also reported separately for **named** queries (the question mentions a party
  name) and **unnamed** queries (it doesn't, e.g. "What did the dying declaration state?").

Output files: `metrics.csv`, `metrics.json`, `results.md` (tables for the report),
`per_query_best_method.csv`, `mrr_by_method.png`, `hit10_and_drm.png` and `best_config.json`.
`main.py` automatically uses the best hybrid alpha found by `evaluate`.

### User feedback on rankings (`legal_ir/feedback.py`, `legal_ir/webapp.py`)

After a search the user rates the whole ranking: **0** (bad), **0.25**, **0.5**, **0.75**, **1** (best:
the wanted judgment is at the top). This works in the terminal (`python main.py`) and in the web demo
(`python main.py serve`; `/?q=<query>` opens it with a search already run). Each rating is appended to
`feedback/feedback.jsonl` with the query, its type, the retriever setting (mode / alpha / fusion) and the
judgments shown. `python main.py feedback` reports the **Mean Feedback Score** `MFS = (1/N)·Σ rᵢ` and the
satisfaction rate (share of ratings ≥ 0.75), overall, per retriever and per query type. Offline metrics
need a known gold judgment, but these ratings work on real queries that have none.

## 4. Useful flags

`--device cpu|cuda|mps` · `--batch-size 16` (lower it if you run out of memory) · `--no-sac`
(index plain passages) · `--pooling cls` · `--max-queries 300` (faster evaluation) · `--quick`
(skip the plain/no-SAC ablation) · `--json` (machine-readable search output) · `--port 8000`
(web demo) · `--feedback-file PATH` · `--no-feedback`
