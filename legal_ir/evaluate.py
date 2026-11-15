"""
Evaluation of BM25 vs InLegalBERT-dense vs Hybrid on IndicLegalQA (Krish's output).

Queries      : the `question` column of a held-out TEST split (20%, fixed seed).
               Questions are never indexed - only answers are - so there is no leakage.
Ground truth : the judgment (case_name) the question was written about, and the exact
               answer passage.

Metrics (judgment level - "did we return the right document?")
    Hit@1/3/5/10, MRR@10, nDCG@10
Metrics (passage level)
    P-Hit@1/10   : the exact answer passage is in the top 1 / 10 passages
    DRM@k        : Document-Level Retrieval Mismatch from the base paper -
                   share of the top-k passages that come from a WRONG judgment (lower = better)

Queries are also split into
    named   : the question names a party of the case (e.g. "...in Satpal vs. State of Haryana?")
    unnamed : no party name (e.g. "What did the dying declaration of the victim state?")
because the two behave very differently (names are easy for BM25, hard for embeddings).
"""
from __future__ import annotations

import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np

from .retriever import LegalRetriever, SearchConfig
from .text_utils import STOPWORDS, process_query

GENERIC_NAME_WORDS = STOPWORDS | set("""
state union india ltd limited pvt private co company corporation government govt the of and others
anr ors through thr lrs lr lrs. dead deceased by etc commissioner director officer secretary
municipal authority board bank national insurance central district collector police inspector
general chief tax income vs v appellant respondent petitioner m/s new old delhi maharashtra
uttar pradesh punjab haryana tamil nadu karnataka kerala bihar gujarat rajasthan madhya west bengal
andhra telangana orissa odisha assam jharkhand himachal jammu kashmir uttarakhand goa
""".split())


def split_queries(n: int, test_frac: float = 0.2, seed: int = 42) -> tuple[list[int], list[int]]:
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    cut = int(n * test_frac)
    return sorted(idx[cut:]), sorted(idx[:cut])     # train, test


def is_named(question: str, case_name: str) -> bool:
    toks = {t for t in re.findall(r"[a-z]+", case_name.lower()) if len(t) > 3 and t not in GENERIC_NAME_WORDS}
    q = set(re.findall(r"[a-z]+", question.lower()))
    return bool(toks & q)


def _metrics_one(ranked_cases, ranked_pass, gold_case, gold_pid, case_of) -> dict:
    ranked_cases = list(ranked_cases)
    r = ranked_cases.index(gold_case) + 1 if gold_case in ranked_cases else None
    m = {
        "hit@1": float(r == 1) if r else 0.0,
        "hit@3": float(r is not None and r <= 3),
        "hit@5": float(r is not None and r <= 5),
        "hit@10": float(r is not None and r <= 10),
        "mrr@10": 1.0 / r if r else 0.0,
        "ndcg@10": 1.0 / math.log2(r + 1) if r else 0.0,
        "p_hit@1": float(len(ranked_pass) > 0 and ranked_pass[0] == gold_pid),
        "p_hit@10": float(gold_pid in list(ranked_pass[:10])),
    }
    for k in (1, 5, 10):
        top = ranked_pass[:k]
        m[f"drm@{k}"] = float(np.mean(case_of[top] != gold_case)) if len(top) else 1.0
    return m


def run_method(retr: LegalRetriever, pqs, qvecs, gold_cases, gold_pids, cfg: SearchConfig, keep_rows=False):
    rows, per = [], []
    for i, pq in enumerate(pqs):
        qv = qvecs[i] if qvecs is not None else None
        tc, tp, *_ = retr.rank(pq, qv, cfg, k=10)
        m = _metrics_one(tc, tp, gold_cases[i], gold_pids[i], retr.case_of)
        per.append(m)
        if keep_rows:
            rows.append({"top5": [retr.cases[c].case_name for c in tc[:5]], **m})
    agg = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
    return agg, per, rows


def evaluate(passages, cases, encoder, out_dir="results", cache_dir="cache", test_frac=0.2,
             seed=42, max_queries=None, quick=False, model_label="InLegalBERT"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _, test = split_queries(len(passages), test_frac, seed)
    if max_queries:
        test = test[:max_queries]
    qs = [passages[i] for i in test]
    gold_cases = [p.case_id for p in qs]
    gold_pids = [p.pid for p in qs]
    named = np.array([is_named(p.question, p.case_name) for p in qs])
    pqs = [process_query(p.question) for p in qs]
    print(f"\n[eval] {len(qs)} test queries  (named={named.sum()}, unnamed={(~named).sum()})  "
          f"| corpus: {len(passages)} passages / {len(cases)} judgments")

    variants = {"SAC": True} if quick else {"plain": False, "SAC": True}
    retrievers = {}
    for name, sac in variants.items():
        retrievers[name] = LegalRetriever(passages, cases, encoder=encoder, cache_dir=cache_dir, use_sac=sac)

    methods = []
    for name in variants:
        methods.append((f"BM25 [{name}]", name, SearchConfig(mode="bm25")))
        if encoder is not None:
            methods.append((f"{model_label} dense [{name}]", name, SearchConfig(mode="dense")))
    if encoder is not None:
        for a in (0.3, 0.5, 0.7):
            methods.append((f"Hybrid a={a} [SAC]", "SAC", SearchConfig(mode="hybrid", alpha=a)))
        methods.append(("Hybrid RRF [SAC]", "SAC", SearchConfig(mode="hybrid", alpha=0.5, fusion="rrf")))

    qvec_cache = {}
    results, per_query = [], {}
    for label, var, cfg in methods:
        retr = retrievers[var]
        if retr.encoder is not None and var not in qvec_cache:
            t0 = time.time()
            qvec_cache[var] = retr.encode_queries(pqs)
            print(f"[eval] encoded {len(pqs)} queries in {time.time()-t0:.1f}s")
        t0 = time.time()
        agg, per, rows = run_method(retr, pqs, qvec_cache.get(var), gold_cases, gold_pids, cfg, keep_rows=True)
        dt = (time.time() - t0) / max(len(pqs), 1) * 1000
        rec = {"method": label, "subset": "all", "n": len(pqs), **agg, "ms/query": dt}
        results.append(rec)
        for subset, mask in (("named", named), ("unnamed", ~named)):
            if mask.sum():
                sub = {k: float(np.mean([per[i][k] for i in np.where(mask)[0]])) for k in per[0]}
                results.append({"method": label, "subset": subset, "n": int(mask.sum()), **sub, "ms/query": dt})
        per_query[label] = rows
        print(f"  {label:<34} Hit@1={agg['hit@1']:.3f}  Hit@10={agg['hit@10']:.3f}  "
              f"MRR@10={agg['mrr@10']:.3f}  DRM@5={agg['drm@5']:.3f}  ({dt:.1f} ms/q)")

    import pandas as pd
    df = pd.DataFrame(results)
    df.to_csv(out / "metrics.csv", index=False)
    with open(out / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    # per-query file for the best method on MRR
    best = df[df.subset == "all"].sort_values("mrr@10", ascending=False).iloc[0]["method"]
    pq_rows = []
    for i, r in enumerate(per_query[best]):
        pq_rows.append({"query": qs[i].question, "gold_case": qs[i].case_name, "named": bool(named[i]),
                        "rank1": r["top5"][0], "correct@1": r["hit@1"], "correct@5": r["hit@5"],
                        "top5": " || ".join(r["top5"])})
    pd.DataFrame(pq_rows).to_csv(out / "per_query_best_method.csv", index=False)
    # remember the best hybrid setting so `main.py search` uses it automatically
    hyb = [(lbl, c) for lbl, v, c in methods if c.mode == "hybrid"]
    if hyb:
        d_all = df[df.subset == "all"].set_index("method")
        lbl, c = max(hyb, key=lambda x: d_all.loc[x[0], "mrr@10"])
        with open(out / "best_config.json", "w") as f:
            json.dump({"alpha": c.alpha, "fusion": c.fusion, "method": lbl,
                       "mrr@10": float(d_all.loc[lbl, "mrr@10"])}, f, indent=2)
    _plots(df, out)
    _markdown(df, out, best)
    print(f"\n[eval] best method by MRR@10: {best}")
    print(f"[eval] wrote {out/'metrics.csv'}, {out/'results.md'}, per-query file and plots")
    return df


def _markdown(df, out: Path, best: str):
    cols = ["hit@1", "hit@5", "hit@10", "mrr@10", "ndcg@10", "p_hit@1", "drm@5"]
    lines = ["# Retrieval results (IndicLegalQA test split)\n",
             "Judgment-level: Hit@k, MRR@10, nDCG@10 (higher is better). Passage-level: P-Hit@1. "
             "DRM@5 = share of the top-5 passages from a wrong judgment (lower is better).\n"]
    for subset in ("all", "named", "unnamed"):
        d = df[df.subset == subset]
        if d.empty:
            continue
        lines.append(f"\n## Queries: {subset} (n={int(d.n.iloc[0])})\n")
        lines.append("| Method | " + " | ".join(cols) + " |")
        lines.append("|---|" + "---|" * len(cols))
        for _, r in d.iterrows():
            lines.append(f"| {r.method} | " + " | ".join(f"{r[c]:.3f}" for c in cols) + " |")
    lines.append(f"\n**Best overall (MRR@10): {best}**\n")
    (out / "results.md").write_text("\n".join(lines))


def _plots(df, out: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    ink, muted, grid = "#2b2b29", "#6b6a63", "#e4e3dc"
    palette = ["#2a78d6", "#eb6834", "#1baf7a"]   # all / named / unnamed
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": muted, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted, "axes.spines.top": False,
                         "axes.spines.right": False})
    methods = list(dict.fromkeys(df.method))

    # 1) MRR@10 by method and query subset
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(methods) + 1.5))
    h = 0.26
    for j, (subset, col) in enumerate(zip(("all", "named", "unnamed"), palette)):
        d = df[df.subset == subset].set_index("method").reindex(methods)
        y = np.arange(len(methods)) + (j - 1) * h
        ax.barh(y, d["mrr@10"].values, height=h - 0.04, color=col, label=subset)
        for yy, v in zip(y, d["mrr@10"].values):
            if subset == "all" and not np.isnan(v):
                ax.text(v + 0.005, yy, f"{v:.3f}", va="center", fontsize=8, color=ink)
    ax.set_yticks(np.arange(len(methods)), methods)
    ax.invert_yaxis()
    ax.set_xlabel("MRR@10 (judgment level, higher is better)")
    ax.set_xlim(0, 1)
    ax.grid(axis="x", color=grid)
    ax.set_axisbelow(True)
    ax.legend(title="Queries", frameon=False, loc="lower right")
    ax.set_title("Which retriever finds the right judgment?", loc="left", color=ink)
    fig.tight_layout()
    fig.savefig(out / "mrr_by_method.png", dpi=150)
    plt.close(fig)

    # 2) Hit@k + DRM@5 for 'all'
    d = df[df.subset == "all"].set_index("method").reindex(methods)
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.5 * len(methods) + 1.5), sharey=True)
    for ax, col, title, c in ((axes[0], "hit@10", "Hit@10 (higher is better)", palette[0]),
                              (axes[1], "drm@5", "DRM@5 - wrong-judgment passages in top 5 (lower is better)", palette[1])):
        ax.barh(np.arange(len(methods)), d[col].values, color=c, height=0.6)
        for yy, v in enumerate(d[col].values):
            ax.text(v + 0.005, yy, f"{v:.3f}", va="center", fontsize=8, color=ink)
        ax.set_xlim(0, 1)
        ax.set_title(title, loc="left", fontsize=10, color=ink)
        ax.grid(axis="x", color=grid)
        ax.set_axisbelow(True)
    axes[0].set_yticks(np.arange(len(methods)), methods)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(out / "hit10_and_drm.png", dpi=150)
    plt.close(fig)
