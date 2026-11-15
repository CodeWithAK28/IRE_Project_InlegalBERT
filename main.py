#!/usr/bin/env python3
"""
Legal IR project - InLegalBERT dense + hybrid (dense + BM25) retrieval
=====================================================================

    python main.py                                  # interactive search (default: hybrid)
    python main.py search "dowry death u/s 304B IPC" --k 5
    python main.py search "cheque bounce Section 138 NI Act" --mode dense
    python main.py evaluate                         # BM25 vs dense vs hybrid, writes results/
    python main.py finetune --epochs 1              # optional: adapt InLegalBERT to legal QA
    python main.py evaluate --model models/inlegalbert-legalqa
    python main.py serve                            # web demo: search + rate the ranking (0..1)
    python main.py feedback                         # summary of the collected ratings

Data: put preprocessing files at data/IndicLegalQA_preprocessed.json (or pass --data path; .json or .csv).
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from legal_ir.corpus import load_corpus                      # noqa: E402
from legal_ir.feedback import RATING_LABELS, FeedbackStore, format_summary, parse_rating  # noqa: E402
from legal_ir.retriever import LegalRetriever, SearchConfig  # noqa: E402

DEFAULT_DATA = ROOT / "data" / "IndicLegalQA_preprocessed.json"
DEFAULT_FEEDBACK = ROOT / "feedback" / "feedback.jsonl"
W = 100


def _find_data(path: str | None) -> Path:
    if path:
        return Path(path)
    if DEFAULT_DATA.exists():
        return DEFAULT_DATA
    cands = sorted((ROOT / "data").glob("*IndicLegalQA*.json")) + sorted((ROOT / "data").glob("*legal_entities_lookup*.csv"))
    if cands:
        return cands[0]
    sys.exit(f"Data file not found. Put IndicLegalQA_preprocessed.json in {ROOT/'data'} or pass --data PATH")


def _encoder(args):
    if args.no_dense:
        return None
    from legal_ir.dense import InLegalBERTEncoder
    return InLegalBERTEncoder(args.model, device=args.device, batch_size=args.batch_size, pooling=args.pooling)


def build_retriever(args) -> LegalRetriever:
    t0 = time.time()
    passages, cases = load_corpus(_find_data(args.data))
    print(f"[data] {len(passages)} passages from {len(cases)} Supreme Court judgments")
    retr = LegalRetriever(passages, cases, encoder=_encoder(args), cache_dir=args.cache, use_sac=not args.no_sac)
    print(f"[ready] index built in {time.time()-t0:.1f}s\n")
    return retr


def print_hits(pq, hits, cfg: SearchConfig):
    print("=" * W)
    print(f"QUERY : {pq.raw}")
    print(f"type  : {pq.query_type}   mode: {cfg.mode}" + (f" (alpha={cfg.alpha}, {cfg.fusion})" if cfg.mode == "hybrid" else ""))
    if pq.citations:
        print(f"citations recognised : {', '.join(pq.citations)}")
    if pq.phrases:
        print(f"exact phrases        : {', '.join(pq.phrases)}")
    print("=" * W)
    for h in hits:
        comp = []
        if h.dense is not None:
            comp.append(f"dense cos={h.dense:.3f}")
        if h.bm25 is not None:
            comp.append(f"bm25={h.bm25:.2f}")
        print(f"\n#{h.rank}  {h.case_name}")
        print(f"     Date: {h.date}   score={h.score:.4f}   ({', '.join(comp)})")
        tags = [t for t in h.tags if len(t) <= 40]
        if tags:
            print(f"     Law cited: {', '.join(tags[:6])}")
        for ev in h.evidence:
            print(textwrap.fill(f"Q: {ev['question']}", W, initial_indent="     > ", subsequent_indent="       "))
            print(textwrap.fill(f"A: {ev['text']}", W, initial_indent="       ", subsequent_indent="       "))
    print()


def cfg_from_args(args) -> SearchConfig:
    mode = "bm25" if args.no_dense else args.mode
    alpha, fusion = 0.5, "minmax"
    best = ROOT / "results" / "best_config.json"
    if best.exists():
        try:
            b = json.loads(best.read_text())
            alpha, fusion = b["alpha"], b["fusion"]
            print(f"[config] using tuned hybrid setting from results/best_config.json: alpha={alpha}, fusion={fusion}")
        except Exception:
            pass
    if args.alpha is not None:
        alpha = args.alpha
    if args.fusion is not None:
        fusion = args.fusion
    return SearchConfig(mode=mode, alpha=alpha, fusion=fusion, agg=args.agg)


def ask_rating(store: FeedbackStore, pq, cfg: SearchConfig, hits) -> None:
    """Ask the user to rate the ranking just shown; Enter skips."""
    scale = "  ".join(f"{v:g}={l}" for v, l in RATING_LABELS.items())
    while True:
        try:
            ans = input(f"Rate this ranking [{scale}] (Enter = skip): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not ans:
            return
        try:
            rec = store.add(pq, cfg, hits, parse_rating(ans), source="cli")
        except ValueError as e:
            print(f"  {e}")
            continue
        print(f"  saved rating {rec['rating']:g} ({RATING_LABELS[rec['rating']]}) -> {store.path}\n")
        return


def cmd_search(args):
    retr = build_retriever(args)
    cfg = cfg_from_args(args)
    pq, hits = retr.search(args.query, k=args.k, cfg=cfg)
    if args.json:
        print(json.dumps([h.__dict__ for h in hits], indent=2, default=str))
    else:
        print_hits(pq, hits, cfg)


def cmd_interactive(args):
    retr = build_retriever(args)
    cfg = cfg_from_args(args)
    k = args.k
    print("Type a legal query and press Enter.  Tips: put exact phrases in \"quotes\", cite sections like 'u/s 302 IPC'.")
    print("Commands:  :mode dense|bm25|hybrid   :alpha 0.6   :fusion minmax|rrf   :k 10   :compare <query>   :feedback   :quit\n")
    store = None if args.no_feedback else FeedbackStore(args.feedback_file)
    while True:
        try:
            q = input("legal-search> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q in (":q", ":quit", ":exit", "exit", "quit"):
            break
        if q.startswith(":mode"):
            m = q.split()[-1]
            if m in ("dense", "hybrid") and retr.encoder is None:
                print("dense model not loaded (started with --no-dense)")
            elif m in ("dense", "bm25", "hybrid"):
                cfg.mode = m
            print(f"mode = {cfg.mode}")
            continue
        if q.startswith(":alpha"):
            cfg.alpha = float(q.split()[-1]); print(f"alpha = {cfg.alpha}"); continue
        if q.startswith(":fusion"):
            cfg.fusion = q.split()[-1]; print(f"fusion = {cfg.fusion}"); continue
        if q.startswith(":k"):
            k = int(q.split()[-1]); print(f"k = {k}"); continue
        if q.startswith(":feedback"):
            print(format_summary(FeedbackStore(args.feedback_file).summary()) + "\n")
            continue
        if q.startswith(":compare"):
            query = q[len(":compare"):].strip()
            modes = ["bm25"] if retr.encoder is None else ["bm25", "dense", "hybrid"]
            print(f"\nTop-{k} judgments for: {query}")
            for m in modes:
                c = SearchConfig(**{**cfg.__dict__, "mode": m})
                _, hits = retr.search(query, k=k, cfg=c)
                print(f"  {m.upper():7}: " + " | ".join(f"{h.rank}. {h.case_name[:45]}" for h in hits))
            print()
            continue
        t0 = time.time()
        pq, hits = retr.search(q, k=k, cfg=cfg)
        print_hits(pq, hits, cfg)
        print(f"({(time.time()-t0)*1000:.0f} ms)\n")
        if store is not None and hits:
            ask_rating(store, pq, cfg, hits)


def cmd_evaluate(args):
    from legal_ir.evaluate import evaluate
    passages, cases = load_corpus(_find_data(args.data))
    enc = _encoder(args)
    label = "InLegalBERT" if args.model == "law-ai/InLegalBERT" else f"Dense({Path(args.model).name})"
    evaluate(passages, cases, enc, out_dir=args.out, cache_dir=args.cache, max_queries=args.max_queries,
             quick=args.quick, model_label=label)


def cmd_finetune(args):
    from legal_ir.finetune import finetune
    passages, _ = load_corpus(_find_data(args.data))
    finetune(passages, model_name=args.model, out_dir=args.out_model, epochs=args.epochs,
             batch_size=args.batch_size, device=args.device, max_steps=args.max_steps)


def cmd_serve(args):
    from legal_ir.webapp import serve
    retr = build_retriever(args)
    serve(retr, cfg_from_args(args), FeedbackStore(args.feedback_file), host=args.host, port=args.port)


def cmd_feedback(args):
    s = FeedbackStore(args.feedback_file).summary()
    print(json.dumps(s, indent=2) if args.json else format_summary(s))


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", help="Preprocessed file (.json or .csv)")
    common.add_argument("--model", default="law-ai/InLegalBERT", help="HF model id or local folder (fine-tuned model)")
    common.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    common.add_argument("--batch-size", type=int, default=32)
    common.add_argument("--pooling", default="mean", choices=["mean", "cls"])
    common.add_argument("--cache", default=str(ROOT / "cache"))
    common.add_argument("--no-dense", action="store_true", help="BM25 only (no model download)")
    common.add_argument("--no-sac", action="store_true", help="index plain passages (no summary-augmented chunks)")
    common.add_argument("--mode", default="hybrid", choices=["hybrid", "dense", "bm25"])
    common.add_argument("--alpha", type=float, default=None,
                        help="dense weight in hybrid (0..1). Default: best value found by `evaluate`, else 0.5")
    common.add_argument("--fusion", default=None, choices=["minmax", "rrf"])
    common.add_argument("--agg", default="max", choices=["max", "maxsum"])
    common.add_argument("--k", type=int, default=5)
    common.add_argument("--feedback-file", default=str(DEFAULT_FEEDBACK), help="where ranking ratings are stored (JSONL)")
    common.add_argument("--no-feedback", action="store_true", help="interactive mode: do not ask for a rating")

    p = argparse.ArgumentParser(description="InLegalBERT dense + hybrid legal retrieval", parents=[common])
    sub = p.add_subparsers(dest="cmd")
    s = sub.add_parser("search", parents=[common], help="run one query")
    s.add_argument("query")
    s.add_argument("--json", action="store_true")
    sub.add_parser("interactive", parents=[common], help="interactive search loop (default)")
    e = sub.add_parser("evaluate", parents=[common], help="evaluate BM25 / dense / hybrid")
    e.add_argument("--out", default=str(ROOT / "results"))
    e.add_argument("--max-queries", type=int, default=None)
    e.add_argument("--quick", action="store_true", help="skip the plain (non-SAC) ablation")
    f = sub.add_parser("finetune", parents=[common], help="fine-tune InLegalBERT on train questions")
    f.add_argument("--epochs", type=int, default=1)
    f.add_argument("--max-steps", type=int, default=None)
    f.add_argument("--out-model", default=str(ROOT / "models" / "inlegalbert-legalqa"))
    w = sub.add_parser("serve", parents=[common], help="web demo: search and rate the ranking")
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int, default=8000)
    fb = sub.add_parser("feedback", parents=[common], help="summary of the collected ranking ratings")
    fb.add_argument("--json", action="store_true")
    args = p.parse_args()

    if args.cmd == "finetune" and args.batch_size == 32:
        args.batch_size = 16
    {"search": cmd_search, "evaluate": cmd_evaluate, "finetune": cmd_finetune, "serve": cmd_serve,
     "feedback": cmd_feedback}.get(args.cmd, cmd_interactive)(args)


if __name__ == "__main__":
    main()
