"""
Dense (InLegalBERT), sparse (BM25) and HYBRID retrieval + passage->case aggregation.

Hybrid fusion
-------------
1. Take the top-`pool` passages from the dense ranking and the top-`pool` from BM25.
2. On that candidate union, min-max normalise each score to [0, 1].
3. hybrid = alpha * dense_norm + (1 - alpha) * bm25_norm           (fusion="minmax", default)
   or      Reciprocal Rank Fusion  2a/(60+r_dense) + 2(1-a)/(60+r_bm25)   (fusion="rrf")
4. Small legal boosts (only in hybrid):
     + citation boost  if the query cites e.g. sec_302_ipc and the judgment cites it too
     + phrase boost    if a "quoted phrase" of the query appears verbatim in the passage
5. Passage scores -> judgment score with MaxP (best passage), the judgment is the
   "document" we return to the user.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .corpus import Case, Passage
from .sparse import BM25
from .text_utils import ProcessedQuery, process_query, tokenize


@dataclass
class SearchConfig:
    mode: str = "hybrid"          # dense | bm25 | hybrid
    alpha: float = 0.5            # weight of dense in hybrid
    fusion: str = "minmax"        # minmax | rrf
    pool: int = 200               # candidates taken from each retriever before fusion
    citation_boost: float = 0.10
    phrase_boost: float = 0.15
    agg: str = "max"              # max | maxsum  (passage -> judgment aggregation)
    passages_per_case: int = 2    # evidence passages shown per returned judgment


@dataclass
class CaseHit:
    rank: int
    case_id: int
    case_name: str
    date: str
    score: float
    dense: float | None
    bm25: float | None
    tags: list[str]
    fingerprint: str
    evidence: list[dict] = field(default_factory=list)


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.zeros_like(x) if hi <= 0 else np.ones_like(x)
    return (x - lo) / (hi - lo)


class LegalRetriever:
    def __init__(self, passages: list[Passage], cases: list[Case], encoder=None,
                 cache_dir: str = "cache", use_sac: bool = True):
        self.passages = passages
        self.cases = cases
        self.encoder = encoder
        self.use_sac = use_sac
        self.case_of = np.array([p.case_id for p in passages], dtype=np.int64)
        self.n_cases = len(cases)
        texts = [p.sac_text if use_sac else p.text for p in passages]
        self._lower_texts = [t.lower() for t in texts]
        print(f"[bm25] indexing {len(texts)} passages ...")
        self.bm25 = BM25([tokenize(t) for t in texts])
        # judgment-level citation sets (for the citation boost)
        self.case_cits: list[set[str]] = [set() for _ in cases]
        for p in passages:
            self.case_cits[p.case_id].update(p.citations)
            self.case_cits[p.case_id].update(tokenize(p.tags, add_bigrams=False))
        self.dense = None
        if encoder is not None:
            from .dense import DenseIndex
            self.dense = DenseIndex.build(encoder, texts, cache_dir, tag="sac" if use_sac else "plain")

    # ------------------------------------------------------------------ scoring
    def encode_queries(self, pqs: list[ProcessedQuery]) -> np.ndarray | None:
        if self.encoder is None:
            return None
        return self.encoder.encode([q.dense_text for q in pqs], max_length=128)

    def passage_scores(self, pq: ProcessedQuery, qvec: np.ndarray | None, cfg: SearchConfig):
        """Return (final_scores, dense_scores|None, bm25_scores) over all passages."""
        s_bm = self.bm25.scores(pq.tokens)
        s_de = None
        if cfg.mode in ("dense", "hybrid"):
            if self.dense is None or qvec is None:
                raise RuntimeError("Dense mode needs the InLegalBERT encoder (did you pass --no-dense?)")
            s_de = self.dense.scores(qvec)
        if cfg.mode == "bm25":
            return s_bm, None, s_bm
        if cfg.mode == "dense":
            return s_de, s_de, s_bm

        # ---------------- hybrid ----------------
        pool = min(cfg.pool, len(s_bm))
        top_d = np.argpartition(-s_de, pool - 1)[:pool]
        top_b = np.argpartition(-s_bm, pool - 1)[:pool] if s_bm.max() > 0 else np.array([], dtype=np.int64)
        cand = np.union1d(top_d, top_b)
        final = np.full(len(s_bm), -1e9, dtype=np.float32)
        if cfg.fusion == "rrf":
            rd = np.empty(len(s_de)); rd[np.argsort(-s_de)] = np.arange(1, len(s_de) + 1)
            rb = np.empty(len(s_bm)); rb[np.argsort(-s_bm)] = np.arange(1, len(s_bm) + 1)
            fused = 2 * cfg.alpha / (60 + rd[cand]) + 2 * (1 - cfg.alpha) / (60 + rb[cand])
            fused = _minmax(fused)
        else:
            dn = _minmax(s_de[cand])
            bn = _minmax(s_bm[cand]) if s_bm.max() > 0 else np.zeros(len(cand))
            fused = cfg.alpha * dn + (1 - cfg.alpha) * bn
        # legal boosts
        if pq.citations and cfg.citation_boost:
            qc = set(pq.citations)
            ov = np.array([len(qc & self.case_cits[self.case_of[i]]) / len(qc) for i in cand])
            fused = fused + cfg.citation_boost * ov
        if pq.phrases and cfg.phrase_boost:
            hits = np.array([sum(ph in self._lower_texts[i] for ph in pq.phrases) for i in cand])
            fused = fused + cfg.phrase_boost * hits
        final[cand] = fused
        return final, s_de, s_bm

    def aggregate(self, scores: np.ndarray, agg: str = "max") -> np.ndarray:
        """Passage scores -> one score per judgment (MaxP)."""
        best = np.full(self.n_cases, -np.inf, dtype=np.float64)
        np.maximum.at(best, self.case_of, scores)
        if agg == "maxsum":
            # add 10% of the 2nd-best passage of each case (rewards several matching passages)
            masked = scores.astype(np.float64).copy()
            second = np.full(self.n_cases, -np.inf)
            order = np.argsort(-masked)
            seen = np.zeros(self.n_cases, dtype=np.int8)
            for i in order[: min(len(order), 2000)]:
                c = self.case_of[i]
                if seen[c] == 1:
                    second[c] = masked[i]
                seen[c] += 1
            best = best + 0.1 * np.where(np.isfinite(second), second, 0)
        return best

    # ------------------------------------------------------------------ public API
    def rank(self, pq: ProcessedQuery, qvec, cfg: SearchConfig, k: int = 10):
        """Return (ranked case ids [k], ranked passage ids [k*5], final, dense, bm25)."""
        final, s_de, s_bm = self.passage_scores(pq, qvec, cfg)
        case_scores = self.aggregate(final, cfg.agg)
        k = min(k, self.n_cases)
        top_cases = np.argpartition(-case_scores, k - 1)[:k]
        top_cases = top_cases[np.argsort(-case_scores[top_cases])]
        kp = min(len(final), k * 5)
        top_pass = np.argpartition(-final, kp - 1)[:kp]
        top_pass = top_pass[np.argsort(-final[top_pass])]
        return top_cases, top_pass, final, s_de, s_bm, case_scores

    def search(self, query: str, k: int = 5, cfg: SearchConfig | None = None) -> tuple[ProcessedQuery, list[CaseHit]]:
        cfg = cfg or SearchConfig()
        pq = process_query(query)
        qvec = self.encode_queries([pq])[0] if (self.encoder is not None and cfg.mode != "bm25") else None
        top_cases, _, final, s_de, s_bm, case_scores = self.rank(pq, qvec, cfg, k)
        hits = []
        for r, cid in enumerate(top_cases, 1):
            case = self.cases[cid]
            pids = sorted(case.passage_ids, key=lambda i: -final[i])[: cfg.passages_per_case]
            ev = [{"pid": int(i), "question": self.passages[i].question, "text": self.passages[i].text,
                   "score": float(final[i])} for i in pids]
            best = pids[0]
            hits.append(CaseHit(
                rank=r, case_id=int(cid), case_name=case.case_name, date=case.date,
                score=float(case_scores[cid]),
                dense=float(s_de[best]) if s_de is not None else None,
                bm25=float(s_bm[best]) if s_bm is not None else None,
                tags=case.tags, fingerprint=case.fingerprint, evidence=ev))
        return pq, hits
