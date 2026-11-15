"""
User feedback on rankings (explicit relevance feedback).

After a search the user rates the WHOLE ranking they were shown on a graded scale:

    0    = bad      (nothing useful in the list)
    0.25 = poor
    0.5  = fair     (right judgment is there but too low / mixed)
    0.75 = good
    1    = best     (the judgment they wanted is at the top)

Every rating is appended as one JSON line to `feedback/feedback.jsonl` together with the
query, how it was processed, the retriever setting (mode / alpha / fusion) and the ranked
judgments, so ratings can later be compared per retriever and per query type.

Summary statistics
    MFS (Mean Feedback Score) = (1/N) * sum(r_i)                     overall, per mode, per query type
    Satisfaction rate         = share of rankings rated >= 0.75
"""
from __future__ import annotations

import json
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path

RATINGS = (0.0, 0.25, 0.5, 0.75, 1.0)
RATING_LABELS = {0.0: "bad", 0.25: "poor", 0.5: "fair", 0.75: "good", 1.0: "best"}
SATISFIED = 0.75


def parse_rating(value) -> float:
    """'0.75', '.75', 0.75 -> 0.75.  Anything not on the 5-point scale raises ValueError."""
    r = float(str(value).strip())
    for ok in RATINGS:
        if abs(r - ok) < 1e-9:
            return ok
    raise ValueError(f"rating must be one of {', '.join(f'{x:g}' for x in RATINGS)}")


class FeedbackStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def add(self, pq, cfg, hits, rating, source: str = "cli", comment: str = "") -> dict:
        rec = {
            "id": uuid.uuid4().hex[:12],
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "source": source,
            "query": pq.raw,
            "query_type": pq.query_type,
            "citations": pq.citations,
            "phrases": pq.phrases,
            "mode": cfg.mode,
            "alpha": cfg.alpha if cfg.mode == "hybrid" else None,
            "fusion": cfg.fusion if cfg.mode == "hybrid" else None,
            "k": len(hits),
            "results": [{"rank": h.rank, "case_id": h.case_id, "case_name": h.case_name,
                         "score": round(h.score, 4)} for h in hits],
            "rating": parse_rating(rating),
            "comment": comment.strip(),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def load(self) -> list[dict]:
        if not self.path.exists():
            return []
        rows = []
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return rows

    def summary(self) -> dict:
        rows = self.load()

        def stats(rs: list[float]) -> dict:
            return {"n": len(rs), "mfs": round(sum(rs) / len(rs), 3) if rs else None,
                    "satisfied": round(sum(r >= SATISFIED for r in rs) / len(rs), 3) if rs else None}

        by_mode, by_type = defaultdict(list), defaultdict(list)
        for r in rows:
            mode = r["mode"] + (f" a={r['alpha']:g} {r['fusion']}" if r.get("alpha") is not None else "")
            by_mode[mode].append(r["rating"])
            by_type[r["query_type"]].append(r["rating"])
        dist = Counter(r["rating"] for r in rows)
        return {
            "overall": stats([r["rating"] for r in rows]),
            "by_mode": {m: stats(v) for m, v in sorted(by_mode.items())},
            "by_query_type": {t: stats(v) for t, v in sorted(by_type.items())},
            "distribution": {f"{x:g}": dist.get(x, 0) for x in RATINGS},
        }


def format_summary(s: dict) -> str:
    o = s["overall"]
    if not o["n"]:
        return "No feedback recorded yet."
    lines = [f"Feedback: {o['n']} rated rankings | Mean Feedback Score (MFS) = {o['mfs']:.3f} | "
             f"satisfied (>= {SATISFIED:g}) = {o['satisfied']:.0%}",
             "  distribution: " + "  ".join(f"{k} ({RATING_LABELS[float(k)]}): {v}" for k, v in s["distribution"].items())]
    for title, key in (("by retriever", "by_mode"), ("by query type", "by_query_type")):
        lines.append(f"  {title}:")
        for name, st in s[key].items():
            lines.append(f"    {name:<26} n={st['n']:<4} MFS={st['mfs']:.3f}  satisfied={st['satisfied']:.0%}")
    return "\n".join(lines)
