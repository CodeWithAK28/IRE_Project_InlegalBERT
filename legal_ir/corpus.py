"""
Load preprocessed IndicLegalQA output and turn it into a retrieval corpus.

Unit of retrieval
-----------------
* passage / chunk  = one answer (preprocessed `answer_enriched`) of one judgment
* document         = one Supreme Court judgment (`case_name`)  <- what we finally return

Summary-Augmented Chunking (SAC, from the base paper, Reuter et al. 2025)
-------------------------------------------------------------------------
The paper shows that retrievers often pick passages from the WRONG document
because legal passages look alike (Document-Level Retrieval Mismatch, DRM).
Their fix: prepend a short (~150 char) document-level "fingerprint" to every
chunk before indexing.  We build that fingerprint for each judgment from
preprocessed columns: case name + year + statutes cited anywhere in the case + the
"main issue" answer, cut to ~150 characters.  No LLM call is needed.
"""
from __future__ import annotations

import ast
import json
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from .text_utils import citation_tokens

ISSUE_Q_RE = re.compile(r"\b(main|key|primary|central|legal)\s+(issue|question)|\bissue\b|\bwhat\s+was\s+the\s+case\s+about", re.I)


@dataclass
class Passage:
    pid: int
    case_id: int
    case_name: str
    date: str
    year: int | None
    question: str            # NOT indexed (used only as evaluation query)
    text: str                # answer_enriched  (plain chunk)
    sac_text: str = ""       # fingerprint + text (summary-augmented chunk)
    tags: str = ""
    citations: list[str] = field(default_factory=list)


@dataclass
class Case:
    case_id: int
    case_name: str
    date: str
    year: int | None
    fingerprint: str
    passage_ids: list[int]
    tags: list[str]


def _read_rows(path: str | Path) -> list[dict]:
    path = Path(path)
    if path.suffix.lower() == ".json":
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    if path.suffix.lower() == ".csv":
        import pandas as pd
        df = pd.read_csv(path, keep_default_na=False)
        return df.to_dict("records")
    raise ValueError(f"Unsupported file type: {path}")


def _parse_entities(val) -> dict:
    if isinstance(val, dict):
        return val
    if isinstance(val, str) and val.startswith("{"):
        try:
            return ast.literal_eval(val)
        except Exception:
            return {}
    return {}


def _shorten(text: str, n: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= n:
        return text
    cut = text[:n].rsplit(" ", 1)[0]
    return cut.rstrip(",;:") + "…"


def build_fingerprint(case_name: str, year, tags: list[str], issue: str, max_chars: int = 150) -> str:
    head = f"{case_name} ({year})" if year else case_name
    parts = [head]
    if tags:
        parts.append("Law: " + ", ".join(tags[:4]))
    budget = max_chars - sum(len(p) for p in parts) - 3 * len(parts)
    if issue and budget > 30:
        parts.append(_shorten(issue, budget))
    return " | ".join(parts)


def load_corpus(path: str | Path, fingerprint_chars: int = 150) -> tuple[list[Passage], list[Case]]:
    rows = _read_rows(path)
    case_index: "OrderedDict[str, int]" = OrderedDict()
    passages: list[Passage] = []
    for i, r in enumerate(rows):
        name = str(r.get("case_name", "")).strip()
        if name not in case_index:
            case_index[name] = len(case_index)
        text = str(r.get("answer_enriched") or r.get("answer") or "").strip()
        tags = str(r.get("legal_tags") or "").strip()
        year = r.get("year")
        try:
            year = int(year) if year not in (None, "") else None
        except (TypeError, ValueError):
            year = None
        passages.append(Passage(
            pid=i, case_id=case_index[name], case_name=name,
            date=str(r.get("judgement_date") or r.get("judgement_date_iso") or ""),
            year=year, question=str(r.get("question", "")).strip(), text=text, tags=tags,
            citations=citation_tokens(text),
        ))

    # ---- build one Case per judgment + its SAC fingerprint ----
    by_case: dict[int, list[Passage]] = {}
    for p in passages:
        by_case.setdefault(p.case_id, []).append(p)
    cases: list[Case] = []
    for name, cid in case_index.items():
        ps = by_case[cid]
        tag_list: list[str] = []
        for p in ps:
            for t in [t.strip() for t in p.tags.split("|") if t.strip()]:
                if t not in tag_list:
                    tag_list.append(t)
        issue_p = next((p for p in ps if ISSUE_Q_RE.search(p.question)), None)
        issue = (issue_p or max(ps, key=lambda x: len(x.text))).text
        issue = re.sub(r"^(the\s+)?(main|key|primary|central)?\s*(legal\s+)?(issue|question)\s+(was|is|in this case was)\s+", "", issue, flags=re.I)
        fp = build_fingerprint(name, ps[0].year, tag_list, issue, fingerprint_chars)
        cases.append(Case(cid, name, ps[0].date, ps[0].year, fp, [p.pid for p in ps], tag_list))
        for p in ps:
            p.sac_text = f"{fp}\n{p.text}"
    return passages, cases
