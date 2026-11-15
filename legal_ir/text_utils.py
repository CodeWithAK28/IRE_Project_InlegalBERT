"""
Query / document text processing for legal IR.

Follows the team's preprocessing plan (Krish's notes):
  * unigrams for short typed words
  * phrase tokens  -> text inside "double quotes" is kept as an exact phrase
  * citation normalisation -> "u/s 304B & 498A of the IPC" -> sec_304b_ipc sec_498a_ipc
  * legal stop-word removal
  * bigrams on top of unigrams (for BM25)

The SAME functions are applied to the corpus and to the user query, so a
citation typed in any style ("S. 302 IPC", "Section 302 of the Indian Penal
Code", "u/s 302 IPC") turns into the same token on both sides.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# --------------------------------------------------------------------------
# Act names / abbreviations -> short canonical code
# (order matters: longer / more specific patterns first)
# --------------------------------------------------------------------------
ACT_ALIASES: list[tuple[str, str]] = [
    (r"indian\s+penal\s+code|i\.?\s?p\.?\s?c\.?", "ipc"),
    (r"code\s+of\s+criminal\s+procedure|cr\.?\s?p\.?\s?c\.?", "crpc"),
    (r"code\s+of\s+civil\s+procedure|c\.?\s?p\.?\s?c\.?", "cpc"),
    (r"constitution(?:\s+of\s+india)?", "constitution"),
    (r"negotiable\s+instruments?\s+act|n\.?\s?i\.?\s+act", "ni_act"),
    (r"(?:indian\s+)?evidence\s+act", "evidence_act"),
    (r"narcotic\s+drugs\s+and\s+psychotropic\s+substances\s+act|ndps\s+act", "ndps_act"),
    (r"arbitration\s+and\s+conciliation\s+act|arbitration\s+act", "arbitration_act"),
    (r"insolvency\s+and\s+bankruptcy\s+code|ibc", "ibc"),
    (r"prevention\s+of\s+corruption\s+act|p\.?\s?c\.?\s+act", "pc_act"),
    (r"income[\s-]+tax\s+act", "it_act"),
    (r"motor\s+vehicles?\s+act|m\.?\s?v\.?\s+act", "mv_act"),
    (r"specific\s+relief\s+act", "sr_act"),
    (r"limitation\s+act", "limitation_act"),
    (r"dowry\s+prohibition\s+act", "dowry_act"),
    (r"protection\s+of\s+children\s+from\s+sexual\s+offences\s+act|pocso(?:\s+act)?", "pocso"),
    (r"sc\s*/\s*st\s+act|scheduled\s+castes\s+and\s+(?:the\s+)?scheduled\s+tribes[^,.;]{0,40}act", "scst_act"),
    (r"companies\s+act", "companies_act"),
    (r"transfer\s+of\s+property\s+act|t\.?\s?p\.?\s+act", "tp_act"),
    (r"hindu\s+marriage\s+act", "hm_act"),
    (r"hindu\s+succession\s+act", "hs_act"),
    (r"land\s+acquisition\s+act", "la_act"),
    (r"industrial\s+disputes\s+act", "id_act"),
    (r"central\s+goods\s+and\s+services\s+tax\s+act|cgst\s+act", "cgst_act"),
    (r"customs\s+act", "customs_act"),
    (r"central\s+excise\s+act", "excise_act"),
    (r"electricity\s+act", "electricity_act"),
    (r"arms\s+act", "arms_act"),
    (r"juvenile\s+justice[^,.;]{0,40}act", "jj_act"),
    (r"bharatiya\s+nyaya\s+sanhita|bns", "bns"),
    (r"bharatiya\s+nagarik\s+suraksha\s+sanhita|bnss", "bnss"),
]
_ACT_REGEX = "|".join(f"(?:{p})" for p, _ in ACT_ALIASES)
_ACT_COMPILED = [(re.compile(rf"^(?:{p})$"), code) for p, code in ACT_ALIASES]

# one section number: 302, 304B, 498-A, 12(2), 7(1)(a)
_NUM = r"\d+(?:-?[a-z]{1,2}\b)?(?:\s?\(\s?\w{1,4}\s?\))*"
_JOIN = r"(?:\s*(?:,|/|&|\band\b|\bor\b|\br/w\b|\bread\s+with\b|\bwith\b)\s*(?:sections?\s*|secs?\.?\s*|s\.\s*)?)"

SECTION_RE = re.compile(
    rf"\b(?:u/s\.?|u/ss\.?|under\s+sections?|sections?|secs?\.?|ss?\.)\s*"
    rf"(?P<nums>{_NUM}(?:{_JOIN}{_NUM})*)"
    rf"(?:\s*(?:of\s+)?(?:the\s+)?(?P<act>{_ACT_REGEX})\b)?",
    re.IGNORECASE,
)
ARTICLE_RE = re.compile(
    rf"\b(?:arts?\.|articles?)\s*(?P<nums>{_NUM}(?:{_JOIN}{_NUM})*)"
    rf"(?:\s*(?:of\s+)?(?:the\s+)?(?P<act>constitution(?:\s+of\s+india)?))?",
    re.IGNORECASE,
)
ORDER_RULE_RE = re.compile(
    r"\border\s+(?P<order>[ivxlc]+|\d+)\s*,?\s*rules?\s+(?P<rule>\d+[a-z]?)", re.IGNORECASE
)
QUOTED_RE = re.compile(r"[\"“”]([^\"“”]{2,200})[\"“”]")

# --------------------------------------------------------------------------
# Stop words: generic English + legal boiler-plate words
# --------------------------------------------------------------------------
ENGLISH_STOPWORDS = set("""
a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have
having he her here hers herself him himself his how i if in into is it its itself just me more most
my myself no nor not now of off on once only or other our ours ourselves out over own same she should
so some such than that the their theirs them themselves then there these they this those through to
too under until up very was we were what when where which while who whom why will with would you your
yours yourself yourselves also upon whether shall may might must
""".split())

LEGAL_STOPWORDS = set("""
hon ble honble learned counsel appellant appellants respondent respondents petitioner petitioners
judgment judgement judgments judgements impugned thereof therein herein hereby whereas aforesaid
said vs versus mr mrs ms smt shri sri dr m/s ors anr others another case cases matter matters
court courts
""".split())

STOPWORDS = ENGLISH_STOPWORDS | LEGAL_STOPWORDS

# Abbreviation expansion used for the DENSE query (same idea as Krish's
# `answer_enriched` column: "IPC" -> "IPC (Indian Penal Code)").
ABBREVIATIONS = {
    "IPC": "Indian Penal Code", "CrPC": "Code of Criminal Procedure",
    "CPC": "Code of Civil Procedure", "NDPS": "Narcotic Drugs and Psychotropic Substances",
    "NI Act": "Negotiable Instruments Act", "IBC": "Insolvency and Bankruptcy Code",
    "NCLT": "National Company Law Tribunal", "NCLAT": "National Company Law Appellate Tribunal",
    "NGT": "National Green Tribunal", "GST": "Goods and Services Tax", "FIR": "First Information Report",
    "POCSO": "Protection of Children from Sexual Offences", "PIL": "Public Interest Litigation",
    "SLP": "Special Leave Petition", "AFT": "Armed Forces Tribunal", "CAT": "Central Administrative Tribunal",
    "CBI": "Central Bureau of Investigation", "ED": "Enforcement Directorate", "UAPA":
    "Unlawful Activities (Prevention) Act", "PMLA": "Prevention of Money Laundering Act",
    "RERA": "Real Estate Regulatory Authority", "SEBI": "Securities and Exchange Board of India",
    "RBI": "Reserve Bank of India", "MACT": "Motor Accident Claims Tribunal",
}
_ABBR_RE = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(ABBREVIATIONS, key=len, reverse=True)) + r")\b(?!\s*\()")

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _act_code(act_text: str | None) -> str | None:
    if not act_text:
        return None
    t = re.sub(r"\s+", " ", act_text.lower().strip())
    for rx, code in _ACT_COMPILED:
        if rx.match(t):
            return code
    return None


def _split_nums(nums: str) -> list[str]:
    parts = re.split(_JOIN, nums, flags=re.IGNORECASE)
    out = []
    for p in parts:
        p = p.strip().lower()
        m = re.match(r"(\d+)(?:-?([a-z]{1,2})\b)?", p)
        if m:
            out.append(m.group(1) + (m.group(2) or ""))      # 498-A -> 498a ; 12(2) -> 12
    return out


def citation_tokens(text: str) -> list[str]:
    """Return canonical citation tokens found in `text` (sec_302_ipc, art_226, order_7_rule_11 ...)."""
    toks: list[str] = []
    for m in SECTION_RE.finditer(text):
        act = _act_code(m.group("act"))
        for n in _split_nums(m.group("nums")):
            toks.append(f"sec_{n}")
            if act:
                toks.append(f"sec_{n}_{act}")
    for m in ARTICLE_RE.finditer(text):
        for n in _split_nums(m.group("nums")):
            toks.append(f"art_{n}")
    for m in ORDER_RULE_RE.finditer(text):
        toks.append(f"order_{_roman_to_int(m.group('order'))}_rule_{m.group('rule').lower()}")
    # dedupe, keep order
    seen, out = set(), []
    for t in toks:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _roman_to_int(s: str) -> str:
    if s.isdigit():
        return s
    vals = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}
    s = s.lower()
    total = 0
    for i, ch in enumerate(s):
        v = vals.get(ch, 0)
        total += -v if i + 1 < len(s) and vals.get(s[i + 1], 0) > v else v
    return str(total)


def normalize_citations(text: str) -> str:
    """Replace every citation span with its canonical tokens (keeps the rest of the text)."""
    def _sec(m):
        act = _act_code(m.group("act"))
        toks = []
        for n in _split_nums(m.group("nums")):
            toks.append(f"sec_{n}")
            if act:
                toks.append(f"sec_{n}_{act}")
        return " " + " ".join(toks) + (f" {act} " if act else " ")

    def _art(m):
        return " " + " ".join(f"art_{n}" for n in _split_nums(m.group("nums"))) + " constitution "

    def _ord(m):
        return f" order_{_roman_to_int(m.group('order'))}_rule_{m.group('rule').lower()} "

    text = ORDER_RULE_RE.sub(_ord, text)
    text = SECTION_RE.sub(_sec, text)
    text = ARTICLE_RE.sub(_art, text)
    return text


def _light_stem(tok: str) -> str:
    """Very small suffix stripper (no NLTK dependency). Citation tokens are left untouched."""
    if "_" in tok or any(c.isdigit() for c in tok) or len(tok) <= 4:
        return tok
    for suf, rep in (("ies", "y"), ("sses", "ss"), ("ings", ""), ("ing", ""), ("edly", ""), ("ed", ""), ("ly", "")):
        if tok.endswith(suf) and len(tok) - len(suf) >= 4:
            return tok[: -len(suf)] + rep
    if tok.endswith("s") and not tok.endswith("ss") and len(tok) > 4:
        return tok[:-1]
    return tok


def tokenize(text: str, add_bigrams: bool = True) -> list[str]:
    """Full sparse-side pipeline: citation normalisation -> lowercase -> stopwords -> stem -> (+bigrams)."""
    text = normalize_citations(text)
    text = text.lower().replace("’", "'")
    raw = _TOKEN_RE.findall(text)
    uni = [_light_stem(t) for t in raw if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]
    if not add_bigrams:
        return uni
    bi = [f"{a}__{b}" for a, b in zip(uni, uni[1:]) if "_" not in a and "_" not in b]
    return uni + bi


def expand_abbreviations(text: str) -> str:
    """'IPC' -> 'IPC (Indian Penal Code)' - mirrors Krish's answer_enriched column."""
    return _ABBR_RE.sub(lambda m: f"{m.group(1)} ({ABBREVIATIONS[m.group(1)]})", text)


@dataclass
class ProcessedQuery:
    raw: str
    dense_text: str                 # what InLegalBERT encodes
    tokens: list[str]               # what BM25 scores
    phrases: list[str] = field(default_factory=list)      # exact "quoted" phrases
    citations: list[str] = field(default_factory=list)    # sec_302_ipc ...
    query_type: str = "keyword"     # keyword | phrase | citation | natural_language


def process_query(query: str) -> ProcessedQuery:
    q = query.strip()
    phrases = [p.strip().lower() for p in QUOTED_RE.findall(q)]
    cits = citation_tokens(q)
    toks = tokenize(q)
    n_words = len(q.split())
    if phrases:
        qtype = "phrase"
    elif cits and n_words <= 8:
        qtype = "citation"
    elif n_words <= 4:
        qtype = "keyword"
    else:
        qtype = "natural_language"
    dense = expand_abbreviations(QUOTED_RE.sub(lambda m: m.group(1), q))
    return ProcessedQuery(raw=q, dense_text=dense, tokens=toks, phrases=phrases, citations=cits, query_type=qtype)
