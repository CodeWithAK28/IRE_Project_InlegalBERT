"""
Okapi BM25 over the same preprocessed tokens (unigrams + bigrams + citation tokens).

Salman owns the TF-IDF / BM25 part of the project; this small implementation is
here only so the hybrid retriever is self-contained.  To plug in Salman's
scorer instead, give it the same interface:  `scores(tokens) -> np.ndarray`
(one score per passage, in passage order).
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np


class BM25:
    def __init__(self, tokenized_docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.N = len(tokenized_docs)
        self.doc_len = np.array([len(d) for d in tokenized_docs], dtype=np.float32)
        self.avgdl = float(self.doc_len.mean()) if self.N else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, doc in enumerate(tokenized_docs):
            for term, tf in Counter(doc).items():
                self.postings[term].append((i, tf))
        self.idf = {t: math.log(1 + (self.N - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}
        self._norm = self.k1 * (1 - self.b + self.b * self.doc_len / max(self.avgdl, 1e-9))

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        s = np.zeros(self.N, dtype=np.float32)
        for term, qtf in Counter(query_tokens).items():
            plist = self.postings.get(term)
            if not plist:
                continue
            idx = np.fromiter((d for d, _ in plist), dtype=np.int64, count=len(plist))
            tf = np.fromiter((f for _, f in plist), dtype=np.float32, count=len(plist))
            s[idx] += self.idf[term] * tf * (self.k1 + 1) / (tf + self._norm[idx])
        return s
