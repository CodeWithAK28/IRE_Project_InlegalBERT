"""
InLegalBERT dense retriever (bi-encoder).

InLegalBERT (law-ai/InLegalBERT, Paul et al. 2023) is BERT-base further
pre-trained on ~5.4M Indian legal documents (Supreme Court + High Court
judgments).  It is a masked-language model, so to get one vector per text we
mean-pool the last hidden layer over real tokens and L2-normalise -> cosine
similarity = dot product.

Embeddings of the corpus are cached in `cache/` so they are computed only once.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "law-ai/InLegalBERT"


def pick_device(pref: str = "auto") -> str:
    import torch
    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class InLegalBERTEncoder:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: str = "auto",
                 max_length: int = 256, batch_size: int = 32, pooling: str = "mean"):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.model_name = model_name
        self.device = pick_device(device)
        self.max_length = max_length
        self.batch_size = batch_size
        self.pooling = pooling
        print(f"[dense] loading {model_name} on {self.device} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        if self.device == "cuda":
            self.model.half()

    def _pool(self, out, mask):
        if self.pooling == "cls":
            return out.last_hidden_state[:, 0]
        h = out.last_hidden_state
        m = mask.unsqueeze(-1).to(h.dtype)
        return (h * m).sum(1) / m.sum(1).clamp(min=1e-9)

    def encode(self, texts: list[str], show_progress: bool = False, max_length: int | None = None) -> np.ndarray:
        torch = self.torch
        max_length = max_length or self.max_length
        vecs = []
        rng = range(0, len(texts), self.batch_size)
        if show_progress:
            try:
                from tqdm import tqdm
                rng = tqdm(rng, desc="[dense] encoding", unit="batch")
            except ImportError:
                pass
        with torch.inference_mode():
            for i in rng:
                batch = texts[i:i + self.batch_size]
                enc = self.tokenizer(batch, padding=True, truncation=True,
                                     max_length=max_length, return_tensors="pt").to(self.device)
                out = self.model(**enc)
                v = self._pool(out, enc["attention_mask"]).float()
                v = torch.nn.functional.normalize(v, dim=-1)
                vecs.append(v.cpu().numpy())
        return np.vstack(vecs).astype(np.float32) if vecs else np.zeros((0, self.model.config.hidden_size), np.float32)


class DenseIndex:
    """Exact (brute-force) cosine search. 10k x 768 floats = 30 MB, search < 5 ms; FAISS not needed."""

    def __init__(self, embeddings: np.ndarray):
        self.emb = embeddings

    @classmethod
    def build(cls, encoder: InLegalBERTEncoder, texts: list[str], cache_dir: str | Path, tag: str) -> "DenseIndex":
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        h = hashlib.md5()
        h.update(encoder.model_name.encode())
        h.update(f"{encoder.pooling}|{encoder.max_length}".encode())
        try:   # include model weights' mtime for local fine-tuned folders
            if os.path.isdir(encoder.model_name):
                h.update(str(os.path.getmtime(encoder.model_name)).encode())
        except OSError:
            pass
        for t in texts:
            h.update(t.encode("utf-8", "ignore"))
        path = cache_dir / f"emb_{tag}_{h.hexdigest()[:12]}.npy"
        if path.exists():
            print(f"[dense] loaded cached embeddings {path.name}")
            return cls(np.load(path))
        print(f"[dense] encoding {len(texts)} passages (one-time, cached afterwards) ...")
        emb = encoder.encode(texts, show_progress=True)
        np.save(path, emb)
        return cls(emb)

    def scores(self, qvec: np.ndarray) -> np.ndarray:
        return self.emb @ qvec.reshape(-1)
