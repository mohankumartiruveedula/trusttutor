"""Local models: the embedder and the re-ranker.

Both are loaded once, on first use, onto the GPU when one is available
(TT_DEVICE=auto) or the CPU. The first run downloads them from Hugging Face
(~130 MB for bge-small, ~1.1 GB for bge-reranker-base); later runs use the
local cache.

Tests replace them with tiny fakes through `set_embedder` / `set_reranker`.
"""
from __future__ import annotations

import threading
from typing import Protocol

import numpy as np

from trusttutor.config import settings

_lock = threading.Lock()


def pick_device() -> str:
    if settings.device != "auto":
        return settings.device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:  # pragma: no cover
        return "cpu"


class Embedder(Protocol):
    name: str

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: list[str]) -> list[float]: ...


class STEmbedder:
    """sentence-transformers embedder; vectors are L2-normalised (cosine = dot)."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.device = pick_device()
        self.model = SentenceTransformer(model_name, device=self.device)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype="float32")

    def embed_query(self, text: str) -> np.ndarray:
        vec = self.model.encode([settings.embed_query_prefix + text], normalize_embeddings=True)
        return np.asarray(vec, dtype="float32")[0]


class CrossEncoderReranker:
    """Cross-encoder re-ranker. Returns a 0..1 relevance score per passage
    (sigmoid of the model's logit), which the refusal gate compares to
    REFUSE_THRESHOLD."""

    def __init__(self, model_name: str):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.name = model_name
        self.device = pick_device()
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        if self.device == "cuda":
            self.model = self.model.half()

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        out: list[float] = []
        with self.torch.no_grad():
            for i in range(0, len(passages), 16):
                batch = passages[i:i + 16]
                enc = self.tokenizer([query] * len(batch), batch, padding=True, truncation=True,
                                     max_length=512, return_tensors="pt").to(self.device)
                logits = self.model(**enc).logits.view(-1).float()
                out.extend(self.torch.sigmoid(logits).cpu().tolist())
        return out


class Verifier(Protocol):
    name: str

    def entailment(self, pairs: list[tuple[str, str]]) -> list[float]: ...


class NLIVerifier:
    """Natural-language-inference cross-encoder. For each (premise, hypothesis)
    pair it returns P(entailment): how strongly the source text implies the claim."""

    def __init__(self, model_name: str):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.name = model_name
        self.device = pick_device()
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.entail_idx = next((i for name, i in labels.items() if name.startswith("entail")), 1)

    def entailment(self, pairs: list[tuple[str, str]]) -> list[float]:
        out: list[float] = []
        with self.torch.no_grad():
            for i in range(0, len(pairs), 16):
                batch = pairs[i:i + 16]
                enc = self.tokenizer([p for p, _ in batch], [h for _, h in batch], padding=True,
                                     truncation="only_first", max_length=512, return_tensors="pt").to(self.device)
                probs = self.torch.softmax(self.model(**enc).logits.float(), dim=-1)
                out.extend(probs[:, self.entail_idx].cpu().tolist())
        return out


_embedder: Embedder | None = None
_reranker: Reranker | None = None
_verifier: Verifier | None = None


def get_embedder() -> Embedder:
    global _embedder
    with _lock:
        if _embedder is None:
            _embedder = STEmbedder(settings.embed_model)
        return _embedder


def get_reranker() -> Reranker:
    global _reranker
    with _lock:
        if _reranker is None:
            _reranker = CrossEncoderReranker(settings.rerank_model)
        return _reranker


def set_embedder(e: Embedder | None) -> None:
    global _embedder
    _embedder = e


def set_reranker(r: Reranker | None) -> None:
    global _reranker
    _reranker = r


def get_verifier() -> Verifier:
    global _verifier
    with _lock:
        if _verifier is None:
            _verifier = NLIVerifier(settings.verify_model)
        return _verifier


def set_verifier(v: Verifier | None) -> None:
    global _verifier
    _verifier = v
