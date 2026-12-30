"""Embedding interface and SentenceTransformer implementation.

The model is loaded and warmed up once at construction time, wrapped in a lock
for thread safety, and always returns L2-normalised float32 matrices so cosine
similarity equals inner product.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Configuration for a sentence-embedding model and its asymmetric prefixes."""

    model_name: str
    query_prefix: str = ""
    passage_prefix: str = ""


MODEL_SPECS: dict[str, ModelSpec] = {
    "minilm": ModelSpec(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ),
    "e5-small": ModelSpec(
        model_name="intfloat/multilingual-e5-small",
        query_prefix="query: ",
        passage_prefix="passage: ",
    ),
}


class Embedder(Protocol):
    """Protocol for text embedders returning L2-normalised float32 vectors."""

    @property
    def dim(self) -> int: ...

    def encode(self, texts: list[str], *, is_query: bool = True) -> np.ndarray: ...


def l2_normalise(vectors: np.ndarray) -> np.ndarray:
    """Normalise each row to unit L2 norm in float32, keeping zero rows at zero."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    out = np.zeros_like(arr, dtype=np.float32)
    # Divide only non-zero rows so zero vectors stay zero instead of producing NaNs.
    np.divide(arr, norms, out=out, where=norms > 0)
    return out


class SentenceTransformerEmbedder:
    """Thread-safe SentenceTransformer wrapper with startup warm-up and L2 normalisation."""

    def __init__(self, spec: ModelSpec, *, model: Any | None = None) -> None:
        self.spec = spec
        self._lock = threading.Lock()
        if model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(spec.model_name)
        self._model = model
        # Warm up once at startup so the first real request pays no lazy init cost
        # and we know the output dimension immediately for empty-batch shapes.
        warmup = self._model.encode(
            ["warm-up"],
            normalize_embeddings=False,
            convert_to_numpy=True,
        )
        self._dim = int(np.asarray(warmup).shape[1])

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, texts: list[str], *, is_query: bool = True) -> np.ndarray:
        """Encode texts into an L2-normalised float32 array of shape [n, dim]."""
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)

        prefix = self.spec.query_prefix if is_query else self.spec.passage_prefix
        inputs = [f"{prefix}{text}" for text in texts] if prefix else list(texts)

        # SentenceTransformer / PyTorch tokenizers are not guaranteed thread-safe under
        # concurrent requests; serialise encode calls through one instance lock.
        with self._lock:
            raw = self._model.encode(
                inputs,
                normalize_embeddings=False,
                convert_to_numpy=True,
            )
        return l2_normalise(np.asarray(raw))


def create_embedder(key: str = "minilm") -> SentenceTransformerEmbedder:
    """Instantiate a configured embedder from MODEL_SPECS."""
    if key not in MODEL_SPECS:
        available = ", ".join(sorted(MODEL_SPECS))
        raise ValueError(f"unknown embedder {key!r}; expected one of: {available}")
    return SentenceTransformerEmbedder(MODEL_SPECS[key])
