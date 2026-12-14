"""Turning text into vectors: lists of numbers where similar meanings are close together.

The model is `intfloat/multilingual-e5-small`: it reads at most 512 tokens and gives 384 numbers.
It was trained with two prefixes, "query: " on a question and "passage: " on the text that may
answer it, so every text gets the right one here. The vectors are normalised to length 1, which
makes the dot product of two of them their cosine similarity.
"""

import os
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

MODEL_NAME = "intfloat/multilingual-e5-small"
DIMENSIONS = 384  # the size of a vector of that model; the database column must match it
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "

Vector = list[float]


class EmbeddingError(Exception):
    """The model could not be loaded. The message says what to do."""


class Embedder(Protocol):
    """Anything that can turn text into vectors: the real model, or a fake in the tests."""

    def embed_passages(self, texts: Sequence[str]) -> list[Vector]:
        """One vector per text, in the same order. No texts give []."""
        ...

    def embed_query(self, text: str) -> Vector:
        """The vector of a question."""
        ...


class SentenceTransformerEmbedder:
    """The real model, run on this computer. It is loaded on first use (about 20 seconds)."""

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        self.model_name = model_name
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            try:
                # Imported here so that the rest of the program, and CI, work without PyTorch.
                from sentence_transformers import SentenceTransformer
            except ImportError as error:
                raise EmbeddingError(
                    "the embedding library is not installed: run `uv sync --group embeddings`"
                ) from error
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _encode(self, texts: list[str]) -> list[Vector]:
        rows = self._load().encode(
            texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False
        )
        return [[float(number) for number in row] for row in rows]

    def embed_passages(self, texts: Sequence[str]) -> list[Vector]:
        if not texts:
            return []
        return self._encode([PASSAGE_PREFIX + text for text in texts])

    def embed_query(self, text: str) -> Vector:
        return self._encode([QUERY_PREFIX + text])[0]


def embedder_from_env(environ: Mapping[str, str] = os.environ) -> Embedder:
    """The embedder to use: the model named in EMBEDDING_MODEL, or the default one."""
    return SentenceTransformerEmbedder(environ.get("EMBEDDING_MODEL") or MODEL_NAME)
