"""Putting the best chunks first with a second, slower model: a reranker.

The search (BM25 and vectors) is fast but compares the question with each chunk from afar: the
vector of the question with the vector of the chunk. A cross-encoder reads the question and one
chunk together and gives the pair a score, which sees words that the vectors blur. It is too slow
to read every chunk, so it only re-orders the best 20 or so that the search found.
"""

import os
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from construction_safety_rag import db
from construction_safety_rag.answer import TOP_K
from construction_safety_rag.bm25 import Hit, Index
from construction_safety_rag.chunks import passage_text
from construction_safety_rag.embeddings import DEFAULT_TABLE, Embedder, EmbeddingError
from construction_safety_rag.retrieval import POOL, hybrid_search

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker(Protocol):
    """Anything that can score how well passages answer a question: the real model or a fake."""

    def score(self, question: str, passages: Sequence[str]) -> list[float]:
        """One score per passage, in the same order; a higher score is a better answer."""
        ...


class CrossEncoderReranker:
    """The real model, run on this computer. It is loaded on first use."""

    def __init__(self, model_name: str = RERANK_MODEL) -> None:
        self.model_name = model_name
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            try:
                # Imported here so that the rest of the program, and CI, work without PyTorch.
                from sentence_transformers import CrossEncoder
            except ImportError as error:
                raise EmbeddingError(
                    "the embedding library is not installed: run `uv sync --group embeddings`"
                ) from error
            self._model = CrossEncoder(self.model_name)
        return self._model

    def score(self, question: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        pairs = [(question, passage) for passage in passages]
        return [float(number) for number in self._load().predict(pairs, show_progress_bar=False)]


def reranker_from_env(environ: Mapping[str, str] = os.environ) -> Reranker:
    """The reranker to use: the model named in RERANK_MODEL, or the default one."""
    return CrossEncoderReranker(environ.get("RERANK_MODEL") or RERANK_MODEL)


def rerank_hits(hits: Sequence[Hit], scores: Sequence[float], top_k: int) -> list[Hit]:
    """The best `top_k` of the hits by their new scores, best first.

    `scores[i]` is the score of `hits[i]`. Each returned Hit carries its new score in place of the
    old one. Two hits with the same score keep the order they had. `top_k` is 0 or more: 0 gives
    []; more than there are hits gives all of them. Raises ValueError if there are not as many
    scores as hits.
    """
    if len(hits) != len(scores):
        raise ValueError(f"{len(hits)} hits but {len(scores)} scores")
    ranked = sorted(zip(hits, scores, strict=True), key=lambda pair: -pair[1])
    return [Hit(hit.chunk, float(score)) for hit, score in ranked[:top_k]]


def rerank_search(
    question: str,
    index: Index,
    connection: db.Connection,
    embedder: Embedder,
    reranker: Reranker,
    top_k: int = TOP_K,
    pool: int = POOL,
    table: str = DEFAULT_TABLE,
) -> list[Hit]:
    """The hybrid search's best `pool` chunks, re-ordered by the reranker, and the first `top_k`."""
    candidates = hybrid_search(question, index, connection, embedder, pool, pool, table)
    scores = reranker.score(question, [passage_text(hit.chunk) for hit in candidates])
    return rerank_hits(candidates, scores, top_k)
