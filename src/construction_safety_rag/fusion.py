"""Combining the results of several searches into one list."""

from collections.abc import Sequence

from construction_safety_rag.bm25 import Hit
from construction_safety_rag.models import Chunk

RRF_K = 60  # the usual constant: it keeps one first place from outweighing agreement between lists


def rrf(rankings: Sequence[Sequence[Hit]], k: int = RRF_K) -> list[Hit]:
    """Reciprocal rank fusion: one list from several, using only the place of each chunk.

    A chunk gets 1 / (k + place) from each list it is in, the best place being 1, and the sum of
    these is its new score. The scores of the input hits are ignored, so lists that score on
    different scales (BM25 up to 17, cosine near 0.8) can be combined. The best come first; chunks
    with the same score keep the order in which they were first seen. A chunk is the same chunk
    when its path is the same, and the chunk of the first list that has it is returned.
    """
    chunks: dict[str, Chunk] = {}
    scores: dict[str, float] = {}
    for ranking in rankings:
        for place, hit in enumerate(ranking, start=1):
            path = hit.chunk.path
            chunks.setdefault(path, hit.chunk)
            scores[path] = scores.get(path, 0.0) + 1 / (k + place)
    ordered = sorted(scores, key=lambda path: scores[path], reverse=True)
    return [Hit(chunks[path], scores[path]) for path in ordered]
