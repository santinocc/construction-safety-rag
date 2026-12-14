import hashlib
import math
from collections.abc import Sequence

import pytest

from construction_safety_rag.embeddings import Embedder, Vector

FAKE_DIMENSIONS = 16


class FakeEmbedder:
    """Stands in for the model in tests: no download, and the same text gives the same vector.

    Every word adds 1 to one of 16 places chosen by a hash of the word, so two texts that share
    words are closer than two that do not. The vector has length 1, like the real ones.
    """

    def __init__(self) -> None:
        self.passage_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    def _vector(self, text: str) -> Vector:
        counts = [0.0] * FAKE_DIMENSIONS
        for word in text.lower().split():
            counts[hashlib.sha256(word.encode()).digest()[0] % FAKE_DIMENSIONS] += 1.0
        length = math.sqrt(sum(number * number for number in counts)) or 1.0
        return [number / length for number in counts]

    def embed_passages(self, texts: Sequence[str]) -> list[Vector]:
        self.passage_calls.append(list(texts))
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> Vector:
        self.query_calls.append(text)
        return self._vector(text)


@pytest.fixture
def fake_embedder() -> Embedder:
    return FakeEmbedder()
