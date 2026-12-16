import hashlib
import math
import os
import uuid
from collections.abc import Iterator, Sequence

import pytest

from construction_safety_rag import db
from construction_safety_rag.embeddings import DIMENSIONS, Embedder, Vector


class FakeEmbedder:
    """Stands in for the model in tests: no download, and the same text gives the same vector.

    Every word adds 1 to one of the places chosen by a hash of the word, so two texts that share
    words are closer than two that do not. The vector has length 1, like the real ones.
    """

    def __init__(self) -> None:
        self.passage_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    def _vector(self, text: str) -> Vector:
        counts = [0.0] * DIMENSIONS
        for word in text.lower().split():
            counts[int.from_bytes(hashlib.sha256(word.encode()).digest()[:4]) % DIMENSIONS] += 1.0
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


LOCAL_DATABASE = "postgresql://csrag:csrag@127.0.0.1:5436/csrag"


@pytest.fixture
def database_url() -> str:
    """The URL of the database the tests use: DATABASE_URL (as in CI), or the local one."""
    return os.environ.get("DATABASE_URL", LOCAL_DATABASE)


@pytest.fixture
def connection(database_url: str) -> Iterator[db.Connection]:
    """A connection to a database whose tables live in a schema made for this one test.

    The schema is dropped afterwards, so the tests never touch the data you indexed yourself.
    Without a database the tests are skipped on your computer, but fail in CI (where the
    CI variable is set), so that a broken database setup cannot pass unnoticed.
    """
    try:
        conn = db.connect(database_url)
    except db.DatabaseError as error:
        if os.environ.get("CI"):
            raise
        pytest.skip(f"no database: {error}")
    schema = f"test_{uuid.uuid4().hex}"
    conn.execute(f"CREATE SCHEMA {schema}")
    conn.execute(f"SET search_path TO {schema}, public")
    conn.commit()
    try:
        yield conn
    finally:
        conn.rollback()
        conn.execute(f"DROP SCHEMA {schema} CASCADE")
        conn.commit()
        conn.close()
