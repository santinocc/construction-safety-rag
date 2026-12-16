from collections.abc import Sequence

import pytest

pytest.importorskip("langchain_core")

from langchain_core.documents import Document  # noqa: E402
from langchain_core.embeddings import Embeddings  # noqa: E402

from construction_safety_rag.bm25 import Hit  # noqa: E402
from construction_safety_rag.chunks import build_chunks, passage_text  # noqa: E402
from construction_safety_rag.compare.langchain_side import (  # noqa: E402
    ChunkEmbeddings,
    connection_string,
    hit_from_document,
    to_document,
)
from construction_safety_rag.embeddings import Vector  # noqa: E402
from construction_safety_rag.models import Chunk  # noqa: E402
from construction_safety_rag.parser import load_sections  # noqa: E402

CHUNK = Chunk(
    "1926.502(b)(1)",
    "1926.502",
    "Criteria and practices.",
    "M",
    "(b)(1) Top edge height of top rails is 42 inches.",
)


class RecordingEmbedder:
    """Remembers which of the two ways of embedding was used, and with what."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    def embed_passages(self, texts: Sequence[str]) -> list[Vector]:
        self.calls.append(("passages", list(texts)))
        return [[float(len(text))] for text in texts]

    def embed_query(self, text: str) -> Vector:
        self.calls.append(("query", text))
        return [-float(len(text))]


def test_the_embeddings_are_a_langchain_embeddings() -> None:
    assert isinstance(ChunkEmbeddings(RecordingEmbedder()), Embeddings)


def test_documents_are_embedded_as_passages_and_in_order() -> None:
    embedder = RecordingEmbedder()

    vectors = ChunkEmbeddings(embedder).embed_documents(["one", "two words"])

    assert embedder.calls == [("passages", ["one", "two words"])]
    assert vectors == [[3.0], [9.0]]


def test_a_question_is_embedded_as_a_query() -> None:
    embedder = RecordingEmbedder()

    vector = ChunkEmbeddings(embedder).embed_query("how high?")

    assert embedder.calls == [("query", "how high?")]
    assert vector == [-9.0]


def test_no_documents_give_no_vectors() -> None:
    assert ChunkEmbeddings(RecordingEmbedder()).embed_documents([]) == []


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (
            "postgresql://csrag:pw@127.0.0.1:5436/csrag",
            "postgresql+psycopg://csrag:pw@127.0.0.1:5436/csrag",
        ),
        ("postgresql+psycopg://u:p@h:1/d", "postgresql+psycopg://u:p@h:1/d"),
    ],
)
def test_the_connection_string_names_the_driver(url: str, expected: str) -> None:
    assert connection_string(url) == expected


def test_a_document_holds_what_is_embedded_and_what_identifies_the_chunk() -> None:
    document = to_document(CHUNK)

    assert isinstance(document, Document)
    assert document.page_content == passage_text(CHUNK)
    assert document.page_content == "Criteria and practices.\n" + CHUNK.text
    assert document.metadata == {
        "path": "1926.502(b)(1)",
        "section_id": "1926.502",
        "heading": "Criteria and practices.",
        "subpart": "M",
    }


def test_a_hit_is_rebuilt_from_a_document_with_its_score() -> None:
    hit = hit_from_document(to_document(CHUNK), 0.25)

    assert hit == Hit(CHUNK, 0.25)
    assert isinstance(hit.score, float)


def test_only_the_first_heading_is_taken_off_the_text() -> None:
    chunk = Chunk("1926.450(a)", "1926.450", "Scope.", "L", "Scope.\nMore text.")

    assert hit_from_document(to_document(chunk), 1.0).chunk == chunk


def test_every_real_chunk_comes_back_the_same() -> None:
    chunks = build_chunks(load_sections())

    assert [hit_from_document(to_document(chunk), 0.0).chunk for chunk in chunks] == chunks
