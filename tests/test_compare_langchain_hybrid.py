"""LangChain's hybrid retrieval: our BM25 as a retriever, and the ensemble that joins it."""

import pytest

pytest.importorskip("langchain_postgres")

from langchain_core.callbacks import CallbackManagerForRetrieverRun  # noqa: E402
from langchain_core.documents import Document  # noqa: E402
from langchain_core.retrievers import BaseRetriever  # noqa: E402

from construction_safety_rag.bm25 import Index  # noqa: E402
from construction_safety_rag.compare.langchain_side import (  # noqa: E402
    Bm25Retriever,
    hybrid_hits,
    langchain_hybrid,
    to_document,
)
from construction_safety_rag.models import Chunk  # noqa: E402


def chunk(path: str, text: str) -> Chunk:
    return Chunk(path, "1926.1", "Heading", "X", text)


CHUNKS = [
    chunk("1926.1(a)", "guardrail top rail height inches"),
    chunk("1926.1(b)", "scaffold platform width planks"),
    chunk("1926.1(c)", "ladder rungs spacing climbing"),
    chunk("1926.1(d)", "trench cave-in protective system"),
]


class FixedRetriever(BaseRetriever):
    """A retriever that always returns the chunks it was given, in that order."""

    chunks: list[Chunk]

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return [to_document(c) for c in self.chunks]


def paths(documents: list[Document]) -> list[str]:
    return [document.metadata["path"] for document in documents]


def test_bm25_retriever_returns_matching_chunks_best_first() -> None:
    retriever = Bm25Retriever(index=Index(CHUNKS), k=2)
    documents = retriever.invoke("ladder rungs spacing climbing guardrail")
    assert paths(documents) == ["1926.1(c)", "1926.1(a)"]


def test_bm25_retriever_documents_are_the_ones_to_document_makes() -> None:
    documents = Bm25Retriever(index=Index(CHUNKS)).invoke("scaffold platform")
    assert documents[0] == to_document(CHUNKS[1])


def test_bm25_retriever_respects_k() -> None:
    question = "ladder rungs scaffold trench"
    assert len(Bm25Retriever(index=Index(CHUNKS), k=1).invoke(question)) == 1
    assert len(Bm25Retriever(index=Index(CHUNKS), k=3).invoke(question)) == 3


def test_bm25_retriever_finds_nothing_for_unknown_words() -> None:
    assert Bm25Retriever(index=Index(CHUNKS)).invoke("zzzz") == []


def test_hybrid_puts_a_chunk_found_by_both_first() -> None:
    vector = FixedRetriever(chunks=[CHUNKS[2], CHUNKS[0], CHUNKS[1]])
    keyword = FixedRetriever(chunks=[CHUNKS[3], CHUNKS[0]])
    documents = langchain_hybrid(vector, keyword).invoke("anything")
    assert paths(documents)[0] == "1926.1(a)"


def test_hybrid_counts_a_chunk_found_by_both_once() -> None:
    vector = FixedRetriever(chunks=[CHUNKS[0], CHUNKS[1]])
    keyword = FixedRetriever(chunks=[CHUNKS[0], CHUNKS[2]])
    found = paths(langchain_hybrid(vector, keyword).invoke("anything"))
    assert sorted(found) == ["1926.1(a)", "1926.1(b)", "1926.1(c)"]


def test_hybrid_same_path_different_text_is_one_chunk() -> None:
    # the default of the library compares the text: "path" must be what counts
    vector = FixedRetriever(chunks=[chunk("1926.1(a)", "one text")])
    keyword = FixedRetriever(chunks=[chunk("1926.1(a)", "another text")])
    assert len(langchain_hybrid(vector, keyword).invoke("anything")) == 1


def test_hybrid_weights_the_two_sides_the_same() -> None:
    vector = FixedRetriever(chunks=[CHUNKS[0]])
    keyword = FixedRetriever(chunks=[CHUNKS[1]])
    assert paths(langchain_hybrid(vector, keyword).invoke("q")) == ["1926.1(a)", "1926.1(b)"]
    assert paths(langchain_hybrid(keyword, vector).invoke("q")) == ["1926.1(b)", "1926.1(a)"]


def test_hybrid_uses_c_60() -> None:
    ensemble = langchain_hybrid(FixedRetriever(chunks=[]), FixedRetriever(chunks=[]))
    assert ensemble.c == 60
    assert ensemble.weights == [0.5, 0.5]
    assert ensemble.id_key == "path"


def test_hybrid_hits_are_hits_with_the_chunks_cut_to_top_k() -> None:
    retriever = FixedRetriever(chunks=CHUNKS)
    hits = hybrid_hits(retriever, "anything", 2)
    assert [hit.chunk for hit in hits] == CHUNKS[:2]
    assert all(hit.score == 0.0 for hit in hits)


def test_hybrid_hits_of_nothing() -> None:
    assert hybrid_hits(FixedRetriever(chunks=[]), "anything", 4) == []


def test_bm25_and_vector_side_together_find_the_chunk() -> None:
    keyword = Bm25Retriever(index=Index(CHUNKS))
    vector = FixedRetriever(chunks=[CHUNKS[3], CHUNKS[0]])
    hits = hybrid_hits(langchain_hybrid(vector, keyword), "guardrail top rail", 2)
    assert hits[0].chunk.path == "1926.1(a)"
