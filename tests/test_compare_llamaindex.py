import asyncio
from collections.abc import Sequence
from pathlib import Path

import pytest

pytest.importorskip("llama_index.core")

from llama_index.core.base.base_retriever import BaseRetriever  # noqa: E402
from llama_index.core.embeddings import BaseEmbedding  # noqa: E402
from llama_index.core.schema import (  # noqa: E402
    MetadataMode,
    NodeWithScore,
    QueryBundle,
    TextNode,
)

from construction_safety_rag.bm25 import Index, search  # noqa: E402
from construction_safety_rag.chunks import build_chunks, passage_text  # noqa: E402
from construction_safety_rag.compare.llamaindex_side import (  # noqa: E402
    Bm25Retriever,
    ChunkEmbedding,
    hit_from_node,
    hybrid_hits,
    llamaindex_hybrid,
    to_node,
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

CHUNKS = [
    Chunk("1926.1(a)", "1926.1", "Heading", "X", "guardrail top rail height inches"),
    Chunk("1926.1(b)", "1926.1", "Heading", "X", "scaffold platform width planks"),
    Chunk("1926.1(c)", "1926.1", "Heading", "X", "ladder rungs spacing climbing"),
    Chunk("1926.1(d)", "1926.1", "Heading", "X", "trench cave-in protective system"),
]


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


class FixedRetriever(BaseRetriever):
    """A retriever that always returns the chunks it was given, in that order, scores falling."""

    def __init__(self, chunks: list[Chunk]) -> None:
        super().__init__()
        self._chunks = chunks

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        count = len(self._chunks)
        return [
            NodeWithScore(node=to_node(chunk), score=float(count - place))
            for place, chunk in enumerate(self._chunks)
        ]


def paths(results: list[NodeWithScore]) -> list[str]:
    return [result.node.metadata["path"] for result in results]


def test_the_embedding_is_a_llamaindex_embedding() -> None:
    assert isinstance(ChunkEmbedding(RecordingEmbedder()), BaseEmbedding)


def test_texts_are_embedded_as_passages_and_in_order() -> None:
    embedder = RecordingEmbedder()

    vectors = ChunkEmbedding(embedder).get_text_embedding_batch(["one", "two words"])

    assert embedder.calls == [("passages", ["one", "two words"])]
    assert vectors == [[3.0], [9.0]]


def test_one_text_is_embedded_as_a_passage() -> None:
    embedder = RecordingEmbedder()

    assert ChunkEmbedding(embedder).get_text_embedding("one") == [3.0]
    assert embedder.calls == [("passages", ["one"])]


def test_a_question_is_embedded_as_a_query() -> None:
    embedder = RecordingEmbedder()

    assert ChunkEmbedding(embedder).get_query_embedding("what") == [-4.0]
    assert embedder.calls == [("query", "what")]


def test_a_question_is_embedded_as_a_query_when_asked_asynchronously() -> None:
    embedder = RecordingEmbedder()

    assert asyncio.run(ChunkEmbedding(embedder).aget_query_embedding("what")) == [-4.0]
    assert embedder.calls == [("query", "what")]


def test_a_node_holds_the_text_that_is_embedded_and_the_path_as_id() -> None:
    node = to_node(CHUNK)

    assert isinstance(node, TextNode)
    assert node.text == passage_text(CHUNK)
    assert node.id_ == "1926.502(b)(1)"


def test_a_node_keeps_what_is_needed_to_rebuild_the_chunk() -> None:
    assert to_node(CHUNK).metadata == {
        "path": "1926.502(b)(1)",
        "section_id": "1926.502",
        "heading": "Criteria and practices.",
        "subpart": "M",
    }


def test_what_is_embedded_is_the_passage_text_alone() -> None:
    # LlamaIndex puts the metadata in front of the text before embedding, unless told not to
    assert to_node(CHUNK).get_content(MetadataMode.EMBED) == passage_text(CHUNK)


def test_what_a_language_model_would_read_is_the_passage_text_alone() -> None:
    assert to_node(CHUNK).get_content(MetadataMode.LLM) == passage_text(CHUNK)


def test_a_hit_from_a_node_has_the_chunk_and_the_score() -> None:
    hit = hit_from_node(NodeWithScore(node=to_node(CHUNK), score=0.75))

    assert hit.chunk == CHUNK
    assert hit.score == 0.75


def test_a_result_without_a_score_gets_zero() -> None:
    assert hit_from_node(NodeWithScore(node=to_node(CHUNK), score=None)).score == 0.0


def test_only_the_first_heading_is_removed_from_the_text() -> None:
    chunk = Chunk("p(1)", "p", "Scope.", "M", "Scope.\nand so on")

    assert hit_from_node(NodeWithScore(node=to_node(chunk), score=1.0)).chunk == chunk


def test_every_real_chunk_comes_back_as_itself() -> None:
    chunks = build_chunks(load_sections(Path("data/ecfr"), "2026-12-01"))

    for chunk in chunks:
        assert hit_from_node(NodeWithScore(node=to_node(chunk), score=1.0)).chunk == chunk


def test_bm25_retriever_returns_matching_chunks_best_first_with_their_scores() -> None:
    index = Index(CHUNKS)

    results = Bm25Retriever(index, k=2).retrieve("ladder rungs spacing climbing guardrail")

    assert paths(results) == ["1926.1(c)", "1926.1(a)"]
    assert [result.score for result in results] == [
        hit.score for hit in search(index, "ladder rungs spacing climbing guardrail", 2)
    ]


def test_bm25_retriever_respects_k() -> None:
    question = "ladder rungs scaffold trench"

    assert len(Bm25Retriever(Index(CHUNKS), k=1).retrieve(question)) == 1
    assert len(Bm25Retriever(Index(CHUNKS), k=3).retrieve(question)) == 3


def test_bm25_retriever_nodes_are_the_ones_to_node_makes() -> None:
    results = Bm25Retriever(Index(CHUNKS)).retrieve("scaffold platform")

    assert results[0].node.hash == to_node(CHUNKS[1]).hash


def test_bm25_retriever_finds_nothing_for_unknown_words() -> None:
    assert Bm25Retriever(Index(CHUNKS)).retrieve("zzzz") == []


def test_hybrid_puts_a_chunk_found_by_both_first() -> None:
    vector = FixedRetriever([CHUNKS[2], CHUNKS[0], CHUNKS[1]])
    keyword = FixedRetriever([CHUNKS[3], CHUNKS[0]])

    assert paths(llamaindex_hybrid(vector, keyword).retrieve("anything"))[0] == "1926.1(a)"


def test_hybrid_counts_a_chunk_found_by_both_once() -> None:
    vector = FixedRetriever([CHUNKS[0], CHUNKS[1]])
    keyword = FixedRetriever([CHUNKS[0], CHUNKS[2]])

    found = paths(llamaindex_hybrid(vector, keyword).retrieve("anything"))

    assert sorted(found) == ["1926.1(a)", "1926.1(b)", "1926.1(c)"]


def test_hybrid_does_not_cut_the_result_to_two_chunks() -> None:
    # the default of the library is 2
    vector = FixedRetriever(CHUNKS[:3])
    keyword = FixedRetriever(CHUNKS[1:])

    assert len(llamaindex_hybrid(vector, keyword).retrieve("anything")) == 4


def test_hybrid_adds_the_ranks_of_a_chunk_only_when_its_text_is_the_same() -> None:
    # unlike LangChain's id_key="path", the fusion compares text and metadata (the node's hash):
    # a chunk with the same path but other text is not the same chunk, and the ranks are not added
    same = llamaindex_hybrid(FixedRetriever([CHUNKS[0]]), FixedRetriever([CHUNKS[0]]))
    other = Chunk("1926.1(a)", "1926.1", "Heading", "X", "another text")
    different = llamaindex_hybrid(FixedRetriever([CHUNKS[0]]), FixedRetriever([other]))

    assert same.retrieve("q")[0].score == pytest.approx(2 / 60)
    assert different.retrieve("q")[0].score == pytest.approx(1 / 60)


def test_hybrid_the_first_retriever_wins_a_tie() -> None:
    vector = FixedRetriever([CHUNKS[0], CHUNKS[1]])
    keyword = FixedRetriever([CHUNKS[1], CHUNKS[0]])

    assert paths(llamaindex_hybrid(vector, keyword).retrieve("q")) == ["1926.1(a)", "1926.1(b)"]
    assert paths(llamaindex_hybrid(keyword, vector).retrieve("q")) == ["1926.1(b)", "1926.1(a)"]


def test_hybrid_scores_are_the_fused_ones() -> None:
    vector = FixedRetriever([CHUNKS[0], CHUNKS[1]])
    keyword = FixedRetriever([CHUNKS[0]])

    results = llamaindex_hybrid(vector, keyword).retrieve("q")

    assert results[0].score == pytest.approx(2 / 60)
    assert results[1].score == pytest.approx(1 / 61)


def test_hybrid_asks_no_language_model_for_more_questions() -> None:
    # an ImportError or a call to a model would show here: a mock that fails if it is used
    retriever = llamaindex_hybrid(FixedRetriever(CHUNKS), FixedRetriever(CHUNKS))

    assert retriever.num_queries == 1
    assert not retriever.use_async
    assert len(retriever.retrieve("anything")) == 4


def test_hybrid_hits_are_hits_with_the_chunks_cut_to_top_k() -> None:
    hits = hybrid_hits(FixedRetriever(CHUNKS), "anything", 2)

    assert [hit.chunk for hit in hits] == CHUNKS[:2]
    assert [hit.score for hit in hits] == [4.0, 3.0]


def test_hybrid_hits_of_nothing() -> None:
    assert hybrid_hits(FixedRetriever([]), "anything", 4) == []


def test_bm25_and_vector_side_together_find_the_chunk() -> None:
    keyword = Bm25Retriever(Index(CHUNKS))
    vector = FixedRetriever([CHUNKS[3], CHUNKS[0]])

    hits = hybrid_hits(llamaindex_hybrid(vector, keyword), "guardrail top rail", 2)

    assert hits[0].chunk.path == "1926.1(a)"
