import sys
import types
from collections.abc import Sequence
from typing import Any

import pytest

from construction_safety_rag import db
from construction_safety_rag.bm25 import Hit, Index
from construction_safety_rag.chunks import passage_text
from construction_safety_rag.embeddings import Embedder, EmbeddingError
from construction_safety_rag.models import Chunk
from construction_safety_rag.rerank import (
    RERANK_MODEL,
    CrossEncoderReranker,
    rerank_hits,
    rerank_search,
    reranker_from_env,
)


def chunk(path: str, text: str = "text") -> Chunk:
    return Chunk(path=path, section_id="1926.502", heading="Guardrails", subpart="M", text=text)


def hit(path: str, score: float = 0.0) -> Hit:
    return Hit(chunk(path), score)


def paths(hits: Sequence[Hit]) -> list[str]:
    return [h.chunk.path for h in hits]


# rerank_hits


def test_the_hits_come_back_best_score_first() -> None:
    hits = [hit("a"), hit("b"), hit("c")]

    assert paths(rerank_hits(hits, [0.1, 0.9, 0.5], 3)) == ["b", "c", "a"]


def test_only_the_first_top_k_are_kept() -> None:
    hits = [hit("a"), hit("b"), hit("c")]

    assert paths(rerank_hits(hits, [0.1, 0.9, 0.5], 2)) == ["b", "c"]


def test_a_top_k_bigger_than_the_hits_gives_all_of_them() -> None:
    assert paths(rerank_hits([hit("a"), hit("b")], [1.0, 2.0], 10)) == ["b", "a"]


def test_a_top_k_of_zero_gives_nothing() -> None:
    assert rerank_hits([hit("a")], [1.0], 0) == []


def test_no_hits_give_nothing() -> None:
    assert rerank_hits([], [], 4) == []


def test_hits_with_the_same_score_keep_their_order() -> None:
    hits = [hit("a"), hit("b"), hit("c"), hit("d")]

    assert paths(rerank_hits(hits, [0.5, 0.9, 0.5, 0.5], 4)) == ["b", "a", "c", "d"]


def test_each_hit_carries_its_new_score_in_place_of_the_old_one() -> None:
    result = rerank_hits([hit("a", 0.02), hit("b", 0.03)], [7.0, 3.0], 2)

    assert [(h.chunk.path, h.score) for h in result] == [("a", 7.0), ("b", 3.0)]


def test_negative_scores_are_ordered_like_any_other() -> None:
    hits = [hit("a"), hit("b"), hit("c")]

    assert paths(rerank_hits(hits, [-3.0, -1.0, -2.0], 3)) == ["b", "c", "a"]


def test_the_chunk_itself_is_not_changed() -> None:
    original = hit("a")

    (result,) = rerank_hits([original], [1.0], 1)

    assert result.chunk is original.chunk


def test_a_different_number_of_scores_and_hits_is_an_error() -> None:
    with pytest.raises(ValueError, match="2 hits but 1 scores"):
        rerank_hits([hit("a"), hit("b")], [1.0], 2)
    with pytest.raises(ValueError, match="1 hits but 2 scores"):
        rerank_hits([hit("a")], [1.0, 2.0], 1)


# rerank_search


class ScoresByWord:
    """A fake reranker: a passage scores the number of times "rail" is in it."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, list[str]]] = []

    def score(self, question: str, passages: Sequence[str]) -> list[float]:
        self.asked.append((question, list(passages)))
        return [float(passage.lower().count("rail")) for passage in passages]


def stored(connection: db.Connection, embedder: Embedder) -> Index:
    chunks = [
        chunk("one", "a guardrail needs a top rail"),
        chunk("two", "the rail rail rail of the rail"),
        chunk("three", "a stairway has a handrail"),
        chunk("four", "excavations need a protective system"),
    ]
    db.create_schema(connection)
    db.replace_chunks(connection, chunks, embedder.embed_passages([c.text for c in chunks]))
    return Index(chunks)


def test_the_reranker_has_the_last_word_on_the_order(
    connection: db.Connection, fake_embedder: Embedder
) -> None:
    index = stored(connection, fake_embedder)
    reranker = ScoresByWord()

    hits = rerank_search("top rail", index, connection, fake_embedder, reranker, top_k=2)

    assert paths(hits)[0] == "two"
    assert len(hits) == 2


def test_the_reranker_reads_the_question_and_the_passages_that_are_embedded(
    connection: db.Connection, fake_embedder: Embedder
) -> None:
    index = stored(connection, fake_embedder)
    reranker = ScoresByWord()

    rerank_search("top rail", index, connection, fake_embedder, reranker, top_k=2)

    ((question, passages),) = reranker.asked
    assert question == "top rail"
    assert passage_text(chunk("two", "the rail rail rail of the rail")) in passages


def test_the_pool_limits_how_many_candidates_are_read(
    connection: db.Connection, fake_embedder: Embedder
) -> None:
    index = stored(connection, fake_embedder)
    reranker = ScoresByWord()

    rerank_search("top rail", index, connection, fake_embedder, reranker, top_k=1, pool=2)

    ((_, passages),) = reranker.asked
    assert len(passages) == 2


# the real class, with a fake library


class FakeCrossEncoder:
    loaded: list[str] = []
    asked: list[tuple[list[tuple[str, str]], dict[str, Any]]] = []

    def __init__(self, name: str) -> None:
        FakeCrossEncoder.loaded.append(name)

    def predict(self, pairs: list[tuple[str, str]], **options: Any) -> list[float]:
        FakeCrossEncoder.asked.append((pairs, options))
        return [float(len(passage)) for _, passage in pairs]


@pytest.fixture
def fake_library(monkeypatch: pytest.MonkeyPatch) -> type[FakeCrossEncoder]:
    FakeCrossEncoder.loaded = []
    FakeCrossEncoder.asked = []
    module = types.ModuleType("sentence_transformers")
    module.CrossEncoder = FakeCrossEncoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    return FakeCrossEncoder


def test_the_model_is_not_loaded_until_it_is_needed(
    fake_library: type[FakeCrossEncoder],
) -> None:
    CrossEncoderReranker()

    assert fake_library.loaded == []


def test_the_model_is_loaded_once_and_given_a_pair_for_each_passage(
    fake_library: type[FakeCrossEncoder],
) -> None:
    reranker = CrossEncoderReranker()

    first = reranker.score("q", ["ab", "abcd"])
    reranker.score("q", ["x"])

    assert first == [2.0, 4.0]
    assert fake_library.loaded == [RERANK_MODEL]
    assert fake_library.asked[0][0] == [("q", "ab"), ("q", "abcd")]


def test_no_passages_give_no_scores_and_do_not_load_the_model(
    fake_library: type[FakeCrossEncoder],
) -> None:
    assert CrossEncoderReranker().score("q", []) == []
    assert fake_library.loaded == []


def test_the_model_can_be_set_in_the_environment(
    fake_library: type[FakeCrossEncoder],
) -> None:
    reranker_from_env({"RERANK_MODEL": "some/other"}).score("q", ["a"])
    reranker_from_env({"RERANK_MODEL": ""}).score("q", ["a"])

    assert fake_library.loaded == ["some/other", RERANK_MODEL]


def test_a_missing_library_says_what_to_do(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)

    with pytest.raises(EmbeddingError, match="uv sync --group embeddings"):
        CrossEncoderReranker().score("q", ["a"])


# the real model: skipped where the library is not installed, such as in CI


def test_the_real_model_puts_the_passage_that_answers_first() -> None:
    pytest.importorskip("sentence_transformers")

    scores = CrossEncoderReranker().score(
        "How high must a guardrail top rail be?",
        [
            "Boil the tomatoes for ten minutes, then add salt and basil.",
            "Top edge height of top rails must be 42 inches above the walking surface.",
        ],
    )

    assert scores[1] > scores[0]
