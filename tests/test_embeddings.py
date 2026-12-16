import math
import sys
import types
from typing import Any

import pytest

from construction_safety_rag.embeddings import (
    DIMENSIONS,
    MODEL_NAME,
    MODELS,
    PASSAGE_PREFIX,
    QUERY_PREFIX,
    Embedder,
    EmbeddingError,
    SentenceTransformerEmbedder,
    embedder_from_env,
    model_spec,
    spec_from_env,
)


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


class FakeModel:
    """Stands in for the sentence-transformers model: remembers how it was called."""

    loaded: list[str] = []
    encoded: list[tuple[list[str], dict[str, Any]]] = []

    def __init__(self, name: str) -> None:
        FakeModel.loaded.append(name)

    def encode(self, texts: list[str], **options: Any) -> list[list[float]]:
        FakeModel.encoded.append((texts, options))
        return [[1.0, 0.0] for _ in texts]


@pytest.fixture
def fake_library(monkeypatch: pytest.MonkeyPatch) -> type[FakeModel]:
    """Puts a fake `sentence_transformers` where `import sentence_transformers` finds it."""
    FakeModel.loaded = []
    FakeModel.encoded = []
    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    return FakeModel


# the fake used by the other tests


def test_the_fake_gives_the_same_vector_for_the_same_text(fake_embedder: Embedder) -> None:
    assert fake_embedder.embed_query("top rail") == fake_embedder.embed_query("top rail")


def test_the_fake_vectors_have_length_one(fake_embedder: Embedder) -> None:
    (vector,) = fake_embedder.embed_passages(["a guardrail system must have a top rail"])

    assert math.isclose(dot(vector, vector), 1.0)


def test_the_fake_puts_texts_with_shared_words_closer(fake_embedder: Embedder) -> None:
    rail, rail_height, soup = fake_embedder.embed_passages(
        ["top rail height", "top rail", "tomato soup recipe"]
    )

    assert dot(rail, rail_height) > dot(rail, soup)


# the real class, with a fake library


def test_the_model_is_not_loaded_until_it_is_needed(fake_library: type[FakeModel]) -> None:
    SentenceTransformerEmbedder()

    assert fake_library.loaded == []


def test_the_model_is_loaded_once(fake_library: type[FakeModel]) -> None:
    embedder = SentenceTransformerEmbedder()

    embedder.embed_query("a")
    embedder.embed_passages(["b"])

    assert fake_library.loaded == [MODEL_NAME]


def test_passages_get_the_passage_prefix_and_queries_the_query_prefix(
    fake_library: type[FakeModel],
) -> None:
    embedder = SentenceTransformerEmbedder()

    embedder.embed_passages(["one", "two"])
    embedder.embed_query("question")

    assert fake_library.encoded[0][0] == [PASSAGE_PREFIX + "one", PASSAGE_PREFIX + "two"]
    assert fake_library.encoded[1][0] == [QUERY_PREFIX + "question"]


def test_the_vectors_are_asked_normalised(fake_library: type[FakeModel]) -> None:
    SentenceTransformerEmbedder().embed_query("question")

    assert fake_library.encoded[0][1]["normalize_embeddings"] is True


def test_one_vector_comes_back_per_passage_and_one_for_a_query(
    fake_library: type[FakeModel],
) -> None:
    embedder = SentenceTransformerEmbedder()

    assert embedder.embed_passages(["a", "b", "c"]) == [[1.0, 0.0]] * 3
    assert embedder.embed_query("q") == [1.0, 0.0]


def test_no_passages_give_no_vectors_and_do_not_load_the_model(
    fake_library: type[FakeModel],
) -> None:
    assert SentenceTransformerEmbedder().embed_passages([]) == []
    assert fake_library.loaded == []


def test_another_model_can_be_named(fake_library: type[FakeModel]) -> None:
    SentenceTransformerEmbedder("some/other-model").embed_query("q")

    assert fake_library.loaded == ["some/other-model"]


def test_a_missing_library_says_how_to_install_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)

    with pytest.raises(EmbeddingError, match="uv sync --group embeddings"):
        SentenceTransformerEmbedder().embed_query("q")


def test_the_missing_library_error_keeps_the_import_error_as_its_cause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)

    with pytest.raises(EmbeddingError) as raised:
        SentenceTransformerEmbedder().embed_query("q")

    assert isinstance(raised.value.__cause__, ImportError)


# embedder_from_env


def test_the_default_model_is_used_without_the_variable(fake_library: type[FakeModel]) -> None:
    embedder = embedder_from_env({})
    embedder.embed_query("q")

    assert fake_library.loaded == [MODEL_NAME]


def test_the_model_can_be_set_in_the_environment(fake_library: type[FakeModel]) -> None:
    embedder_from_env({"EMBEDDING_MODEL": "some/other-model"}).embed_query("q")

    assert fake_library.loaded == ["some/other-model"]


def test_an_empty_variable_means_the_default(fake_library: type[FakeModel]) -> None:
    embedder_from_env({"EMBEDDING_MODEL": ""}).embed_query("q")

    assert fake_library.loaded == [MODEL_NAME]


# the real model: skipped where the library is not installed, such as in CI


def test_the_real_model_ranks_the_matching_passage_first() -> None:
    pytest.importorskip("sentence_transformers")
    embedder = SentenceTransformerEmbedder()

    rail, soup = embedder.embed_passages(
        [
            "Top edge height of top rails must be 42 inches above the walking surface.",
            "Boil the tomatoes for ten minutes, then add salt and basil.",
        ]
    )
    question = embedder.embed_query("How high must a guardrail top rail be?")

    assert len(question) == DIMENSIONS
    assert math.isclose(dot(question, question), 1.0, rel_tol=1e-4)
    assert dot(question, rail) > dot(question, soup)


# the models we know


def test_the_default_model_keeps_its_vectors_in_the_chunks_table() -> None:
    spec = model_spec(MODEL_NAME)

    assert (spec.dimensions, spec.table) == (DIMENSIONS, "chunks")


def test_a_bigger_model_has_a_table_and_a_vector_size_of_its_own() -> None:
    spec = model_spec("intfloat/multilingual-e5-base")

    assert (spec.dimensions, spec.table) == (768, "chunks_e5_base")


def test_every_model_has_its_own_table() -> None:
    tables = [spec.table for spec in MODELS.values()]

    assert len(set(tables)) == len(tables)


def test_an_unknown_model_lists_the_ones_that_are_known() -> None:
    with pytest.raises(EmbeddingError, match="unknown embedding model 'nope'.*multilingual-e5"):
        model_spec("nope")


def test_the_spec_comes_from_the_environment_or_the_default() -> None:
    assert spec_from_env({}).name == MODEL_NAME
    assert spec_from_env({"EMBEDDING_MODEL": ""}).name == MODEL_NAME
    assert spec_from_env({"EMBEDDING_MODEL": "intfloat/multilingual-e5-base"}).table == (
        "chunks_e5_base"
    )
