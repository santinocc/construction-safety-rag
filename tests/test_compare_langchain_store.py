import uuid
from collections.abc import Iterator

import pytest

pytest.importorskip("langchain_postgres")

from langchain_postgres import PGVector  # noqa: E402

from construction_safety_rag import cli, db  # noqa: E402
from construction_safety_rag.chunks import passage_text  # noqa: E402
from construction_safety_rag.compare.langchain_side import (  # noqa: E402
    index_chunks,
    make_store,
    vector_hits,
)
from construction_safety_rag.embeddings import Embedder  # noqa: E402
from construction_safety_rag.models import Chunk  # noqa: E402

CHUNKS = [
    Chunk("a(1)", "a", "Top rails.", "M", "the top rail must be forty two inches high"),
    Chunk("b(1)", "b", "Platforms.", "L", "a scaffold platform must be eighteen inches wide"),
    Chunk("c(1)", "c", "Trenches.", "P", "a trench five feet deep needs a protective system"),
]


@pytest.fixture
def store(
    connection: db.Connection, database_url: str, fake_embedder: Embedder
) -> Iterator[PGVector]:
    """A store in a collection of its own, removed afterwards (`connection` skips without a db)."""
    made = make_store(fake_embedder, database_url, f"test_{uuid.uuid4().hex}", reset=True)
    try:
        yield made
    finally:
        made.delete_collection()


def test_the_chunk_most_like_the_question_comes_first_with_similarity_one(store: PGVector) -> None:
    index_chunks(store, CHUNKS)

    hits = vector_hits(store, passage_text(CHUNKS[1]), 3)

    assert [hit.chunk for hit in hits][0] == CHUNKS[1]
    assert hits[0].score == pytest.approx(1.0)
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)
    assert all(hit.score < 1.0 for hit in hits[1:])


def test_all_the_chunks_come_back_as_our_chunks(store: PGVector) -> None:
    index_chunks(store, CHUNKS)

    hits = vector_hits(store, "anything at all", 10)

    assert sorted(hit.chunk.path for hit in hits) == ["a(1)", "b(1)", "c(1)"]
    assert {hit.chunk for hit in hits} == set(CHUNKS)


def test_top_k_limits_the_hits(store: PGVector) -> None:
    index_chunks(store, CHUNKS)

    assert len(vector_hits(store, "platform", 2)) == 2


def test_storing_the_same_chunks_again_does_not_add_copies(store: PGVector) -> None:
    index_chunks(store, CHUNKS)
    index_chunks(store, CHUNKS)

    assert len(vector_hits(store, "platform", 10)) == 3


def test_resetting_a_collection_empties_it(
    store: PGVector, database_url: str, fake_embedder: Embedder
) -> None:
    index_chunks(store, CHUNKS)
    name = store.collection_name

    fresh = make_store(fake_embedder, database_url, name, reset=True)

    assert vector_hits(fresh, "platform", 10) == []


def test_two_collections_do_not_mix(
    store: PGVector, database_url: str, fake_embedder: Embedder
) -> None:
    other = make_store(fake_embedder, database_url, f"test_{uuid.uuid4().hex}", reset=True)
    try:
        index_chunks(store, CHUNKS)

        assert vector_hits(other, "platform", 10) == []
    finally:
        other.delete_collection()


def test_two_collections_can_hold_the_same_chunks(
    store: PGVector, database_url: str, fake_embedder: Embedder
) -> None:
    other = make_store(fake_embedder, database_url, f"test_{uuid.uuid4().hex}", reset=True)
    try:
        index_chunks(store, CHUNKS)
        index_chunks(other, CHUNKS)

        assert len(vector_hits(store, "platform", 10)) == 3
        assert len(vector_hits(other, "platform", 10)) == 3
    finally:
        other.delete_collection()


def test_an_unusable_database_is_a_database_error(fake_embedder: Embedder) -> None:
    with pytest.raises(db.DatabaseError, match="LangChain's store could not use the database"):
        make_store(fake_embedder, "postgresql://csrag:secret-pw@127.0.0.1:1/csrag")


def test_the_database_error_does_not_show_the_password(fake_embedder: Embedder) -> None:
    with pytest.raises(db.DatabaseError) as error:
        make_store(fake_embedder, "postgresql://csrag:secret-pw@127.0.0.1:1/csrag")

    assert "secret-pw" not in str(error.value)
    assert "\n" not in str(error.value)


def test_the_command_loads_the_real_chunks_into_a_collection(
    monkeypatch: pytest.MonkeyPatch,
    connection: db.Connection,
    database_url: str,
    fake_embedder: Embedder,
    capsys: pytest.CaptureFixture[str],
) -> None:
    name = f"test_{uuid.uuid4().hex}"
    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.setattr(cli, "make_embedder", lambda: fake_embedder)
    try:
        code = cli.main(["compare-index", "--framework", "langchain", "--collection", name])

        out = capsys.readouterr().out
        store = make_store(fake_embedder, database_url, name)
        hits = vector_hits(store, "top rail height", 1000)
        assert code == 0
        assert f"stored {len(hits)} chunks in langchain's collection '{name}'" in out
        assert len(hits) > 500
        assert any(hit.chunk.path == "1926.502(b)(1)" for hit in hits)
    finally:
        make_store(fake_embedder, database_url, name).delete_collection()


def test_the_command_replaces_what_the_collection_held(
    monkeypatch: pytest.MonkeyPatch,
    connection: db.Connection,
    database_url: str,
    fake_embedder: Embedder,
) -> None:
    name = f"test_{uuid.uuid4().hex}"
    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.setattr(cli, "make_embedder", lambda: fake_embedder)
    old = make_store(fake_embedder, database_url, name, reset=True)
    index_chunks(
        old, [Chunk("old(1)", "old", "Old.", "M", "a chunk that is no longer in the text")]
    )
    try:
        cli.main(["compare-index", "--framework", "langchain", "--collection", name])

        hits = vector_hits(make_store(fake_embedder, database_url, name), "old chunk", 1000)
        assert "old(1)" not in {hit.chunk.path for hit in hits}
    finally:
        make_store(fake_embedder, database_url, name).delete_collection()


def test_the_command_reports_a_database_that_is_down(
    monkeypatch: pytest.MonkeyPatch, fake_embedder: Embedder, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://csrag:secret-pw@127.0.0.1:1/csrag")
    monkeypatch.setattr(cli, "make_embedder", lambda: fake_embedder)

    code = cli.main(["compare-index", "--framework", "langchain"])

    captured = capsys.readouterr()
    assert code == 1
    assert captured.err.startswith("error: LangChain's store could not use the database")
    assert "secret-pw" not in captured.err
