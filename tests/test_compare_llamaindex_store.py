import uuid
from collections.abc import Iterator

import psycopg
import pytest

pytest.importorskip("llama_index.vector_stores.postgres")

from llama_index.core import VectorStoreIndex  # noqa: E402

from construction_safety_rag import cli, db  # noqa: E402
from construction_safety_rag.chunks import passage_text  # noqa: E402
from construction_safety_rag.compare.llamaindex_side import (  # noqa: E402
    index_chunks,
    make_index,
    vector_hits,
)
from construction_safety_rag.embeddings import Embedder  # noqa: E402
from construction_safety_rag.models import Chunk  # noqa: E402

CHUNKS = [
    Chunk("a(1)", "a", "Top rails.", "M", "the top rail must be forty two inches high"),
    Chunk("b(1)", "b", "Platforms.", "L", "a scaffold platform must be eighteen inches wide"),
    Chunk("c(1)", "c", "Trenches.", "P", "a trench five feet deep needs a protective system"),
]


def drop_table(database_url: str, name: str) -> None:
    """Removes LlamaIndex's table for `name`: it has no call for that."""
    with psycopg.connect(database_url, autocommit=True) as connection:
        connection.execute(f'DROP TABLE IF EXISTS "data_{name}"')


def count_rows(database_url: str, name: str) -> int:
    with psycopg.connect(database_url) as connection:
        row = connection.execute(f'SELECT count(*) FROM "data_{name}"').fetchone()
    assert row is not None
    return int(row[0])


@pytest.fixture
def table(connection: db.Connection, database_url: str) -> Iterator[str]:
    """The name of a table of its own, removed afterwards (`connection` skips without a db)."""
    name = f"test_{uuid.uuid4().hex}"
    try:
        yield name
    finally:
        drop_table(database_url, name)


@pytest.fixture
def index(table: str, database_url: str, fake_embedder: Embedder) -> VectorStoreIndex:
    return make_index(fake_embedder, database_url, table, reset=True)


def test_the_chunk_most_like_the_question_comes_first_with_similarity_one(
    index: VectorStoreIndex,
) -> None:
    index_chunks(index, CHUNKS)

    hits = vector_hits(index, passage_text(CHUNKS[1]), 3)

    assert hits[0].chunk == CHUNKS[1]
    assert hits[0].score == pytest.approx(1.0)
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)
    assert all(hit.score < 1.0 for hit in hits[1:])


def test_all_the_chunks_come_back_as_our_chunks(index: VectorStoreIndex) -> None:
    index_chunks(index, CHUNKS)

    hits = vector_hits(index, "anything at all", 10)

    assert sorted(hit.chunk.path for hit in hits) == ["a(1)", "b(1)", "c(1)"]
    assert {hit.chunk for hit in hits} == set(CHUNKS)


def test_top_k_limits_the_hits(index: VectorStoreIndex) -> None:
    index_chunks(index, CHUNKS)

    assert len(vector_hits(index, "platform", 2)) == 2


def test_the_table_has_one_row_per_chunk(
    index: VectorStoreIndex, table: str, database_url: str
) -> None:
    index_chunks(index, CHUNKS)

    assert count_rows(database_url, table) == 3


def test_storing_the_same_chunks_again_does_not_add_copies(
    index: VectorStoreIndex, table: str, database_url: str
) -> None:
    index_chunks(index, CHUNKS)
    index_chunks(index, CHUNKS)

    assert count_rows(database_url, table) == 3


def test_resetting_a_table_empties_it(
    index: VectorStoreIndex, table: str, database_url: str, fake_embedder: Embedder
) -> None:
    index_chunks(index, CHUNKS)

    fresh = make_index(fake_embedder, database_url, table, reset=True)

    assert vector_hits(fresh, "platform", 10) == []


def test_making_an_index_again_without_reset_keeps_the_rows(
    index: VectorStoreIndex, table: str, database_url: str, fake_embedder: Embedder
) -> None:
    index_chunks(index, CHUNKS)

    again = make_index(fake_embedder, database_url, table)

    assert len(vector_hits(again, "platform", 10)) == 3


def test_two_tables_do_not_mix(
    index: VectorStoreIndex, database_url: str, fake_embedder: Embedder
) -> None:
    other_name = f"test_{uuid.uuid4().hex}"
    try:
        other = make_index(fake_embedder, database_url, other_name, reset=True)
        index_chunks(index, CHUNKS)

        assert vector_hits(other, "platform", 10) == []
    finally:
        drop_table(database_url, other_name)


def test_resetting_an_unusable_database_is_a_database_error(fake_embedder: Embedder) -> None:
    with pytest.raises(db.DatabaseError, match="LlamaIndex's store could not use the database"):
        make_index(fake_embedder, "postgresql://csrag:secret-pw@127.0.0.1:1/csrag", reset=True)


def test_searching_an_unusable_database_is_a_database_error(fake_embedder: Embedder) -> None:
    # making the index does not fail: the library only logs the problem and goes on
    index = make_index(fake_embedder, "postgresql://csrag:secret-pw@127.0.0.1:1/csrag")

    with pytest.raises(db.DatabaseError, match="LlamaIndex's store could not use the database"):
        vector_hits(index, "platform", 3)


def test_storing_in_an_unusable_database_is_a_database_error(fake_embedder: Embedder) -> None:
    index = make_index(fake_embedder, "postgresql://csrag:secret-pw@127.0.0.1:1/csrag")

    with pytest.raises(db.DatabaseError, match="LlamaIndex's store could not use the database"):
        index_chunks(index, CHUNKS)


def test_the_database_error_does_not_show_the_password(fake_embedder: Embedder) -> None:
    with pytest.raises(db.DatabaseError) as error:
        make_index(fake_embedder, "postgresql://csrag:secret-pw@127.0.0.1:1/csrag", reset=True)

    assert "secret-pw" not in str(error.value)
    assert "\n" not in str(error.value)


def test_the_command_loads_the_real_chunks_into_a_table(
    monkeypatch: pytest.MonkeyPatch,
    table: str,
    database_url: str,
    fake_embedder: Embedder,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.setattr(cli, "make_embedder", lambda: fake_embedder)

    code = cli.main(["compare-index", "--framework", "llamaindex", "--collection", table])

    out = capsys.readouterr().out
    rows = count_rows(database_url, table)
    hits = vector_hits(make_index(fake_embedder, database_url, table), "top rail height", 1000)
    assert code == 0
    assert f"stored {rows} chunks in llamaindex's collection '{table}'" in out
    assert rows > 500
    assert len(hits) == rows
    assert any(hit.chunk.path == "1926.502(b)(1)" for hit in hits)


def test_the_command_replaces_what_the_table_held(
    monkeypatch: pytest.MonkeyPatch, table: str, database_url: str, fake_embedder: Embedder
) -> None:
    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.setattr(cli, "make_embedder", lambda: fake_embedder)
    old = make_index(fake_embedder, database_url, table, reset=True)
    index_chunks(
        old, [Chunk("old(1)", "old", "Old.", "M", "a chunk that is no longer in the text")]
    )

    cli.main(["compare-index", "--framework", "llamaindex", "--collection", table])

    hits = vector_hits(make_index(fake_embedder, database_url, table), "old chunk", 1000)
    assert "old(1)" not in {hit.chunk.path for hit in hits}


def test_the_command_reports_a_database_that_is_down(
    monkeypatch: pytest.MonkeyPatch, fake_embedder: Embedder, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://csrag:secret-pw@127.0.0.1:1/csrag")
    monkeypatch.setattr(cli, "make_embedder", lambda: fake_embedder)

    code = cli.main(["compare-index", "--framework", "llamaindex"])

    captured = capsys.readouterr()
    assert code == 1
    assert "error: LlamaIndex's store could not use the database" in captured.err
    assert "secret-pw" not in captured.err + captured.out
