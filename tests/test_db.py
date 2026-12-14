import psycopg
import pytest

from construction_safety_rag import db
from construction_safety_rag.embeddings import DIMENSIONS, Embedder
from construction_safety_rag.models import Chunk


def chunk(path: str, text: str = "text", subpart: str = "M") -> Chunk:
    return Chunk(path=path, section_id="1926.502", heading="Guardrails", subpart=subpart, text=text)


def vectors(embedder: Embedder, chunks: list[Chunk]) -> list[list[float]]:
    return embedder.embed_passages([c.text for c in chunks])


def count(connection: db.Connection, jurisdiction: str | None = None) -> int:
    if jurisdiction is None:
        row = connection.execute("SELECT count(*) FROM chunks").fetchone()
    else:
        row = connection.execute(
            "SELECT count(*) FROM chunks WHERE jurisdiction = %s", (jurisdiction,)
        ).fetchone()
    assert row is not None
    return int(row[0])


# database_url


def test_the_url_comes_from_the_environment() -> None:
    assert db.database_url({"DATABASE_URL": "postgresql://x"}) == "postgresql://x"


def test_a_missing_url_says_what_to_do() -> None:
    with pytest.raises(db.DatabaseError, match=r"\.env"):
        db.database_url({})


def test_an_empty_url_is_missing() -> None:
    with pytest.raises(db.DatabaseError):
        db.database_url({"DATABASE_URL": ""})


# connect


def test_an_unreachable_database_says_how_to_start_it() -> None:
    with pytest.raises(db.DatabaseError, match="docker compose up"):
        db.connect("postgresql://csrag:csrag@127.0.0.1:1/csrag?connect_timeout=2")


def test_the_unreachable_database_error_keeps_its_cause() -> None:
    with pytest.raises(db.DatabaseError) as raised:
        db.connect("postgresql://csrag:csrag@127.0.0.1:1/csrag?connect_timeout=2")

    assert isinstance(raised.value.__cause__, psycopg.OperationalError)


# create_schema


def test_the_schema_can_be_created_twice(connection: db.Connection) -> None:
    db.create_schema(connection)
    db.create_schema(connection)

    assert count(connection) == 0


# replace_chunks and load_chunks


def test_stored_chunks_come_back_whole_and_in_order(
    connection: db.Connection, fake_embedder: Embedder
) -> None:
    db.create_schema(connection)
    chunks = [chunk("1926.502(b)(2)", "second"), chunk("1926.502(b)(1)", "first", subpart="X")]

    db.replace_chunks(connection, chunks, vectors(fake_embedder, chunks))

    assert db.load_chunks(connection) == chunks


def test_storing_again_replaces_the_chunks(
    connection: db.Connection, fake_embedder: Embedder
) -> None:
    db.create_schema(connection)
    old = [chunk("a"), chunk("b"), chunk("c")]
    new = [chunk("b", "new text")]
    db.replace_chunks(connection, old, vectors(fake_embedder, old))

    db.replace_chunks(connection, new, vectors(fake_embedder, new))

    assert db.load_chunks(connection) == new


def test_replacing_one_jurisdiction_leaves_the_others(
    connection: db.Connection, fake_embedder: Embedder
) -> None:
    db.create_schema(connection)
    us, jp = [chunk("us-1"), chunk("us-2")], [chunk("jp-1")]
    db.replace_chunks(connection, us, vectors(fake_embedder, us), "US")
    db.replace_chunks(connection, jp, vectors(fake_embedder, jp), "JP")
    again = [chunk("us-3")]

    db.replace_chunks(connection, again, vectors(fake_embedder, again), "US")

    assert db.load_chunks(connection, "US") == again
    assert db.load_chunks(connection, "JP") == jp


def test_the_chunks_of_the_named_jurisdiction_are_the_ones_replaced(
    connection: db.Connection, fake_embedder: Embedder
) -> None:
    db.create_schema(connection)
    first, second = [chunk("jp-1")], [chunk("jp-2")]
    db.replace_chunks(connection, first, vectors(fake_embedder, first), "JP")

    db.replace_chunks(connection, second, vectors(fake_embedder, second), "JP")

    assert db.load_chunks(connection, "JP") == second


def test_chunks_of_another_jurisdiction_are_not_loaded(
    connection: db.Connection, fake_embedder: Embedder
) -> None:
    db.create_schema(connection)
    chunks = [chunk("a")]
    db.replace_chunks(connection, chunks, vectors(fake_embedder, chunks), "JP")

    assert db.load_chunks(connection, "US") == []


def test_an_empty_list_empties_the_jurisdiction(
    connection: db.Connection, fake_embedder: Embedder
) -> None:
    db.create_schema(connection)
    chunks = [chunk("a")]
    db.replace_chunks(connection, chunks, vectors(fake_embedder, chunks))

    db.replace_chunks(connection, [], [])

    assert count(connection) == 0


def test_a_failure_keeps_the_old_chunks(connection: db.Connection, fake_embedder: Embedder) -> None:
    db.create_schema(connection)
    old = [chunk("a")]
    db.replace_chunks(connection, old, vectors(fake_embedder, old))
    twice = [chunk("same"), chunk("same")]  # the same path twice: the table refuses it

    with pytest.raises(psycopg.errors.UniqueViolation):
        db.replace_chunks(connection, twice, vectors(fake_embedder, twice))

    connection.rollback()
    assert db.load_chunks(connection) == old


def test_a_different_number_of_vectors_is_refused(connection: db.Connection) -> None:
    db.create_schema(connection)

    with pytest.raises(ValueError, match="1 chunks but 0 vectors"):
        db.replace_chunks(connection, [chunk("a")], [])


def test_a_vector_of_the_wrong_size_is_refused_and_nothing_is_deleted(
    connection: db.Connection, fake_embedder: Embedder
) -> None:
    db.create_schema(connection)
    old = [chunk("a")]
    db.replace_chunks(connection, old, vectors(fake_embedder, old))

    with pytest.raises(ValueError, match=f"needs {DIMENSIONS}"):
        db.replace_chunks(connection, [chunk("b")], [[0.1, 0.2]])

    assert db.load_chunks(connection) == old


def test_the_vector_is_stored_as_given(connection: db.Connection, fake_embedder: Embedder) -> None:
    db.create_schema(connection)
    chunks = [chunk("a", "top rail")]
    (vector,) = vectors(fake_embedder, chunks)
    db.replace_chunks(connection, chunks, [vector])

    row = connection.execute(
        "SELECT embedding <-> %s::vector FROM chunks", (str(vector),)
    ).fetchone()

    assert row is not None
    assert row[0] < 1e-4
