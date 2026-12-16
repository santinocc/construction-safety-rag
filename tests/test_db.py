import psycopg
import pytest

from construction_safety_rag import db
from construction_safety_rag.embeddings import DIMENSIONS, Embedder
from construction_safety_rag.models import Chunk
from construction_safety_rag.vectors import cosine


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


# nearest


def stored(
    connection: db.Connection, embedder: Embedder, texts: list[str], jurisdiction: str = "US"
) -> list[Chunk]:
    db.create_schema(connection)
    chunks = [chunk(f"p{number}", text) for number, text in enumerate(texts)]
    db.replace_chunks(connection, chunks, vectors(embedder, chunks), jurisdiction)
    return chunks


TEXTS = ["top rail height inches", "midrail height", "tomato soup recipe", "top rail strength"]


def test_the_closest_chunks_come_first(connection: db.Connection, fake_embedder: Embedder) -> None:
    chunks = stored(connection, fake_embedder, TEXTS)

    hits = db.nearest(connection, fake_embedder.embed_passages(["top rail height inches"])[0], 3)

    assert [hit.chunk for hit in hits][0] == chunks[0]
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)
    assert chunks[2] not in [hit.chunk for hit in hits]


def test_the_score_is_the_cosine_similarity(
    connection: db.Connection, fake_embedder: Embedder
) -> None:
    stored(connection, fake_embedder, TEXTS)
    question = fake_embedder.embed_query("top rail height")
    texts = vectors(fake_embedder, [chunk("x", text) for text in TEXTS])

    hits = db.nearest(connection, question, 4)

    for hit in hits:
        expected = cosine(question, texts[int(hit.chunk.path[1:])])
        assert hit.score == pytest.approx(expected, abs=1e-5)


def test_at_most_k_hits_come_back(connection: db.Connection, fake_embedder: Embedder) -> None:
    stored(connection, fake_embedder, TEXTS)
    question = fake_embedder.embed_query("top rail")

    assert len(db.nearest(connection, question, 2)) == 2
    assert len(db.nearest(connection, question, 1)) == 1
    assert len(db.nearest(connection, question, 10)) == 4
    assert db.nearest(connection, question, 0) == []


def test_an_empty_table_gives_no_hits(connection: db.Connection, fake_embedder: Embedder) -> None:
    db.create_schema(connection)

    assert db.nearest(connection, fake_embedder.embed_query("top rail")) == []


def test_only_the_named_jurisdiction_is_searched(
    connection: db.Connection, fake_embedder: Embedder
) -> None:
    stored(connection, fake_embedder, ["top rail height"], "US")
    japan = [chunk("jp", "top rail height")]
    db.replace_chunks(connection, japan, vectors(fake_embedder, japan), "JP")
    question = fake_embedder.embed_query("top rail height")

    assert [hit.chunk.path for hit in db.nearest(connection, question, 5, "US")] == ["p0"]
    assert [hit.chunk.path for hit in db.nearest(connection, question, 5, "JP")] == ["jp"]
    assert db.nearest(connection, question, 5, "XX") == []


def test_the_default_jurisdiction_is_the_us(
    connection: db.Connection, fake_embedder: Embedder
) -> None:
    stored(connection, fake_embedder, ["top rail height"], "JP")

    assert db.nearest(connection, fake_embedder.embed_query("top rail height")) == []


def test_a_hit_carries_the_whole_chunk(connection: db.Connection, fake_embedder: Embedder) -> None:
    chunks = [chunk("1926.502(b)(1)", "top rail", subpart="X")]
    db.create_schema(connection)
    db.replace_chunks(connection, chunks, vectors(fake_embedder, chunks))

    (hit,) = db.nearest(connection, fake_embedder.embed_query("top rail"), 1)

    assert hit.chunk == chunks[0]
    assert isinstance(hit.score, float)


def test_the_ranking_is_by_direction_not_by_length_or_distance(connection: db.Connection) -> None:
    """The question points along the first axis. Three vectors of very different lengths:

    D points almost the same way (cosine 0.99) but is far away; C is near but points more
    sideways (0.89); A is the longest and points the most sideways (0.64). Ordering by
    straight-line distance would give C, D, A and by inner product D, A, C.
    """

    def padded(*numbers: float) -> list[float]:
        return [*numbers] + [0.0] * (DIMENSIONS - len(numbers))

    db.create_schema(connection)
    chunks = [chunk("A"), chunk("C"), chunk("D")]
    vectors_by_hand = [padded(10, 12), padded(1, 0.5), padded(10, 1)]
    db.replace_chunks(connection, chunks, vectors_by_hand)

    hits = db.nearest(connection, padded(1, 0), 3)

    assert [hit.chunk.path for hit in hits] == ["D", "C", "A"]


# one table for each embedding model

SMALL_TABLE = "chunks_small"
SMALL_DIMENSIONS = 3


def test_a_model_with_other_vectors_has_a_table_of_its_own(connection: db.Connection) -> None:
    db.create_schema(connection)
    db.create_schema(connection, table=SMALL_TABLE, dimensions=SMALL_DIMENSIONS)

    db.replace_chunks(
        connection, [chunk("a")], [[1.0, 0.0, 0.0]], table=SMALL_TABLE, dimensions=SMALL_DIMENSIONS
    )

    assert [c.path for c in db.load_chunks(connection, table=SMALL_TABLE)] == ["a"]
    assert db.load_chunks(connection) == []


def test_each_table_checks_the_size_of_its_own_vectors(connection: db.Connection) -> None:
    db.create_schema(connection, table=SMALL_TABLE, dimensions=SMALL_DIMENSIONS)

    with pytest.raises(ValueError, match="needs 3"):
        db.replace_chunks(
            connection,
            [chunk("a")],
            [[0.1] * DIMENSIONS],
            table=SMALL_TABLE,
            dimensions=SMALL_DIMENSIONS,
        )


def test_the_nearest_chunks_come_from_the_table_that_is_asked(connection: db.Connection) -> None:
    db.create_schema(connection, table=SMALL_TABLE, dimensions=SMALL_DIMENSIONS)
    both = [chunk("x"), chunk("y")]
    db.replace_chunks(
        connection,
        both,
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        table=SMALL_TABLE,
        dimensions=SMALL_DIMENSIONS,
    )

    hits = db.nearest(connection, [0.0, 1.0, 0.0], 1, table=SMALL_TABLE)

    assert [hit.chunk.path for hit in hits] == ["y"]


def test_a_table_name_is_quoted_and_never_run_as_a_statement(connection: db.Connection) -> None:
    db.create_schema(connection)
    odd = "t; DROP TABLE chunks; --"

    db.create_schema(connection, odd, 3)
    db.replace_chunks(connection, [chunk("a")], [[1.0, 0.0, 0.0]], table=odd, dimensions=3)

    assert [c.path for c in db.load_chunks(connection, table=odd)] == ["a"]
    assert count(connection) == 0  # `chunks` is still there, and empty
