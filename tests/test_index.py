from collections.abc import Sequence

import pytest

from construction_safety_rag import cli, db
from construction_safety_rag.chunks import passage_text
from construction_safety_rag.embeddings import Embedder, EmbeddingError
from construction_safety_rag.models import Chunk


class BrokenEmbedder:
    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        raise EmbeddingError("the embedding library is not installed")

    def embed_query(self, text: str) -> list[float]:
        raise EmbeddingError("the embedding library is not installed")


def use(monkeypatch: pytest.MonkeyPatch, connection: db.Connection, embedder: Embedder) -> None:
    monkeypatch.setattr(cli, "make_connection", lambda: connection)
    monkeypatch.setattr(cli, "make_embedder", lambda: embedder)


def test_passage_text_is_the_heading_then_the_text() -> None:
    chunk = Chunk(path="a", section_id="s", heading="Guardrails", subpart="M", text="The rail.")

    assert passage_text(chunk) == "Guardrails\nThe rail."


def test_the_index_command_stores_every_chunk(
    monkeypatch: pytest.MonkeyPatch,
    connection: db.Connection,
    fake_embedder: Embedder,
    capsys: pytest.CaptureFixture[str],
) -> None:
    use(monkeypatch, connection, fake_embedder)

    code = cli.main(["index"])

    stored = db.load_chunks(connection)
    assert code == 0
    assert len(stored) > 500
    assert f"stored {len(stored)} US chunks" in capsys.readouterr().out
    assert any(chunk.path == "1926.502(b)(1)" for chunk in stored)


def test_the_embedded_texts_have_the_heading_and_the_text(
    monkeypatch: pytest.MonkeyPatch, connection: db.Connection, fake_embedder: Embedder
) -> None:
    use(monkeypatch, connection, fake_embedder)

    cli.main(["index"])

    (texts,) = fake_embedder.passage_calls  # type: ignore[attr-defined]
    stored = db.load_chunks(connection)
    assert texts == [passage_text(chunk) for chunk in stored]


def test_indexing_twice_gives_the_same_chunks(
    monkeypatch: pytest.MonkeyPatch, connection: db.Connection, fake_embedder: Embedder
) -> None:
    use(monkeypatch, connection, fake_embedder)
    cli.main(["index"])
    first = db.load_chunks(connection)

    code = cli.main(["index"])

    assert code == 0
    assert db.load_chunks(connection) == first


def test_a_database_that_is_down_is_an_error_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, fake_embedder: Embedder, capsys: pytest.CaptureFixture[str]
) -> None:
    def down() -> db.Connection:
        raise db.DatabaseError("could not reach the database: start it")

    monkeypatch.setattr(cli, "make_connection", down)
    monkeypatch.setattr(cli, "make_embedder", lambda: fake_embedder)

    code = cli.main(["index"])

    out = capsys.readouterr()
    assert code == 1
    assert out.err == "error: could not reach the database: start it\n"
    assert out.out == ""


def test_a_missing_embedding_library_is_an_error_and_stores_nothing(
    monkeypatch: pytest.MonkeyPatch, connection: db.Connection, capsys: pytest.CaptureFixture[str]
) -> None:
    use(monkeypatch, connection, BrokenEmbedder())

    code = cli.main(["index"])

    assert code == 1
    assert "error: the embedding library is not installed" in capsys.readouterr().err
    db.create_schema(connection)
    assert db.load_chunks(connection) == []


class WideEmbedder:
    """A fake with the 768 numbers of the bigger model."""

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * 767 for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0] + [0.0] * 767


def test_another_model_fills_its_own_table_and_leaves_the_first_alone(
    monkeypatch: pytest.MonkeyPatch,
    connection: db.Connection,
    capsys: pytest.CaptureFixture[str],
) -> None:
    use(monkeypatch, connection, WideEmbedder())
    monkeypatch.setenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-base")

    code = cli.main(["index"])

    assert code == 0
    assert len(db.load_chunks(connection, table="chunks_e5_base")) > 500
    assert "chunks_e5_base" in capsys.readouterr().out
    db.create_schema(connection)
    assert db.load_chunks(connection) == []


def test_an_unknown_model_is_an_error_before_anything_is_stored(
    monkeypatch: pytest.MonkeyPatch,
    connection: db.Connection,
    fake_embedder: Embedder,
    capsys: pytest.CaptureFixture[str],
) -> None:
    use(monkeypatch, connection, fake_embedder)
    monkeypatch.setenv("EMBEDDING_MODEL", "nope")

    code = cli.main(["index"])

    assert code == 1
    assert "unknown embedding model" in capsys.readouterr().err


def test_the_japanese_rules_are_stored_beside_the_us_ones_without_touching_them(
    monkeypatch: pytest.MonkeyPatch,
    connection: db.Connection,
    fake_embedder: Embedder,
    capsys: pytest.CaptureFixture[str],
) -> None:
    use(monkeypatch, connection, fake_embedder)
    cli.main(["index"])
    us_before = db.load_chunks(connection)

    code = cli.main(["index", "--jurisdiction", "jp"])

    japanese = db.load_chunks(connection, jurisdiction="JP")
    assert code == 0
    assert len(japanese) == 124
    assert japanese[0].path == "第355条"
    assert "stored 124 JP chunks" in capsys.readouterr().out
    assert db.load_chunks(connection) == us_before
