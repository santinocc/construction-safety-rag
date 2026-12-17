import json
import re
from collections.abc import Mapping
from typing import Any

import pytest

from construction_safety_rag import cli, db
from construction_safety_rag.answer import LEVELS, NOT_COVERED, TOP_K
from construction_safety_rag.bm25 import Index
from construction_safety_rag.embeddings import Embedder, EmbeddingError
from construction_safety_rag.llm import LLM, LLMError
from construction_safety_rag.retrieval import hybrid_search, vector_search

QUESTION = "How high must the top rail of a guardrail be?"


class FakeLLM:
    def __init__(self, raw: str = "", error: Exception | None = None) -> None:
        self.raw = raw
        self.error = error
        self.users: list[str] = []
        self.systems: list[str] = []

    def complete(self, system: str, user: str, schema: Mapping[str, Any]) -> str:
        self.users.append(user)
        self.systems.append(system)
        if self.error:
            raise self.error
        return self.raw


def reply(
    answer: str = "The top rail is 42 inches, plus or minus 3.",
    citations: list[str] | None = None,
    answered: bool = True,
) -> str:
    return json.dumps({"answered": answered, "answer": answer, "citations": citations or []})


def use(monkeypatch: pytest.MonkeyPatch, llm: LLM) -> None:
    monkeypatch.setattr(cli, "make_llm", lambda: llm)


def test_the_answer_and_its_sources_are_printed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use(monkeypatch, FakeLLM(reply(citations=["1926.502(b)(1)"])))

    code = cli.main(["ask", "--retrieval", "bm25", QUESTION])

    out = capsys.readouterr()
    assert code == 0
    assert out.out.startswith("The top rail is 42 inches")
    assert "Sources:\n  1926.502(b)(1)" in out.out
    assert "not legal or safety advice" in out.out
    assert out.err == ""


def test_a_question_the_text_does_not_cover_gets_no_model_call(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    llm = FakeLLM(reply())
    use(monkeypatch, llm)

    code = cli.main(["ask", "--retrieval", "bm25", "pizza recipe"])

    out = capsys.readouterr().out
    assert code == 0
    assert NOT_COVERED in out
    assert "Sources" not in out
    assert "not legal or safety advice" not in out
    assert llm.users == []


def test_a_refusal_by_the_model_is_printed_without_sources(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use(monkeypatch, FakeLLM(reply("The excerpts do not say.", answered=False)))

    code = cli.main(["ask", "--retrieval", "bm25", QUESTION])

    out = capsys.readouterr().out
    assert code == 0
    assert out.startswith("The excerpts do not say.")
    assert "Sources" not in out


def test_an_answer_with_problems_warns_and_exits_with_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use(monkeypatch, FakeLLM(reply(citations=["1926.999(z)"])))

    code = cli.main(["ask", "--retrieval", "bm25", QUESTION])

    out = capsys.readouterr()
    assert code == 2
    assert "warning: it cites sections that were not in the text sent: 1926.999(z)" in out.err
    assert "The top rail is 42 inches" in out.out


def test_top_k_sets_how_many_sections_are_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = FakeLLM(reply(citations=["1926.502(b)(2)"]))
    use(monkeypatch, llm)

    cli.main(["ask", "--retrieval", "bm25", QUESTION, "--top-k", "2"])

    assert len(re.findall(r"^\[1926", llm.users[0], re.MULTILINE)) == 2


def test_a_model_error_is_shown_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use(monkeypatch, FakeLLM(error=LLMError("Groq refused the key (401): it may be expired")))

    code = cli.main(["ask", "--retrieval", "bm25", QUESTION])

    out = capsys.readouterr()
    assert code == 1
    assert out.err == "error: Groq refused the key (401): it may be expired\n"
    assert out.out == ""


def test_an_answer_that_is_not_json_is_shown_as_an_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use(monkeypatch, FakeLLM("sorry, I cannot"))

    code = cli.main(["ask", "--retrieval", "bm25", QUESTION])

    assert code == 1
    assert "error: the model's answer is not JSON" in capsys.readouterr().err


def test_a_missing_key_says_where_to_put_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pytest.TempPathFactory,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(str(tmp_path))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    code = cli.main(["ask", QUESTION])

    assert code == 1
    assert "GROQ_API_KEY is not set" in capsys.readouterr().err


# the ways of searching: bm25, vector, hybrid


def indexed(monkeypatch: pytest.MonkeyPatch, connection: db.Connection, embedder: Embedder) -> None:
    """Fills the test database through the real `csrag index`, and points `ask` at it."""
    monkeypatch.setattr(cli, "make_connection", lambda: connection)
    monkeypatch.setattr(cli, "make_embedder", lambda: embedder)
    assert cli.main(["index"]) == 0


def sent_paths(llm: FakeLLM) -> list[str]:
    """The labels of the excerpts the model was sent, in order."""
    return re.findall(r"^\[(.+?)\] ", llm.users[0], re.MULTILINE)


def test_hybrid_is_the_default_and_sends_the_hybrid_hits(
    monkeypatch: pytest.MonkeyPatch, connection: db.Connection, fake_embedder: Embedder
) -> None:
    indexed(monkeypatch, connection, fake_embedder)
    index = Index(db.load_chunks(connection))
    expected = [h.chunk.path for h in hybrid_search(QUESTION, index, connection, fake_embedder)]
    llm = FakeLLM(reply(citations=expected[:1]))
    use(monkeypatch, llm)

    code = cli.main(["ask", QUESTION])

    assert code == 0
    assert sent_paths(llm) == expected
    assert len(expected) == TOP_K


def test_vector_sends_the_nearest_chunks(
    monkeypatch: pytest.MonkeyPatch, connection: db.Connection, fake_embedder: Embedder
) -> None:
    indexed(monkeypatch, connection, fake_embedder)
    expected = [h.chunk.path for h in vector_search(QUESTION, connection, fake_embedder)]
    llm = FakeLLM(reply(citations=expected[:1]))
    use(monkeypatch, llm)

    code = cli.main(["ask", "--retrieval", "vector", QUESTION])

    assert code == 0
    assert sent_paths(llm) == expected


def test_top_k_applies_to_hybrid_too(
    monkeypatch: pytest.MonkeyPatch, connection: db.Connection, fake_embedder: Embedder
) -> None:
    indexed(monkeypatch, connection, fake_embedder)
    llm = FakeLLM(reply())
    use(monkeypatch, llm)

    cli.main(["ask", QUESTION, "--top-k", "2"])

    assert len(sent_paths(llm)) == 2


def test_bm25_does_not_need_the_database(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_database() -> db.Connection:
        raise AssertionError("bm25 must not open the database")

    monkeypatch.setattr(cli, "make_connection", no_database)
    use(monkeypatch, FakeLLM(reply(citations=["1926.502(b)(1)"])))

    assert cli.main(["ask", "--retrieval", "bm25", QUESTION]) == 0


def test_a_question_the_text_does_not_cover_is_refused_in_every_mode(
    monkeypatch: pytest.MonkeyPatch,
    connection: db.Connection,
    fake_embedder: Embedder,
    capsys: pytest.CaptureFixture[str],
) -> None:
    indexed(monkeypatch, connection, fake_embedder)
    llm = FakeLLM(reply())
    use(monkeypatch, llm)

    for mode in ("bm25", "vector", "hybrid"):
        assert cli.main(["ask", "--retrieval", mode, "pizza recipe"]) == 0

    assert capsys.readouterr().out.count(NOT_COVERED) == 3
    assert llm.users == []


def test_an_empty_database_says_to_run_index(
    monkeypatch: pytest.MonkeyPatch, connection: db.Connection, capsys: pytest.CaptureFixture[str]
) -> None:
    db.create_schema(connection)
    monkeypatch.setattr(cli, "make_connection", lambda: connection)
    llm = FakeLLM(reply())
    use(monkeypatch, llm)

    code = cli.main(["ask", QUESTION])

    assert code == 1
    assert "run `uv run csrag index`" in capsys.readouterr().err
    assert llm.users == []


def test_a_database_that_is_down_is_an_error_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def down() -> db.Connection:
        raise db.DatabaseError("could not reach the database: start it")

    monkeypatch.setattr(cli, "make_connection", down)
    use(monkeypatch, FakeLLM(reply()))

    code = cli.main(["ask", QUESTION])

    out = capsys.readouterr()
    assert code == 1
    assert out.err == "error: could not reach the database: start it\n"
    assert out.out == ""


def test_a_missing_embedding_library_is_an_error_in_vector_mode(
    monkeypatch: pytest.MonkeyPatch,
    connection: db.Connection,
    fake_embedder: Embedder,
    capsys: pytest.CaptureFixture[str],
) -> None:
    indexed(monkeypatch, connection, fake_embedder)

    class Broken:
        def embed_passages(self, texts: list[str]) -> list[list[float]]:
            raise EmbeddingError("the embedding library is not installed")

        def embed_query(self, text: str) -> list[float]:
            raise EmbeddingError("the embedding library is not installed")

    monkeypatch.setattr(cli, "make_embedder", lambda: Broken())
    use(monkeypatch, FakeLLM(reply()))

    code = cli.main(["ask", "--retrieval", "vector", QUESTION])

    assert code == 1
    assert "error: the embedding library is not installed" in capsys.readouterr().err


def test_the_level_changes_how_the_model_is_asked_to_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = FakeLLM(reply(citations=["1926.502(b)(1)"]))
    use(monkeypatch, llm)

    cli.main(["ask", "--retrieval", "bm25", "--level", "expert", QUESTION])

    assert LEVELS["expert"] in llm.systems[0]


def test_the_default_level_is_standard(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = FakeLLM(reply(citations=["1926.502(b)(1)"]))
    use(monkeypatch, llm)

    cli.main(["ask", "--retrieval", "bm25", QUESTION])

    assert LEVELS["standard"] in llm.systems[0]


def test_a_level_that_does_not_exist_is_refused_by_the_command_line() -> None:
    with pytest.raises(SystemExit) as stop:
        cli.main(["ask", "--level", "loud", QUESTION])

    assert stop.value.code == 2
