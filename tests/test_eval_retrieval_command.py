from collections.abc import Sequence
from pathlib import Path

import pytest

from construction_safety_rag import cli, db
from construction_safety_rag.embeddings import Embedder

QUESTIONS = """
[[question]]
id = "top-rail"
text = "How high must the top rail of a guardrail be?"
kind = "answerable"
split = "dev"
expected_sections = ["1926.502(b)(1)"]
key_facts = ["42 inches"]

[[question]]
id = "trench-exit"
text = "How close does a way out have to be for workers in a deep trench?"
kind = "answerable"
split = "dev"
expected_sections = ["1926.651(c)(2)"]
key_facts = ["25 feet"]

[[question]]
id = "heights"
text = "At what height does fall protection start?"
kind = "ambiguous"
split = "dev"
expected_sections = ["1926.501(b)(1)", "1926.451(g)(1)"]
key_facts = ["6 feet", "10 feet"]

[[question]]
id = "pizza"
text = "How do I bake a pizza?"
kind = "not_covered"
split = "dev"

[[question]]
id = "secret"
text = "What is the maximum height of a portable ladder?"
kind = "not_covered"
split = "test"
"""


@pytest.fixture
def questions(tmp_path: Path) -> Path:
    path = tmp_path / "questions.toml"
    path.write_text(QUESTIONS, encoding="utf-8")
    return path


def test_the_command_measures_the_dev_questions_by_words_without_a_database(
    questions: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["eval-retrieval", "--file", str(questions), "--modes", "bm25"])

    out = capsys.readouterr().out
    assert code == 0
    assert "retrieval on the dev questions: 2 answerable, 1 ambiguous, 1 not covered" in out
    assert "top-rail" in out
    assert "heights" in out
    assert "trench-exit" in out
    assert "pizza" not in out.split("the gate")[0]
    assert "hit@4" in out
    assert "MRR" in out
    assert "the gate refuses a question whose best BM25 score is under 7.0" in out
    assert "answerable (3): scores from" in out
    assert "not covered (1): scores from" in out


def test_the_test_questions_need_the_final_flag(
    questions: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["eval-retrieval", "--file", str(questions), "--split", "test"])

    captured = capsys.readouterr()
    assert code == 1
    assert "read once" in captured.err
    assert "--final" in captured.err
    assert captured.out == ""


def test_the_test_questions_can_be_read_with_the_final_flag(
    questions: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(
        [
            "eval-retrieval",
            "--file",
            str(questions),
            "--split",
            "test",
            "--final",
            "--modes",
            "bm25",
        ]
    )

    assert code == 0
    assert (
        "retrieval on the test questions: 0 answerable, 0 ambiguous, 1 not covered"
        in capsys.readouterr().out
    )


def test_a_missing_file_is_an_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(["eval-retrieval", "--file", str(tmp_path / "nope.toml"), "--modes", "bm25"])

    assert code == 1
    assert "file not found" in capsys.readouterr().err


def test_depth_is_asked_of_every_search(
    questions: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli.main(["eval-retrieval", "--file", str(questions), "--modes", "bm25", "--depth", "3"])

    out = capsys.readouterr().out
    assert "each search returns 3 chunks" in out
    assert "hit@3" in out
    assert ">3" in out  # the trench question ranks 13th by words


class LongestFirst:
    """A fake reranker: the longer the passage, the better the score."""

    def score(self, question: str, passages: Sequence[str]) -> list[float]:
        return [float(len(passage)) for passage in passages]


def test_all_four_modes_run_on_the_database(
    monkeypatch: pytest.MonkeyPatch,
    questions: Path,
    connection: db.Connection,
    fake_embedder: Embedder,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "make_connection", lambda: connection)
    monkeypatch.setattr(cli, "make_embedder", lambda: fake_embedder)
    monkeypatch.setattr(cli, "make_reranker", lambda: LongestFirst())
    cli.main(["index"])
    capsys.readouterr()

    code = cli.main(["eval-retrieval", "--file", str(questions)])

    out = capsys.readouterr().out
    assert code == 0
    assert out.splitlines()[2].split() == ["question", "bm25", "vector", "hybrid", "rerank"]
    summary = [line.split()[0] for line in out.splitlines() if "hit@1" in line]
    assert summary == ["bm25", "vector", "hybrid", "rerank"]


def test_without_chunks_in_the_database_it_says_to_index_first(
    monkeypatch: pytest.MonkeyPatch,
    questions: Path,
    connection: db.Connection,
    fake_embedder: Embedder,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "make_connection", lambda: connection)
    monkeypatch.setattr(cli, "make_embedder", lambda: fake_embedder)
    db.create_schema(connection)

    code = cli.main(["eval-retrieval", "--file", str(questions), "--modes", "vector"])

    assert code == 1
    assert "run `uv run csrag index` first" in capsys.readouterr().err


def test_a_database_that_is_down_is_an_error(
    monkeypatch: pytest.MonkeyPatch, questions: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def down() -> db.Connection:
        raise db.DatabaseError("the database is not running")

    monkeypatch.setattr(cli, "make_connection", down)

    code = cli.main(["eval-retrieval", "--file", str(questions), "--modes", "hybrid"])

    assert code == 1
    assert "error: the database is not running" in capsys.readouterr().err
