import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from construction_safety_rag import cli
from construction_safety_rag.evalanswers import TOKENS_PER_CALL
from construction_safety_rag.llm import GroqClient, LLMError

QUESTIONS = """
[[question]]
id = "top-rail"
text = "How high must the top rail of a guardrail be?"
kind = "answerable"
split = "dev"
expected_sections = ["1926.502(b)(1)"]
key_facts = ["42 inches"]

[[question]]
id = "pizza"
text = "How do I bake a pizza?"
kind = "not_covered"
split = "dev"

[[question]]
id = "planks"
text = "How wide must a scaffold platform be?"
kind = "answerable"
split = "dev"
expected_sections = ["1926.451(b)(1)"]
key_facts = ["18 inches"]

[[question]]
id = "secret"
text = "How long may a worker stay in a trench?"
kind = "not_covered"
split = "test"
"""


class FakeGroq(GroqClient):
    """A Groq that never leaves the machine: it cites the first excerpt it is sent."""

    def __init__(self, fail: bool = False) -> None:
        super().__init__("gsk_fake")
        self.fail = fail
        self.asked = 0

    def complete(self, system: str, user: str, schema: Mapping[str, Any]) -> str:
        self.asked += 1
        self.last_tokens = 1500
        if self.fail:
            raise LLMError("Groq's rate limit is reached")
        label = user.split("[", 1)[1].split("]", 1)[0]
        return json.dumps({"answered": True, "answer": "42 inches", "citations": [label]})


@pytest.fixture
def questions(tmp_path: Path) -> Path:
    file = tmp_path / "questions.toml"
    file.write_text(QUESTIONS, encoding="utf-8")
    return file


def command(tmp_path: Path, questions: Path, *extra: str) -> list[str]:
    return [
        "eval-answers",
        "--file",
        str(questions),
        "--retrieval",
        "bm25",
        "--pause",
        "0",
        "--cache",
        str(tmp_path / "cache"),
        "--runs",
        str(tmp_path / "runs"),
        *extra,
    ]


def test_it_asks_the_dev_questions_and_writes_a_trace(
    tmp_path: Path,
    questions: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeGroq()
    monkeypatch.setattr(cli, "make_groq", lambda model: fake)

    code = cli.main(command(tmp_path, questions))

    out = capsys.readouterr().out
    assert code == 0
    assert "asking 3 dev questions" in out
    assert "top-rail" in out and "pizza" in out and "planks" in out
    assert "secret" not in out
    assert "answers to 3 questions (2 covered, 1 not covered)" in out
    [trace] = list((tmp_path / "runs").glob("*.jsonl"))
    assert len(trace.read_text(encoding="utf-8").splitlines()) == 3


def test_the_test_questions_need_final(
    tmp_path: Path,
    questions: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeGroq()
    monkeypatch.setattr(cli, "make_groq", lambda model: fake)

    code = cli.main(command(tmp_path, questions, "--split", "test"))

    assert code == 1
    assert "--final" in capsys.readouterr().err
    assert fake.asked == 0


def test_limit_asks_only_the_first_questions(
    tmp_path: Path, questions: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeGroq()
    monkeypatch.setattr(cli, "make_groq", lambda model: fake)

    cli.main(command(tmp_path, questions, "--limit", "1"))

    assert fake.asked == 1


def test_only_asks_the_questions_with_these_ids(
    tmp_path: Path, questions: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeGroq()
    monkeypatch.setattr(cli, "make_groq", lambda model: fake)

    cli.main(command(tmp_path, questions, "--only", "planks"))

    assert fake.asked == 1


def test_an_id_that_is_not_in_the_split_is_an_error(
    tmp_path: Path,
    questions: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeGroq()
    monkeypatch.setattr(cli, "make_groq", lambda model: fake)

    code = cli.main(command(tmp_path, questions, "--only", "secret"))

    assert code == 1
    assert "no dev question with the id secret" in capsys.readouterr().err
    assert fake.asked == 0


def test_a_second_run_is_answered_from_the_cache(
    tmp_path: Path,
    questions: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeGroq()
    monkeypatch.setattr(cli, "make_groq", lambda model: fake)
    cli.main(command(tmp_path, questions))
    asked = fake.asked
    capsys.readouterr()

    cli.main(command(tmp_path, questions))

    assert fake.asked == asked
    assert "from the cache 2" in capsys.readouterr().out


def test_the_budget_stops_the_run_and_says_how_to_go_on(
    tmp_path: Path,
    questions: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "make_groq", lambda model: FakeGroq())

    code = cli.main(command(tmp_path, questions, "--max-tokens", str(TOKENS_PER_CALL)))

    out = capsys.readouterr().out
    assert code == 0
    assert "run it again to continue from the cache" in out


def test_a_budget_smaller_than_one_call_is_refused(
    tmp_path: Path,
    questions: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "make_groq", lambda model: FakeGroq())

    code = cli.main(command(tmp_path, questions, "--max-tokens", "10"))

    assert code == 1
    assert "--max-tokens must be at least" in capsys.readouterr().err


def test_an_error_of_the_model_gives_the_report_so_far_and_exit_code_1(
    tmp_path: Path,
    questions: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "make_groq", lambda model: FakeGroq(fail=True))

    code = cli.main(command(tmp_path, questions))

    captured = capsys.readouterr()
    assert code == 1
    assert "the model stopped the run: Groq's rate limit is reached" in captured.err
    assert "trace:" in captured.out


def test_a_missing_key_is_a_clear_error(
    tmp_path: Path,
    questions: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def no_key(model: str | None) -> GroqClient:
        raise LLMError("GROQ_API_KEY is not set")

    monkeypatch.setattr(cli, "make_groq", no_key)

    code = cli.main(command(tmp_path, questions))

    assert code == 1
    assert "GROQ_API_KEY is not set" in capsys.readouterr().err


def test_the_report_of_a_run_can_be_printed_again_from_its_trace(
    tmp_path: Path,
    questions: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "make_groq", lambda model: FakeGroq())
    cli.main(command(tmp_path, questions))
    first = capsys.readouterr().out
    [trace] = list((tmp_path / "runs").glob("*.jsonl"))

    code = cli.main(["eval-report", str(trace), "--file", str(questions)])

    again = capsys.readouterr().out
    assert code == 0
    assert again.strip() in first


def test_the_report_of_a_missing_trace_is_an_error(
    tmp_path: Path, questions: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["eval-report", str(tmp_path / "none.jsonl"), "--file", str(questions)])

    assert code == 1
    assert "cannot report on" in capsys.readouterr().err


def test_the_level_is_written_in_the_trace(
    tmp_path: Path, questions: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "make_groq", lambda model: FakeGroq())

    cli.main(command(tmp_path, questions, "--level", "plain", "--limit", "1"))

    [trace] = list((tmp_path / "runs").glob("*.jsonl"))
    assert json.loads(trace.read_text(encoding="utf-8"))["level"] == "plain"
    assert "-plain-" in trace.name


def test_the_default_level_is_standard(
    tmp_path: Path, questions: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "make_groq", lambda model: FakeGroq())

    cli.main(command(tmp_path, questions, "--limit", "1"))

    [trace] = list((tmp_path / "runs").glob("*.jsonl"))
    assert json.loads(trace.read_text(encoding="utf-8"))["level"] == "standard"


def test_the_levels_do_not_share_cached_answers(
    tmp_path: Path, questions: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeGroq()
    monkeypatch.setattr(cli, "make_groq", lambda model: fake)

    cli.main(command(tmp_path, questions, "--level", "plain", "--limit", "1"))
    cli.main(command(tmp_path, questions, "--level", "standard", "--limit", "1"))
    cli.main(command(tmp_path, questions, "--level", "plain", "--limit", "1"))

    assert fake.asked == 2  # the third run is the first one again, from the cache


def test_the_report_can_compare_the_decisions_with_another_run(
    tmp_path: Path,
    questions: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "make_groq", lambda model: FakeGroq())
    cli.main(command(tmp_path, questions, "--level", "plain"))
    cli.main(command(tmp_path, questions, "--level", "standard"))
    capsys.readouterr()
    plain, standard = sorted((tmp_path / "runs").glob("*.jsonl"), key=lambda path: path.name)

    code = cli.main(
        ["eval-report", str(standard), "--file", str(questions), "--against", str(plain)]
    )

    out = capsys.readouterr().out
    assert code == 0
    assert f"same decision as {plain.name}: 3/3" in out


def test_a_missing_trace_to_compare_with_is_an_error(
    tmp_path: Path,
    questions: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "make_groq", lambda model: FakeGroq())
    cli.main(command(tmp_path, questions))
    capsys.readouterr()
    [trace] = list((tmp_path / "runs").glob("*.jsonl"))

    code = cli.main(
        ["eval-report", str(trace), "--file", str(questions), "--against", str(tmp_path / "x")]
    )

    assert code == 1
    assert "cannot report on" in capsys.readouterr().err
