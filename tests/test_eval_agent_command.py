import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from construction_safety_rag import cli
from construction_safety_rag.llm import ChatReply, LLMError, ToolCall

CASES = """
[[case]]
id = "top-rail"
split = "dev"
notes = "one turn"

[[case.turn]]
text = "How high must the top rail of a guardrail be?"
kind = "answerable"
expected_sections = ["1926.502(b)(1)"]
key_facts = ["42 inches"]
must_use = ["search_rules"]

[[case]]
id = "pizza"
split = "dev"

[[case.turn]]
text = "How do I bake a pizza?"
kind = "not_covered"
must_use = ["search_rules"]

[[case]]
id = "secret"
split = "test"

[[case.turn]]
text = "How long may a worker stay in a trench?"
kind = "not_covered"
"""


def search(id: str = "s1") -> ToolCall:
    return ToolCall(id, "search_rules", json.dumps({"query": "top rail height"}))


def final(text: str, citations: list[str], answered: bool = True) -> ToolCall:
    arguments = {"answered": answered, "answer": text, "citations": citations}
    return ToolCall("a1", "answer", json.dumps(arguments))


class FakeGroq:
    """Plays a script of replies, one for each model call."""

    model = "fake/model"
    last_tokens = 10

    def __init__(self, *replies: ChatReply | Exception) -> None:
        self.replies = list(replies)
        self.asked = 0

    def chat(
        self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]]
    ) -> ChatReply:
        self.asked += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def cases(tmp_path: Path) -> Path:
    file = tmp_path / "cases.toml"
    file.write_text(CASES, encoding="utf-8")
    return file


def command(tmp_path: Path, cases: Path, *extra: str) -> list[str]:
    return [
        "eval-agent",
        "--file",
        str(cases),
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


def script() -> FakeGroq:
    return FakeGroq(
        ChatReply("", (search(),)),
        ChatReply("", (final("The top rail is 42 inches.", ["1926.502(b)(1)"]),)),
        ChatReply("", (search(),)),
        ChatReply("", (final("The text does not cover it.", [], answered=False),)),
    )


def test_it_runs_the_dev_cases_and_reports_them(
    tmp_path: Path,
    cases: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = script()
    monkeypatch.setattr(cli, "make_groq", lambda model: fake)

    code = cli.main(command(tmp_path, cases))

    out = capsys.readouterr().out
    assert code == 0
    assert "running 2 dev cases (2 turns)" in out
    assert "top-rail#1" in out
    assert "pizza#1" in out
    assert "agent run: 2 turns in 2 cases" in out
    assert fake.asked == 4
    assert len(list((tmp_path / "runs").glob("*.jsonl"))) == 1


def test_the_test_cases_need_final(
    tmp_path: Path,
    cases: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeGroq()
    monkeypatch.setattr(cli, "make_groq", lambda model: fake)

    code = cli.main(command(tmp_path, cases, "--split", "test"))

    assert code == 1
    assert "--final" in capsys.readouterr().err
    assert fake.asked == 0


def test_only_runs_the_cases_with_these_ids(
    tmp_path: Path, cases: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeGroq(
        ChatReply("", (search(),)),
        ChatReply("", (final("The top rail is 42 inches.", ["1926.502(b)(1)"]),)),
    )
    monkeypatch.setattr(cli, "make_groq", lambda model: fake)

    code = cli.main(command(tmp_path, cases, "--only", "top-rail"))

    assert code == 0
    assert fake.asked == 2


def test_an_id_that_is_not_in_the_split_is_an_error(
    tmp_path: Path,
    cases: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeGroq()
    monkeypatch.setattr(cli, "make_groq", lambda model: fake)

    code = cli.main(command(tmp_path, cases, "--only", "secret"))

    assert code == 1
    assert "no dev case with the id secret" in capsys.readouterr().err


def test_a_case_that_names_a_section_that_does_not_exist_is_a_problem(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    file = tmp_path / "cases.toml"
    file.write_text(CASES.replace("1926.502(b)(1)", "1926.999(z)"), encoding="utf-8")
    fake = FakeGroq()
    monkeypatch.setattr(cli, "make_groq", lambda model: fake)

    code = cli.main(command(tmp_path, file))

    assert code == 1
    assert "problem: top-rail#1" in capsys.readouterr().err
    assert fake.asked == 0


def test_a_second_run_is_answered_from_the_cache(
    tmp_path: Path, cases: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = script()
    monkeypatch.setattr(cli, "make_groq", lambda model: fake)
    cli.main(command(tmp_path, cases))

    cli.main(command(tmp_path, cases))

    assert fake.asked == 4


def test_a_model_failure_stops_the_run_with_a_message_and_keeps_the_report(
    tmp_path: Path,
    cases: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeGroq(
        ChatReply("", (search(),)),
        ChatReply("", (final("The top rail is 42 inches.", ["1926.502(b)(1)"]),)),
        LLMError("Groq's rate limit is reached"),
    )
    monkeypatch.setattr(cli, "make_groq", lambda model: fake)

    code = cli.main(command(tmp_path, cases))

    out = capsys.readouterr()
    assert code == 1
    assert "the model stopped the run: Groq's rate limit is reached" in out.err
    assert "agent run: 1 turns in 1 cases" in out.out


def test_a_budget_that_is_too_small_is_an_error(
    tmp_path: Path, cases: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(command(tmp_path, cases, "--max-tokens", "10"))

    assert code == 1
    assert "--max-tokens must be at least" in capsys.readouterr().err


def test_compare_asks_the_same_turns_with_the_plain_pipeline(
    tmp_path: Path,
    cases: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = script()

    def complete(system: str, user: str, schema: Mapping[str, Any]) -> str:
        fake.asked += 1
        label = user.split("[", 1)[1].split("]", 1)[0]
        return json.dumps({"answered": True, "answer": "42 inches", "citations": [label]})

    fake.complete = complete  # type: ignore[attr-defined]
    monkeypatch.setattr(cli, "make_groq", lambda model: fake)

    code = cli.main(command(tmp_path, cases, "--compare"))

    out = capsys.readouterr().out
    assert code == 0
    assert "agent and plain ask on the same 2 turns:" in out
    assert "decision right: agent" in out
    assert out.index("agent run: 2 turns") < out.index("agent and plain ask")


def test_without_compare_the_plain_pipeline_is_not_asked(
    tmp_path: Path,
    cases: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "make_groq", lambda model: script())

    cli.main(command(tmp_path, cases))

    assert "plain ask" not in capsys.readouterr().out


def test_the_report_of_a_run_can_be_printed_again_from_its_trace(
    tmp_path: Path,
    cases: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "make_groq", lambda model: script())
    cli.main(command(tmp_path, cases))
    trace = next((tmp_path / "runs").glob("*.jsonl"))
    capsys.readouterr()

    code = cli.main(["eval-agent-report", str(trace), "--file", str(cases)])

    out = capsys.readouterr().out
    assert code == 0
    assert "top-rail#1" in out
    assert "agent run: 2 turns in 2 cases" in out


def test_a_report_of_a_trace_that_is_not_there_is_an_error(
    tmp_path: Path, cases: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["eval-agent-report", str(tmp_path / "nope.jsonl"), "--file", str(cases)])

    assert code == 1
    assert "cannot report" in capsys.readouterr().err
