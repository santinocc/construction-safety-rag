import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from construction_safety_rag import cli
from construction_safety_rag.llm import ChatReply, LLMError, ToolCall

QUESTION = "How high must the top rail of a guardrail be?"


def search(id: str = "s1") -> ToolCall:
    return ToolCall(id, "search_rules", json.dumps({"query": "top rail height"}))


def final(text: str, citations: list[str], answered: bool = True, id: str = "a1") -> ToolCall:
    arguments = {"answered": answered, "answer": text, "citations": citations}
    return ToolCall(id, "answer", json.dumps(arguments))


class FakeGroq:
    """Plays a script of replies, one for each model call, and remembers the conversations."""

    model = "fake/model"
    last_tokens = 10

    def __init__(self, *replies: ChatReply | Exception) -> None:
        self.replies = list(replies)
        self.seen: list[list[dict[str, Any]]] = []

    def chat(
        self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]]
    ) -> ChatReply:
        self.seen.append([dict(message) for message in messages])
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def command(tmp_path: Path, *extra: str) -> list[str]:
    return ["agent", "--retrieval", "bm25", "--cache", str(tmp_path / "cache"), *extra]


def use(monkeypatch: pytest.MonkeyPatch, fake: FakeGroq) -> None:
    monkeypatch.setattr(cli, "make_groq", lambda model: fake)


def test_the_agent_answers_a_question_and_shows_the_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeGroq(
        ChatReply("", (search(),)),
        ChatReply("", (final("The top rail is 42 inches.", ["1926.502(b)(1)"]),)),
    )
    use(monkeypatch, fake)

    code = cli.main([*command(tmp_path), QUESTION])

    out = capsys.readouterr()
    assert code == 0
    assert out.out.startswith("The top rail is 42 inches.")
    assert "Sources:\n  1926.502(b)(1)" in out.out
    assert "not legal or safety advice" in out.out
    assert out.err == ""


def test_verbose_says_how_many_calls_and_which_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeGroq(
        ChatReply("", (search(),)), ChatReply("", (final("42 inches.", ["1926.502(b)(1)"]),))
    )
    use(monkeypatch, fake)

    cli.main([*command(tmp_path, "--verbose"), QUESTION])

    assert "[2 model calls: search_rules, answer]" in capsys.readouterr().err


def test_a_citation_the_tools_never_showed_is_a_warning_and_exit_code_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use(monkeypatch, FakeGroq(ChatReply("", (final("42 inches.", ["1926.502(b)(1)"]),))))

    code = cli.main([*command(tmp_path), QUESTION])

    assert code == 2
    assert "warning: it cites sections that the tools did not show" in capsys.readouterr().err


def test_typed_questions_are_answered_with_the_memory_of_the_earlier_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeGroq(
        ChatReply("", (final("42 inches.", []),)),
        ChatReply("", (final("21 inches.", []),)),
    )
    use(monkeypatch, fake)
    typed = iter(["How high is the top rail?", "And the midrail?"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(typed, ""))

    code = cli.main(command(tmp_path))

    assert code == 2  # an answer without sources has a problem
    second = [message["content"] for message in fake.seen[1]][1:]
    assert second == ["How high is the top rail?", "42 inches.", "And the midrail?"]


def test_a_memory_of_zero_forgets_the_earlier_questions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeGroq(ChatReply("", (final("a", []),)), ChatReply("", (final("b", []),)))
    use(monkeypatch, fake)
    typed = iter(["one", "two"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(typed, ""))

    cli.main(command(tmp_path, "--memory", "0"))

    assert [message["content"] for message in fake.seen[1]][1:] == ["two"]


def test_the_end_of_the_input_ends_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use(monkeypatch, FakeGroq())

    def end(prompt: str = "") -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", end)

    assert cli.main(command(tmp_path)) == 0


def test_a_model_error_is_shown_without_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use(monkeypatch, FakeGroq(LLMError("Groq's rate limit is reached")))

    code = cli.main([*command(tmp_path), QUESTION])

    assert code == 1
    assert "error: Groq's rate limit is reached" in capsys.readouterr().err


def test_a_missing_key_is_an_error_before_any_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def no_key(model: str | None) -> FakeGroq:
        raise LLMError("GROQ_API_KEY is not set")

    monkeypatch.setattr(cli, "make_groq", no_key)

    assert cli.main([*command(tmp_path), QUESTION]) == 1
    assert "GROQ_API_KEY is not set" in capsys.readouterr().err


def test_a_question_for_the_user_is_shown_and_the_reply_is_understood_in_the_next_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ask = ToolCall("q1", "ask_user", json.dumps({"question": "At an edge or on a scaffold?"}))
    fake = FakeGroq(
        ChatReply("", (ask,)),
        ChatReply("", (final("10 feet.", []),)),
    )
    use(monkeypatch, fake)
    typed = iter(["At what height do I need fall protection?", "On a scaffold"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(typed, ""))

    cli.main(command(tmp_path))

    out = capsys.readouterr().out
    assert out.startswith("? At an edge or on a scaffold?\n")
    second = [message["content"] for message in fake.seen[1]][1:]
    assert second == [
        "At what height do I need fall protection?",
        "At an edge or on a scaffold?",
        "On a scaffold",
    ]
    assert "Educational only" not in out.split("10 feet.")[0]


def test_an_ask_is_not_a_problem_and_exits_with_0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ask = ToolCall("q1", "ask_user", json.dumps({"question": "Which case?"}))
    use(monkeypatch, FakeGroq(ChatReply("", (ask,))))

    code = cli.main([*command(tmp_path), QUESTION])

    assert code == 0
    assert capsys.readouterr().err == ""
