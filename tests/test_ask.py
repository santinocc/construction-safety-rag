import json
import re
from collections.abc import Mapping
from typing import Any

import pytest

from construction_safety_rag import cli
from construction_safety_rag.answer import NOT_COVERED
from construction_safety_rag.llm import LLM, LLMError

QUESTION = "How high must the top rail of a guardrail be?"


class FakeLLM:
    def __init__(self, raw: str = "", error: Exception | None = None) -> None:
        self.raw = raw
        self.error = error
        self.users: list[str] = []

    def complete(self, system: str, user: str, schema: Mapping[str, Any]) -> str:
        self.users.append(user)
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

    code = cli.main(["ask", QUESTION])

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

    code = cli.main(["ask", "pizza recipe"])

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

    code = cli.main(["ask", QUESTION])

    out = capsys.readouterr().out
    assert code == 0
    assert out.startswith("The excerpts do not say.")
    assert "Sources" not in out


def test_an_answer_with_problems_warns_and_exits_with_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use(monkeypatch, FakeLLM(reply(citations=["1926.999(z)"])))

    code = cli.main(["ask", QUESTION])

    out = capsys.readouterr()
    assert code == 2
    assert "warning: it cites sections that were not in the text sent: 1926.999(z)" in out.err
    assert "The top rail is 42 inches" in out.out


def test_top_k_sets_how_many_sections_are_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = FakeLLM(reply(citations=["1926.502(b)(2)"]))
    use(monkeypatch, llm)

    cli.main(["ask", QUESTION, "--top-k", "2"])

    assert len(re.findall(r"^\[1926", llm.users[0], re.MULTILINE)) == 2


def test_a_model_error_is_shown_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use(monkeypatch, FakeLLM(error=LLMError("Groq refused the key (401): it may be expired")))

    code = cli.main(["ask", QUESTION])

    out = capsys.readouterr()
    assert code == 1
    assert out.err == "error: Groq refused the key (401): it may be expired\n"
    assert out.out == ""


def test_an_answer_that_is_not_json_is_shown_as_an_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use(monkeypatch, FakeLLM("sorry, I cannot"))

    code = cli.main(["ask", QUESTION])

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
