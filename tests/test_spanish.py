"""Spanish questions about the US rules: translated for the search, answered in Spanish."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from construction_safety_rag import cli
from construction_safety_rag.answer import answer_question
from construction_safety_rag.chunks import matches
from construction_safety_rag.evalset import COVERED, load_questions
from construction_safety_rag.jurisdictions import US
from construction_safety_rag.llm import GroqClient
from construction_safety_rag.spanish import (
    NOT_COVERED_ES,
    SPANISH_PROMPT,
    TRANSLATE_MODEL,
    TRANSLATE_PROMPT,
    BadTranslation,
    Translator,
)

SPANISH = "¿A qué altura debe estar la baranda superior de una barandilla?"
ENGLISH = "How high must the top rail of a guardrail be?"


class FakeModel(GroqClient):
    """A Groq that never leaves the machine: it translates and answers from a script."""

    def __init__(self, model: str, translation: str = ENGLISH) -> None:
        super().__init__("gsk_fake", model=model)
        self.translation = translation
        self.systems: list[str] = []
        self.users: list[str] = []

    def complete(self, system: str, user: str, schema: Mapping[str, Any]) -> str:
        self.systems.append(system)
        self.users.append(user)
        self.last_tokens = 300 if system == TRANSLATE_PROMPT else 1500
        if system == TRANSLATE_PROMPT:
            return json.dumps({"english": self.translation})
        label = user.split("[", 1)[1].split("]", 1)[0]
        answer = "La baranda superior debe estar a 42 pulgadas, más o menos 3."
        return json.dumps({"answered": True, "answer": answer, "citations": [label]})


def models(monkeypatch: pytest.MonkeyPatch) -> dict[str, FakeModel]:
    made: dict[str, FakeModel] = {}

    def make(model: str | None) -> FakeModel:
        name = model or "openai/gpt-oss-120b"
        made[name] = FakeModel(name)
        return made[name]

    monkeypatch.setattr(cli, "make_groq", make)
    monkeypatch.setattr(cli, "make_llm", lambda: make(None))
    return made


# the translator


def test_the_translator_gives_the_english_text_and_what_it_cost() -> None:
    translator = Translator(FakeModel(TRANSLATE_MODEL))

    assert translator(SPANISH) == ENGLISH
    assert translator.tokens == 300


@pytest.mark.parametrize("raw", ["not json", "[]", '{"english": ""}', '{"text": "x"}'])
def test_a_translation_that_is_not_the_json_asked_for_is_an_error(raw: str) -> None:
    class Broken(FakeModel):
        def complete(self, system: str, user: str, schema: Mapping[str, Any]) -> str:
            return raw

    with pytest.raises(BadTranslation):
        Translator(Broken(TRANSLATE_MODEL))(SPANISH)


# the answer


def test_the_search_uses_the_translation_and_the_model_reads_the_spanish_question() -> None:
    model = FakeModel("openai/gpt-oss-120b")
    index = US.index(US.chunks())

    answer = answer_question(
        SPANISH,
        index,
        model,
        system=SPANISH_PROMPT,
        not_covered=NOT_COVERED_ES,
        search_question=ENGLISH,
    )

    assert answer.answered
    assert model.systems == [SPANISH_PROMPT]
    assert model.users[0].endswith(f"Question: {SPANISH}")
    assert "[1926.502(b)(1)]" in model.users[0]


def test_without_a_translation_a_spanish_question_is_stopped_by_the_gate() -> None:
    model = FakeModel("openai/gpt-oss-120b")

    answer = answer_question(SPANISH, US.index(US.chunks()), model, not_covered=NOT_COVERED_ES)

    assert answer.text == NOT_COVERED_ES
    assert model.systems == []


def test_the_spanish_prompt_asks_for_spanish_and_the_rule_units() -> None:
    assert 'Write "answer" in Spanish' in SPANISH_PROMPT
    assert "pies" in SPANISH_PROMPT and "pulgadas" in SPANISH_PROMPT


# the commands


def test_ask_in_spanish_translates_with_the_small_model_and_answers_in_spanish(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    made = models(monkeypatch)

    code = cli.main(["ask", "--language", "es", "--retrieval", "bm25", SPANISH])

    out = capsys.readouterr().out
    assert code == 0
    assert out.startswith("La baranda superior debe estar a 42 pulgadas")
    assert made[TRANSLATE_MODEL].systems == [TRANSLATE_PROMPT]
    assert made["openai/gpt-oss-120b"].systems == [SPANISH_PROMPT]


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--jurisdiction", "jp"], "--language es is for the US rules"),
        (["--level", "plain"], "--level is for the English answers only"),
    ],
)
def test_spanish_is_for_the_us_rules_at_the_standard_level(
    extra: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["ask", "--language", "es", *extra, SPANISH])

    assert code == 1
    assert message in capsys.readouterr().err


def test_eval_answers_in_spanish_keeps_the_translation_in_the_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    made = models(monkeypatch)
    arguments = ["eval-answers", "--language", "es", "--retrieval", "bm25", "--pause", "0"]
    arguments += ["--only", "es-fall-protection-height", "--cache", str(tmp_path / "cache")]
    arguments += ["--runs", str(tmp_path / "runs")]

    code = cli.main(arguments)

    assert code == 0
    assert "asking 1 dev questions" in capsys.readouterr().out
    [trace] = list((tmp_path / "runs").glob("*.jsonl"))
    assert "-es-dev-bm25-" in trace.name
    record = json.loads(trace.read_text(encoding="utf-8"))
    assert record["searched"] == ENGLISH
    assert record["tokens"] == 1800  # the answer and the translation
    assert made[TRANSLATE_MODEL].users == [record["text"]]


# the questions


def test_each_spanish_question_translates_an_english_one_with_the_same_checks() -> None:
    english = {question.id: question for question in load_questions(Path("eval/questions.toml"))}
    spanish = load_questions(Path("eval/questions_es.toml"))

    assert len(spanish) == 20
    for question in spanish:
        original = english[question.id.removeprefix("es-")]
        assert (question.kind, question.split) == (original.kind, original.split), question.id
        assert question.expected_sections == original.expected_sections, question.id


def test_every_spanish_key_fact_has_a_form_that_is_in_the_english_text() -> None:
    chunks = US.chunks()
    for question in load_questions(Path("eval/questions_es.toml")):
        if question.kind not in COVERED:
            continue
        text = " ".join(
            chunk.text
            for chunk in chunks
            if any(matches(section, chunk.path) for section in question.expected_sections)
        ).lower()
        for fact in question.key_facts:
            assert any(form.lower() in text for form in fact.split("|")), (question.id, fact)
