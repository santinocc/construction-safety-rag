"""Answering in Japanese: the prompt, the refusal, the gate and the key facts of the jp rules."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from construction_safety_rag import cli
from construction_safety_rag.answer import JAPANESE_PROMPT, NOT_COVERED_JA, SYSTEM_PROMPT
from construction_safety_rag.answermetrics import facts_found
from construction_safety_rag.jurisdictions import JAPANESE_MIN_SCORE, JP
from construction_safety_rag.llm import GroqClient


class FakeGroq(GroqClient):
    """A Groq that never leaves the machine: it answers in Japanese, citing the first excerpt."""

    def __init__(self) -> None:
        super().__init__("gsk_fake")
        self.systems: list[str] = []

    def complete(self, system: str, user: str, schema: Mapping[str, Any]) -> str:
        self.systems.append(system)
        self.last_tokens = 1500
        label = user.split("[", 1)[1].split("]", 1)[0]
        answer = "高さ2メートル以上の箇所では作業床を設けなければなりません。"
        return json.dumps({"answered": True, "answer": answer, "citations": [label]})


def test_the_japanese_jurisdiction_has_its_own_prompt_refusal_and_gate() -> None:
    assert JP.system == JAPANESE_PROMPT != SYSTEM_PROMPT
    assert 'Write "answer" in Japanese' in JAPANESE_PROMPT
    assert JP.not_covered == NOT_COVERED_JA
    assert JP.min_score == JAPANESE_MIN_SCORE == 15.0


def test_a_key_fact_matches_whether_the_number_is_written_in_kanji_or_digits() -> None:
    assert facts_found("高さが二メートル以上の箇所", ("2メートル",)) == 1
    assert facts_found("高さ２ｍ以上", ("2メートル|2m",)) == 1
    assert facts_found("幅は、四十センチメートル以上", ("40センチメートル|40cm",)) == 1
    assert facts_found("幅は30センチメートル以上", ("40センチメートル|40cm",)) == 0


def test_a_key_fact_in_english_is_matched_as_before() -> None:
    assert facts_found("The top rail is 42 inches high.", ("42 inches",)) == 1


def test_ask_answers_a_japanese_question_with_the_japanese_prompt(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeGroq()
    monkeypatch.setattr(cli, "make_llm", lambda: fake)

    code = cli.main(
        [
            "ask",
            "--jurisdiction",
            "jp",
            "--retrieval",
            "bm25",
            "高さ何メートル以上で作業床が必要ですか？",
        ]
    )

    out = capsys.readouterr().out
    assert code == 0
    assert out.startswith("高さ2メートル以上の箇所では作業床を設けなければなりません。")
    assert fake.systems == [JAPANESE_PROMPT]
    assert "Sources:\n  第" in out


def test_ask_refuses_an_off_topic_japanese_question_in_japanese_without_the_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeGroq()
    monkeypatch.setattr(cli, "make_llm", lambda: fake)

    code = cli.main(
        ["ask", "--jurisdiction", "jp", "--retrieval", "bm25", "雇入れ時の健康診断の項目は？"]
    )

    assert code == 0
    assert capsys.readouterr().out.startswith(NOT_COVERED_JA)
    assert fake.systems == []


def test_the_levels_are_for_the_us_rules_only(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(["ask", "--jurisdiction", "jp", "--level", "plain", "足場の作業床の幅は？"])

    assert code == 1
    assert "--level is for the US rules only" in capsys.readouterr().err


def test_eval_answers_reads_the_japanese_questions_and_names_the_trace_after_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeGroq()
    monkeypatch.setattr(cli, "make_groq", lambda model: fake)

    code = cli.main(
        [
            "eval-answers",
            "--jurisdiction",
            "jp",
            "--retrieval",
            "bm25",
            "--only",
            "jp-work-floor-height",
            "jp-health-checkup-items",
            "--pause",
            "0",
            "--cache",
            str(tmp_path / "cache"),
            "--runs",
            str(tmp_path / "runs"),
        ]
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "asking 2 dev questions" in out
    [trace] = list((tmp_path / "runs").glob("*.jsonl"))
    assert "-jp-dev-bm25-" in trace.name
    records = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    assert [record["answered"] for record in records] == [True, False]
    assert records[1]["answer"] == NOT_COVERED_JA
    assert fake.systems == [JAPANESE_PROMPT]


def test_the_retrieval_report_shows_the_japanese_gate(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(["eval-retrieval", "--jurisdiction", "jp", "--modes", "bm25"])

    out = capsys.readouterr().out
    assert code == 0
    assert "under 15.0" in out


def test_rerank_is_refused_for_japanese(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(["eval-retrieval", "--jurisdiction", "jp", "--modes", "rerank"])

    assert code == 1
    assert "rerank does not work for jp" in capsys.readouterr().err
