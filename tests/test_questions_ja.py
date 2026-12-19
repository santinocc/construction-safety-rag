from pathlib import Path

from construction_safety_rag.chunks import matches
from construction_safety_rag.evalset import COVERED, check_questions, known_sections, load_questions
from construction_safety_rag.japanese import normalize
from construction_safety_rag.jurisdictions import JP

QUESTIONS = load_questions(Path("eval/questions_ja.toml"))


def test_the_japanese_questions_are_valid_for_the_japanese_text() -> None:
    assert check_questions(QUESTIONS, known_sections(JP.sections())) == []
    assert len(QUESTIONS) == 21
    assert sum(question.split == "dev" for question in QUESTIONS) == 12


def test_every_key_fact_is_in_the_text_of_its_expected_sections() -> None:
    chunks = JP.chunks()
    for question in QUESTIONS:
        if question.kind not in COVERED:
            continue
        text = normalize(
            "\n".join(
                chunk.text
                for chunk in chunks
                if any(matches(section, chunk.path) for section in question.expected_sections)
            )
        )
        for fact in question.key_facts:
            assert any(normalize(form) in text for form in fact.split("|")), (question.id, fact)
