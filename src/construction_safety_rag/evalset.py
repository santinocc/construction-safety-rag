"""The evaluation questions: the file they are written in, and the rules they must follow."""

import tomllib
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

from construction_safety_rag.chunks import chunk_key
from construction_safety_rag.models import Section

KINDS = ("answerable", "ambiguous", "not_covered")
COVERED = ("answerable", "ambiguous")  # the kinds that the text answers: they have sections
SPLITS = ("dev", "test")
VERDICTS = ("yes", "no")  # what a yes/no question's answer must start with
_FIELDS = {"id", "text", "kind", "split", "expected_sections", "key_facts", "notes", "verdict"}


class EvalSetError(Exception):
    """The file is not in the format. The message says which question and what is wrong."""


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    kind: str  # one of KINDS
    split: str  # one of SPLITS
    expected_sections: tuple[str, ...] = ()
    key_facts: tuple[str, ...] = ()
    notes: str = ""
    verdict: str = ""  # "yes" or "no" when the answer must start with it; "" when not checked


def _strings(table: dict[str, object], name: str, label: str) -> tuple[str, ...]:
    value = table.get(name, [])
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise EvalSetError(f"question {label}: {name!r} must be a list of non-empty strings")
    return tuple(value)


def _question(table: dict[str, object], number: int) -> Question:
    label = f"#{number}"
    if isinstance(table.get("id"), str) and table["id"]:
        label = f"{table['id']!r}"
    unknown = sorted(set(table) - _FIELDS)
    if unknown:
        raise EvalSetError(f"question {label}: unknown field {unknown[0]!r}")
    for name in ("id", "text", "kind", "split"):
        value = table.get(name)
        if not isinstance(value, str) or not value.strip():
            raise EvalSetError(f"question {label}: {name!r} is missing or empty")
    kind, split = str(table["kind"]), str(table["split"])
    if kind not in KINDS:
        raise EvalSetError(f"question {label}: kind must be one of {', '.join(KINDS)}")
    if split not in SPLITS:
        raise EvalSetError(f"question {label}: split must be one of {', '.join(SPLITS)}")
    notes = table.get("notes", "")
    if not isinstance(notes, str):
        raise EvalSetError(f"question {label}: 'notes' must be text")
    verdict = table.get("verdict", "")
    if verdict != "" and verdict not in VERDICTS:
        raise EvalSetError(f"question {label}: verdict must be one of {', '.join(VERDICTS)}")
    return Question(
        id=str(table["id"]),
        text=str(table["text"]).strip(),
        kind=kind,
        split=split,
        expected_sections=_strings(table, "expected_sections", label),
        key_facts=_strings(table, "key_facts", label),
        notes=notes,
        verdict=verdict,
    )


def load_questions(path: Path) -> list[Question]:
    """Reads the questions of a TOML file, checking each one's fields and types.

    Raises EvalSetError for a file that is not TOML or a question that is not in the format.
    The rules between questions, and against the text, are in `check_questions`.
    """
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise EvalSetError(f"{path}: file not found") from error
    except tomllib.TOMLDecodeError as error:
        raise EvalSetError(f"{path}: not valid TOML: {error}") from error
    tables = data.get("question", [])
    if not isinstance(tables, list):
        raise EvalSetError(f"{path}: 'question' must be written as [[question]] blocks")
    return [_question(table, number) for number, table in enumerate(tables, start=1)]


def known_sections(sections: Sequence[Section]) -> set[str]:
    """Every chunk-level section of the text, such as 1926.502(b)(1): what a question may expect."""
    return {
        chunk_key(section.id, paragraph.path)
        for section in sections
        for paragraph in section.paragraphs
    }


def check_questions(questions: Sequence[Question], known: Collection[str]) -> list[str]:
    """The problems in a set of questions, one message each, in the order of the questions.

    Every message starts with the question's id and a colon. Per question, in this order:
    - "duplicate id", if an earlier question has the same id;
    - for an answerable or ambiguous question: "an answerable question needs expected_sections"
      and "an answerable question needs key_facts" (or "an ambiguous question ..."), when they
      are empty;
    - for an ambiguous question, one for each case: "an ambiguous question needs at least 2
      expected_sections: one for each case" and the same for key_facts, when there is only one;
    - for a not_covered question with expected_sections or key_facts:
      "a not_covered question must not have expected_sections or key_facts";
    - "a not_covered question has no verdict", if it has one;
    - "unknown section X" for each expected section that is not in `known`.
    No problems give [].
    """
    problems = []
    seen: set[str] = set()
    for question in questions:
        if question.id in seen:
            problems.append(f"{question.id}: duplicate id")
        seen.add(question.id)
        if question.kind in COVERED:
            if not question.expected_sections:
                problems.append(
                    f"{question.id}: an {question.kind} question needs expected_sections"
                )
            if not question.key_facts:
                problems.append(f"{question.id}: an {question.kind} question needs key_facts")
            if question.kind == "ambiguous":
                for name, values in (
                    ("expected_sections", question.expected_sections),
                    ("key_facts", question.key_facts),
                ):
                    if len(values) == 1:
                        problems.append(
                            f"{question.id}: an ambiguous question needs at least 2 {name}: "
                            "one for each case"
                        )
        elif question.expected_sections or question.key_facts:
            problems.append(
                f"{question.id}: a not_covered question must not have expected_sections "
                "or key_facts"
            )
        if question.kind == "not_covered" and question.verdict:
            problems.append(f"{question.id}: a not_covered question has no verdict")
        for section in question.expected_sections:
            if section not in known:
                problems.append(f"{question.id}: unknown section {section}")
    return problems
