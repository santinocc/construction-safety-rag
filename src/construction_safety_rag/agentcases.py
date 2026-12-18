"""The agent cases: a conversation of one or more turns, and what the agent must do in each.

A turn is a question with the same checks as an evaluation question (kind, expected sections, key
facts), plus the tools the agent must have used. The turns of a case are asked in order and the
agent keeps its memory between them, so a case can test a follow-up such as "and on a scaffold?".
"""

import tomllib
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

from construction_safety_rag.agenttools import TOOLS
from construction_safety_rag.evalset import (
    KINDS,
    SPLITS,
    EvalSetError,
    Question,
    check_questions,
)

TOOL_NAMES = tuple(tool["function"]["name"] for tool in TOOLS)
_TURN_FIELDS = {"text", "kind", "expected_sections", "key_facts", "must_use", "ask"}
_CASE_FIELDS = {"id", "split", "notes", "turn"}


@dataclass(frozen=True)
class Turn:
    text: str
    kind: str  # one of KINDS
    expected_sections: tuple[str, ...] = ()
    key_facts: tuple[str, ...] = ()
    must_use: tuple[str, ...] = ()  # tools the agent must have called to answer this turn
    ask: bool = False  # the agent must ask the user which case they mean, not answer (ambiguous)


@dataclass(frozen=True)
class Case:
    id: str
    split: str  # one of SPLITS
    turns: tuple[Turn, ...]
    notes: str = ""


def _strings(table: dict[str, object], name: str, label: str) -> tuple[str, ...]:
    value = table.get(name, [])
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise EvalSetError(f"case {label}: {name!r} must be a list of non-empty strings")
    return tuple(value)


def _turn(table: object, label: str, number: int) -> Turn:
    if not isinstance(table, dict):
        raise EvalSetError(f"case {label}: turn {number} must be written as a [[case.turn]] block")
    unknown = sorted(set(table) - _TURN_FIELDS)
    if unknown:
        raise EvalSetError(f"case {label}, turn {number}: unknown field {unknown[0]!r}")
    for name in ("text", "kind"):
        value = table.get(name)
        if not isinstance(value, str) or not value.strip():
            raise EvalSetError(f"case {label}, turn {number}: {name!r} is missing or empty")
    if table["kind"] not in KINDS:
        raise EvalSetError(f"case {label}, turn {number}: kind must be one of {', '.join(KINDS)}")
    ask = table.get("ask", False)
    if not isinstance(ask, bool):
        raise EvalSetError(f"case {label}, turn {number}: 'ask' must be true or false")
    if ask and table["kind"] != "ambiguous":
        raise EvalSetError(f"case {label}, turn {number}: only an ambiguous turn can have ask")
    return Turn(
        text=str(table["text"]).strip(),
        kind=str(table["kind"]),
        expected_sections=_strings(table, "expected_sections", label),
        key_facts=_strings(table, "key_facts", label),
        must_use=_strings(table, "must_use", label),
        ask=ask,
    )


def _case(table: dict[str, object], number: int) -> Case:
    label = f"#{number}"
    if isinstance(table.get("id"), str) and table["id"]:
        label = f"{table['id']!r}"
    unknown = sorted(set(table) - _CASE_FIELDS)
    if unknown:
        raise EvalSetError(f"case {label}: unknown field {unknown[0]!r}")
    for name in ("id", "split"):
        value = table.get(name)
        if not isinstance(value, str) or not value.strip():
            raise EvalSetError(f"case {label}: {name!r} is missing or empty")
    if table["split"] not in SPLITS:
        raise EvalSetError(f"case {label}: split must be one of {', '.join(SPLITS)}")
    notes = table.get("notes", "")
    if not isinstance(notes, str):
        raise EvalSetError(f"case {label}: 'notes' must be text")
    turns = table.get("turn", [])
    if not isinstance(turns, list) or not turns:
        raise EvalSetError(f"case {label}: it needs at least one [[case.turn]]")
    return Case(
        id=str(table["id"]),
        split=str(table["split"]),
        turns=tuple(_turn(turn, label, n) for n, turn in enumerate(turns, start=1)),
        notes=notes,
    )


def load_cases(path: Path) -> list[Case]:
    """Reads the cases of a TOML file, checking each field and type.

    Raises EvalSetError for a file that is not TOML or a case that is not in the format. The
    rules about sections and tools are in `check_cases`.
    """
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise EvalSetError(f"{path}: file not found") from error
    except tomllib.TOMLDecodeError as error:
        raise EvalSetError(f"{path}: not valid TOML: {error}") from error
    tables = data.get("case", [])
    if not isinstance(tables, list):
        raise EvalSetError(f"{path}: 'case' must be written as [[case]] blocks")
    return [_case(table, number) for number, table in enumerate(tables, start=1)]


def check_cases(cases: Sequence[Case], known: Collection[str]) -> list[str]:
    """The problems in a set of cases, one message each, in the order of the cases and turns.

    Each turn is checked as an evaluation question (see `check_questions`), under the name
    "<case id>#<turn number>", so a repeated case id shows as a repeated turn name. Then, for each
    turn, "unknown tool X" for every `must_use` that is not a tool of the agent. No problems
    give [].
    """
    problems: list[str] = []
    seen: set[str] = set()
    for case in cases:
        if case.id in seen:
            problems.append(f"{case.id}: duplicate id")
        seen.add(case.id)
    questions = [
        Question(
            f"{case.id}#{n}",
            turn.text,
            turn.kind,
            case.split,
            turn.expected_sections,
            turn.key_facts,
        )
        for case in cases
        for n, turn in enumerate(case.turns, start=1)
    ]
    problems += [p for p in check_questions(questions, known) if "duplicate id" not in p]
    for case in cases:
        for n, turn in enumerate(case.turns, start=1):
            problems += [
                f"{case.id}#{n}: unknown tool {tool}"
                for tool in turn.must_use
                if tool not in TOOL_NAMES
            ]
    return problems
