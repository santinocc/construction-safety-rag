from pathlib import Path

import pytest

from construction_safety_rag.agentcases import Case, Turn, check_cases, load_cases
from construction_safety_rag.evalset import EvalSetError, known_sections
from construction_safety_rag.parser import load_sections

GOOD = """
[[case]]
id = "edge-then-scaffold"
split = "dev"
notes = "a follow-up"

[[case.turn]]
text = "  At what height must a worker at an edge be protected?  "
kind = "answerable"
expected_sections = ["1926.501(b)(1)"]
key_facts = ["6 feet"]
must_use = ["search_rules"]

[[case.turn]]
text = "And on a scaffold?"
kind = "answerable"
expected_sections = ["1926.451(g)(1)"]
key_facts = ["10 feet"]

[[case]]
id = "lasers"
split = "test"

[[case.turn]]
text = "Do I need protection against lasers?"
kind = "not_covered"
"""
KNOWN = {"1926.501(b)(1)", "1926.451(g)(1)"}


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "cases.toml"
    path.write_text(text, encoding="utf-8")
    return path


def turn(kind: str = "answerable", must_use: tuple[str, ...] = ()) -> Turn:
    if kind == "not_covered":
        return Turn("text?", kind, (), (), must_use)
    return Turn("text?", kind, ("1926.501(b)(1)",), ("6 feet",), must_use)


# load_cases


def test_the_cases_are_read_with_their_turns(tmp_path: Path) -> None:
    first, second = load_cases(write(tmp_path, GOOD))

    assert first == Case(
        "edge-then-scaffold",
        "dev",
        (
            Turn(
                "At what height must a worker at an edge be protected?",
                "answerable",
                ("1926.501(b)(1)",),
                ("6 feet",),
                ("search_rules",),
            ),
            Turn("And on a scaffold?", "answerable", ("1926.451(g)(1)",), ("10 feet",), ()),
        ),
        "a follow-up",
    )
    assert second.split == "test" and second.notes == "" and len(second.turns) == 1


def test_a_missing_file_is_an_error_that_says_so(tmp_path: Path) -> None:
    with pytest.raises(EvalSetError, match="file not found"):
        load_cases(tmp_path / "nothing.toml")


def test_a_file_that_is_not_toml_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(EvalSetError, match="not valid TOML"):
        load_cases(write(tmp_path, "[[case"))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('[[case]]\nsplit = "dev"\n', "'id' is missing"),
        ('[[case]]\nid = "a"\nsplit = "maybe"\n', "split must be one of dev, test"),
        ('[[case]]\nid = "a"\nsplit = "dev"\n', "needs at least one"),
        ('[[case]]\nid = "a"\nsplit = "dev"\nturns = 1\n', "unknown field 'turns'"),
        (
            '[[case]]\nid = "a"\nsplit = "dev"\n[[case.turn]]\nkind = "answerable"\n',
            "'text' is missing",
        ),
        (
            '[[case]]\nid = "a"\nsplit = "dev"\n[[case.turn]]\ntext = "x"\nkind = "other"\n',
            "kind must be one of",
        ),
        (
            '[[case]]\nid = "a"\nsplit = "dev"\n[[case.turn]]\ntext = "x"\nkind = "not_covered"\n'
            "must_use = [1]\n",
            "'must_use' must be a list of non-empty strings",
        ),
        (
            '[[case]]\nid = "a"\nsplit = "dev"\n[[case.turn]]\ntext = "x"\nkind = "not_covered"\n'
            "tool = 1\n",
            "turn 1: unknown field 'tool'",
        ),
        (
            '[[case]]\nid = "a"\nsplit = "dev"\n[[case.turn]]\ntext = "x"\nkind = "ambiguous"\n'
            'ask = "yes"\n',
            "'ask' must be true or false",
        ),
        (
            '[[case]]\nid = "a"\nsplit = "dev"\n[[case.turn]]\ntext = "x"\nkind = "answerable"\n'
            "ask = true\n",
            "only an ambiguous turn can have ask",
        ),
    ],
)
def test_a_case_that_is_not_in_the_format_is_named(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(EvalSetError, match=message):
        load_cases(write(tmp_path, text))


def test_a_turn_can_say_that_the_agent_must_ask(tmp_path: Path) -> None:
    text = (
        '[[case]]\nid = "a"\nsplit = "dev"\n[[case.turn]]\ntext = "x"\nkind = "ambiguous"\n'
        'ask = true\n[[case.turn]]\ntext = "y"\nkind = "ambiguous"\n'
    )

    (case,) = load_cases(write(tmp_path, text))

    assert [turn.ask for turn in case.turns] == [True, False]


# check_cases


def test_good_cases_have_no_problems() -> None:
    assert (
        check_cases(
            [Case("a", "dev", (turn(), turn("not_covered"))), Case("b", "dev", (turn(),))], KNOWN
        )
        == []
    )


def test_a_repeated_case_id_is_reported_once() -> None:
    cases = [Case("a", "dev", (turn(),)), Case("a", "test", (turn(),))]

    assert check_cases(cases, KNOWN) == ["a: duplicate id"]


def test_a_turn_is_checked_like_a_question_and_named_by_case_and_number() -> None:
    bad = Turn("text?", "answerable", (), ())

    problems = check_cases([Case("a", "dev", (turn(), bad))], KNOWN)

    assert problems == [
        "a#2: an answerable question needs expected_sections",
        "a#2: an answerable question needs key_facts",
    ]


def test_a_section_that_is_not_in_the_text_is_reported() -> None:
    problems = check_cases([Case("a", "dev", (turn(),))], {"1926.451(g)(1)"})

    assert problems == ["a#1: unknown section 1926.501(b)(1)"]


def test_a_tool_that_the_agent_does_not_have_is_reported() -> None:
    cases = [Case("a", "dev", (turn(must_use=("search_rules", "fly", "open_section")),))]

    assert check_cases(cases, KNOWN) == ["a#1: unknown tool fly"]


def test_the_cases_file_of_the_project_is_valid() -> None:
    cases = load_cases(Path("eval/agent_cases.toml"))
    known = known_sections(load_sections(Path("data/ecfr"), "2026-12-01"))

    assert check_cases(cases, known) == []
    assert len(cases) == 15
    assert {case.split for case in cases} == {"dev", "test"}
    assert sum(case.split == "dev" for case in cases) == 10
    # the turns where the agent must ask, each with a turn after it that gives the case
    for case in cases:
        for number, turn in enumerate(case.turns, start=1):
            assert not turn.ask or number < len(case.turns)
