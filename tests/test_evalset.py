from pathlib import Path

import pytest

from construction_safety_rag import cli, ecfr
from construction_safety_rag.evalset import (
    EvalSetError,
    Question,
    check_questions,
    known_sections,
    load_questions,
)
from construction_safety_rag.parser import load_sections

GOOD = """
[[question]]
id = "top-rail-height"
text = "How high must the top rail of a guardrail be?"
kind = "answerable"
split = "dev"
expected_sections = ["1926.502(b)(1)"]
key_facts = ["42 inches", "3 inches"]
notes = "a plain fact"

[[question]]
id = "crane-inspection"
text = "  How should a crane be inspected?  "
kind = "not_covered"
split = "test"
"""


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "questions.toml"
    path.write_text(text, encoding="utf-8")
    return path


def question(
    id: str = "q",
    kind: str = "answerable",
    sections: tuple[str, ...] = ("1926.502(b)(1)",),
    facts: tuple[str, ...] = ("42 inches",),
) -> Question:
    return Question(id, "text?", kind, "dev", sections, facts)


KNOWN = {"1926.502(b)(1)", "1926.502(b)(2)"}


# load_questions


def test_the_questions_are_read_with_all_their_fields(tmp_path: Path) -> None:
    first, second = load_questions(write(tmp_path, GOOD))

    assert first == Question(
        id="top-rail-height",
        text="How high must the top rail of a guardrail be?",
        kind="answerable",
        split="dev",
        expected_sections=("1926.502(b)(1)",),
        key_facts=("42 inches", "3 inches"),
        notes="a plain fact",
    )
    assert second.kind == "not_covered"
    assert second.split == "test"
    assert second.text == "How should a crane be inspected?"
    assert second.expected_sections == ()
    assert second.key_facts == ()
    assert second.notes == ""


def test_a_file_without_questions_gives_an_empty_list(tmp_path: Path) -> None:
    assert load_questions(write(tmp_path, "# nothing yet\n")) == []


def test_a_missing_file_is_an_error_that_says_so(tmp_path: Path) -> None:
    with pytest.raises(EvalSetError, match="file not found"):
        load_questions(tmp_path / "nope.toml")


def test_a_file_that_is_not_toml_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(EvalSetError, match="not valid TOML"):
        load_questions(write(tmp_path, "[[question]\nid = "))


def test_question_must_be_written_as_blocks(tmp_path: Path) -> None:
    with pytest.raises(EvalSetError, match=r"\[\[question\]\]"):
        load_questions(write(tmp_path, 'question = "how high?"'))


@pytest.mark.parametrize("missing", ["id", "text", "kind", "split"])
def test_a_missing_required_field_is_named(tmp_path: Path, missing: str) -> None:
    fields = {"id": "q1", "text": "How high?", "kind": "answerable", "split": "dev"}
    del fields[missing]
    body = "[[question]]\n" + "".join(f'{k} = "{v}"\n' for k, v in fields.items())

    with pytest.raises(EvalSetError, match=f"{missing!r} is missing or empty"):
        load_questions(write(tmp_path, body))


def test_an_empty_text_counts_as_missing(tmp_path: Path) -> None:
    body = '[[question]]\nid = "q"\ntext = "  "\nkind = "answerable"\nsplit = "dev"\n'

    with pytest.raises(EvalSetError, match="'text' is missing or empty"):
        load_questions(write(tmp_path, body))


def test_a_wrong_kind_lists_the_right_ones(tmp_path: Path) -> None:
    body = '[[question]]\nid = "q"\ntext = "t"\nkind = "easy"\nsplit = "dev"\n'

    with pytest.raises(
        EvalSetError, match="kind must be one of answerable, ambiguous, not_covered$"
    ):
        load_questions(write(tmp_path, body))


def test_a_wrong_split_lists_the_right_ones(tmp_path: Path) -> None:
    body = '[[question]]\nid = "q"\ntext = "t"\nkind = "answerable"\nsplit = "train"\n'

    with pytest.raises(EvalSetError, match="split must be one of dev, test$"):
        load_questions(write(tmp_path, body))


def test_a_misspelled_field_is_an_error(tmp_path: Path) -> None:
    head = '[[question]]\nid = "q"\ntext = "t"\nkind = "answerable"\nsplit = "dev"\n'
    body = head + "key_fact = []\n"

    with pytest.raises(EvalSetError, match="unknown field 'key_fact'"):
        load_questions(write(tmp_path, body))


@pytest.mark.parametrize("field", ["expected_sections", "key_facts"])
@pytest.mark.parametrize("value", ['"1926.502(b)(1)"', "[1]", '[""]'])
def test_the_lists_must_hold_non_empty_strings(tmp_path: Path, field: str, value: str) -> None:
    head = '[[question]]\nid = "q"\ntext = "t"\nkind = "answerable"\nsplit = "dev"\n'
    body = f"{head}{field} = {value}\n"

    with pytest.raises(EvalSetError, match=f"{field!r} must be a list of non-empty strings"):
        load_questions(write(tmp_path, body))


def test_the_error_names_the_question_by_id_or_number(tmp_path: Path) -> None:
    named = '[[question]]\nid = "top-rail"\nkind = "x"\n'
    unnamed = '[[question]]\ntext = "t"\n'

    with pytest.raises(EvalSetError, match="question 'top-rail'"):
        load_questions(write(tmp_path, named))
    with pytest.raises(EvalSetError, match="question #1"):
        load_questions(write(tmp_path, unnamed))


# known_sections


def test_the_known_sections_are_the_chunk_level_paths_of_the_real_text() -> None:
    known = known_sections(load_sections(Path("data/ecfr"), ecfr.ECFR_DATE))

    assert "1926.502(b)(1)" in known
    assert "1926.501(b)(1)" in known
    assert "1926.502(b)(1)(i)" not in known  # deeper than a chunk
    assert "1926.502" not in known  # a section by itself has no chunk
    assert len(known) > 300


# check_questions


def test_good_questions_have_no_problems() -> None:
    assert check_questions([question("a"), question("b", "not_covered", (), ())], KNOWN) == []


def test_no_questions_have_no_problems() -> None:
    assert check_questions([], KNOWN) == []


def test_a_repeated_id_is_reported_on_the_later_question() -> None:
    assert check_questions([question("a"), question("b"), question("a")], KNOWN) == [
        "a: duplicate id"
    ]


def test_a_repeated_id_is_reported_for_each_repetition() -> None:
    assert check_questions([question("a"), question("a"), question("a")], KNOWN) == [
        "a: duplicate id",
        "a: duplicate id",
    ]


def test_an_answerable_question_needs_sections() -> None:
    assert check_questions([question("a", sections=())], KNOWN) == [
        "a: an answerable question needs expected_sections"
    ]


def test_an_answerable_question_needs_facts() -> None:
    assert check_questions([question("a", facts=())], KNOWN) == [
        "a: an answerable question needs key_facts"
    ]


def test_an_answerable_question_without_either_has_both_problems_in_order() -> None:
    assert check_questions([question("a", sections=(), facts=())], KNOWN) == [
        "a: an answerable question needs expected_sections",
        "a: an answerable question needs key_facts",
    ]


def test_a_not_covered_question_must_have_neither() -> None:
    message = "a: a not_covered question must not have expected_sections or key_facts"

    assert check_questions([question("a", "not_covered", ("1926.502(b)(1)",), ())], KNOWN) == [
        message
    ]
    assert check_questions([question("a", "not_covered", (), ("42 inches",))], KNOWN) == [message]
    assert check_questions([question("a", "not_covered", (), ())], KNOWN) == []


def test_an_unknown_section_is_reported_with_its_name() -> None:
    questions = [question("a", sections=("1926.502(b)(1)", "1926.5O2(b)(2)", "1926.999(z)"))]

    assert check_questions(questions, KNOWN) == [
        "a: unknown section 1926.5O2(b)(2)",
        "a: unknown section 1926.999(z)",
    ]


def test_a_not_covered_question_with_an_unknown_section_has_both_problems() -> None:
    assert check_questions([question("a", "not_covered", ("1926.999(z)",), ())], KNOWN) == [
        "a: a not_covered question must not have expected_sections or key_facts",
        "a: unknown section 1926.999(z)",
    ]


def test_the_problems_come_in_the_order_of_the_questions() -> None:
    questions = [question("a", sections=()), question("b", facts=())]

    assert check_questions(questions, KNOWN) == [
        "a: an answerable question needs expected_sections",
        "b: an answerable question needs key_facts",
    ]


def test_the_duplicate_comes_before_the_other_problems_of_the_same_question() -> None:
    questions = [question("a"), question("a", sections=("1926.999(z)",))]

    assert check_questions(questions, KNOWN) == [
        "a: duplicate id",
        "a: unknown section 1926.999(z)",
    ]


# ambiguous questions


def ambiguous(
    id: str = "a",
    sections: tuple[str, ...] = ("1926.502(b)(1)", "1926.502(b)(2)"),
    facts: tuple[str, ...] = ("6 feet", "10 feet"),
) -> Question:
    return question(id, "ambiguous", sections, facts)


def test_an_ambiguous_question_with_a_section_and_a_fact_for_each_case_is_fine() -> None:
    assert check_questions([ambiguous()], KNOWN) == []


def test_an_ambiguous_question_needs_sections_and_facts() -> None:
    assert check_questions([ambiguous(sections=(), facts=())], KNOWN) == [
        "a: an ambiguous question needs expected_sections",
        "a: an ambiguous question needs key_facts",
    ]


def test_an_ambiguous_question_with_one_section_has_only_one_case() -> None:
    assert check_questions([ambiguous(sections=("1926.502(b)(1)",))], KNOWN) == [
        "a: an ambiguous question needs at least 2 expected_sections: one for each case"
    ]


def test_an_ambiguous_question_with_one_fact_has_only_one_case() -> None:
    assert check_questions([ambiguous(facts=("6 feet",))], KNOWN) == [
        "a: an ambiguous question needs at least 2 key_facts: one for each case"
    ]


def test_an_answerable_question_may_have_one_section_and_one_fact() -> None:
    assert check_questions([question()], KNOWN) == []


def test_an_ambiguous_question_with_an_unknown_section_is_reported() -> None:
    assert check_questions([ambiguous(sections=("1926.502(b)(1)", "1926.999(z)"))], KNOWN) == [
        "a: unknown section 1926.999(z)"
    ]


def test_the_command_counts_ambiguous_questions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    body = GOOD + (
        '\n[[question]]\nid = "heights"\ntext = "At what height?"\nkind = "ambiguous"\n'
        'split = "dev"\nexpected_sections = ["1926.502(b)(1)", "1926.502(b)(2)"]\n'
        'key_facts = ["6 feet", "10 feet"]\n'
    )

    code = cli.main(["eval-check", "--file", str(write(tmp_path, body))])

    assert code == 0
    assert capsys.readouterr().out == (
        "3 questions are fine: dev 2, test 1; answerable 1, ambiguous 1, not covered 1\n"
    )


# the command


def test_the_command_accepts_good_questions_and_counts_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["eval-check", "--file", str(write(tmp_path, GOOD))])

    assert code == 0
    assert capsys.readouterr().out == (
        "2 questions are fine: dev 1, test 1; answerable 1, ambiguous 0, not covered 1\n"
    )


def test_the_command_lists_every_problem_and_exits_with_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    body = GOOD.replace("1926.502(b)(1)", "1926.5O2(b)(1)")

    code = cli.main(["eval-check", "--file", str(write(tmp_path, body))])

    out = capsys.readouterr()
    assert code == 1
    assert out.err == "problem: top-rail-height: unknown section 1926.5O2(b)(1)\n"
    assert out.out == ""


def test_the_command_shows_a_format_error_without_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["eval-check", "--file", str(write(tmp_path, "[[question]]\nid = 'q'\n"))])

    assert code == 1
    assert "error: question 'q': 'text' is missing or empty" in capsys.readouterr().err


def test_the_questions_file_of_the_project_is_valid(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(["eval-check"])

    assert code == 0, capsys.readouterr().err


# verdict


def test_the_verdict_is_read_and_is_empty_when_missing(tmp_path: Path) -> None:
    text = (
        GOOD
        + 'verdict = "no"\n\n[[question]]\n'
        + ('id = "other"\ntext = "x?"\nkind = "not_covered"\nsplit = "dev"\n')
    )
    # the verdict line above belongs to the last block of GOOD
    first, second, third = load_questions(write(tmp_path, text))

    assert first.verdict == ""
    assert second.verdict == "no"
    assert third.verdict == ""


@pytest.mark.parametrize("value", ["maybe", "Yes", "true"])
def test_a_verdict_must_be_yes_or_no(tmp_path: Path, value: str) -> None:
    text = GOOD + f'verdict = "{value}"\n'

    with pytest.raises(EvalSetError, match="verdict must be one of yes, no"):
        load_questions(write(tmp_path, text))


def test_a_not_covered_question_must_not_have_a_verdict() -> None:
    covered = Question("a", "t?", "answerable", "dev", ("1926.502(b)(1)",), ("x",), "", "no")
    refused = Question("b", "t?", "not_covered", "dev", (), (), "", "yes")

    assert check_questions([covered, refused], KNOWN) == [
        "b: a not_covered question has no verdict"
    ]
