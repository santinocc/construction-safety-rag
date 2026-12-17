from dataclasses import replace

from construction_safety_rag.answer import Answer
from construction_safety_rag.answerreport import (
    format_answer_summary,
    format_answers,
    format_comparison,
)
from construction_safety_rag.evalanswers import AnswerRun
from construction_safety_rag.evalset import Question


def run(
    id: str,
    kind: str,
    answered: bool,
    text: str = "",
    citations: tuple[str, ...] = (),
    problems: tuple[str, ...] = (),
    called_model: bool = True,
    cached: bool = False,
    tokens: int = 1000,
) -> AnswerRun:
    question = Question(
        id,
        "a question?",
        kind,
        "dev",
        ("1926.502(b)(1)",) if kind != "not_covered" else (),
        ("42 inches", "36 inches") if kind != "not_covered" else (),
    )
    answer = Answer(answered, text, citations, problems)
    return AnswerRun(question, answer, (), 5.0, called_model, cached, tokens, 2.0)


GOOD = run("good", "answerable", True, "42 inches and 36 inches", ("1926.502(b)(1)",))
HALF = run("half", "answerable", True, "42 inches", ("1926.501(b)(1)",), problems=("x",))
REFUSED = run("refused", "answerable", False, "not covered")
CORRECT = run("pizza", "not_covered", False, called_model=False, tokens=0)
WRONG = run("trench", "not_covered", True, "something", cached=True, tokens=0)


def test_a_line_for_each_question_with_its_facts_citations_and_cost() -> None:
    lines = format_answers([GOOD, HALF, REFUSED, CORRECT, WRONG]).splitlines()

    assert len(lines) == 5
    assert "facts 2/2" in lines[0] and "cited 1/1" in lines[0] and "model" in lines[0]
    assert "facts 1/2" in lines[1] and "cited 0/1" in lines[1] and "problems 1" in lines[1]
    assert "refused" in lines[2] and "WRONG" in lines[2] and "facts 0/2" in lines[2]
    assert "ok" in lines[3] and "gate" in lines[3] and "0 tok" in lines[3]
    assert "answered" in lines[4] and "WRONG" in lines[4] and "cache" in lines[4]


def test_the_summary_counts_with_intervals() -> None:
    summary = format_answer_summary([GOOD, HALF, REFUSED, CORRECT, WRONG])

    assert "answers to 5 questions (3 covered, 2 not covered)" in summary
    assert "answered when it should: 2/3 (" in summary
    assert "refused when it should: 1/2 (" in summary
    assert "every key fact found: 1/3 (" in summary
    assert "key facts found one by one: 3/6" in summary
    assert "every expected section cited: 1/3 (" in summary
    assert "answers without problems: 2/3 (" in summary


def test_the_summary_says_what_the_run_cost() -> None:
    summary = format_answer_summary([GOOD, HALF, REFUSED, CORRECT, WRONG])

    assert "model calls 3, from the cache 1, stopped by the gate 1; 3000 tokens, 10 s" in summary


def test_a_kind_with_no_questions_is_not_given_an_interval() -> None:
    summary = format_answer_summary([CORRECT])

    assert "answered when it should: no such questions" in summary
    assert "refused when it should: 1/1 (" in summary
    assert "answers without problems: no such questions" in summary


def test_an_empty_run_does_not_fail() -> None:
    assert format_answers([]) == ""
    assert "answers to 0 questions" in format_answer_summary([])


def test_the_comparison_counts_the_questions_with_the_same_decision() -> None:
    refused_good = run("good", "answerable", False, "no")

    line = format_comparison([refused_good, HALF, CORRECT], [GOOD, HALF, CORRECT], "standard.jsonl")

    assert line == "same decision as standard.jsonl: 2/3; different: good"


def test_a_comparison_without_differences_lists_nothing() -> None:
    line = format_comparison([GOOD, REFUSED], [GOOD, REFUSED], "x")

    assert line == "same decision as x: 2/2"


def test_the_comparison_only_counts_the_questions_both_runs_asked() -> None:
    line = format_comparison([GOOD, REFUSED], [GOOD], "x")

    assert line == "same decision as x: 1/1"


def with_verdict(base: AnswerRun, verdict: str) -> AnswerRun:
    return replace(base, question=replace(base.question, verdict=verdict))


def test_a_question_with_a_verdict_shows_whether_the_answer_starts_with_it() -> None:
    right = with_verdict(run("a", "answerable", True, "No. 42 inches and 36 inches"), "no")
    wrong = with_verdict(run("b", "answerable", True, "Yes, 42 inches"), "no")
    refused = with_verdict(run("c", "answerable", False, "not covered"), "no")

    lines = format_answers([right, wrong, refused, GOOD]).splitlines()

    assert "verdict ok" in lines[0]
    assert "verdict WRONG" in lines[1]
    assert "verdict WRONG" in lines[2]
    assert "verdict" not in lines[3]


def test_the_summary_counts_the_verdicts_only_when_a_question_has_one() -> None:
    right = with_verdict(run("a", "answerable", True, "No. 42 inches"), "no")
    wrong = with_verdict(run("b", "answerable", True, "The answer is no"), "no")

    with_checks = format_answer_summary([right, wrong, GOOD])
    without = format_answer_summary([GOOD, HALF])

    assert "starts with the right yes or no: 1/2" in with_checks
    assert "yes or no" not in without
