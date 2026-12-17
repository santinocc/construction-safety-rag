from construction_safety_rag.agent import AgentResult
from construction_safety_rag.agentcases import Turn
from construction_safety_rag.agentmetrics import behaviour_problems
from construction_safety_rag.answer import Answer

COVERED = Turn("text?", "answerable", ("1926.501(b)(1)",), ("6 feet",), ("search_rules",))
UNCOVERED = Turn("text?", "not_covered", (), (), ("search_rules",))


def result(
    answered: bool = True,
    tools: tuple[str, ...] = ("search_rules", "answer"),
    problems: tuple[str, ...] = (),
) -> AgentResult:
    return AgentResult(Answer(answered, "text", ("1926.501(b)(1)",), problems), 2, tools)


def test_a_covered_question_answered_after_a_search_has_no_problems() -> None:
    assert behaviour_problems(COVERED, result()) == []


def test_a_not_covered_question_that_is_refused_after_a_search_has_no_problems() -> None:
    assert behaviour_problems(UNCOVERED, result(answered=False)) == []


def test_refusing_a_covered_question_is_a_problem() -> None:
    assert behaviour_problems(COVERED, result(answered=False)) == [
        "refused a question the text covers"
    ]


def test_answering_a_question_the_text_does_not_cover_is_a_problem() -> None:
    assert behaviour_problems(UNCOVERED, result(answered=True)) == [
        "answered a question the text does not cover"
    ]


def test_an_ambiguous_question_must_be_answered_too() -> None:
    turn = Turn("text?", "ambiguous", ("a", "b"), ("x", "y"))

    assert behaviour_problems(turn, result(answered=False)) == [
        "refused a question the text covers"
    ]


def test_a_tool_that_was_not_called_is_a_problem_for_each_missing_tool() -> None:
    turn = Turn("text?", "answerable", ("a",), ("x",), ("search_rules", "open_section"))

    assert behaviour_problems(turn, result(tools=("answer",))) == [
        "did not call search_rules",
        "did not call open_section",
    ]


def test_a_tool_called_more_than_once_or_a_tool_not_asked_for_is_fine() -> None:
    tools = ("search_rules", "search_rules", "open_section", "answer")

    assert behaviour_problems(COVERED, result(tools=tools)) == []


def test_the_problems_of_the_answer_are_reported_after_the_rest() -> None:
    problems = behaviour_problems(
        COVERED,
        result(answered=False, tools=("answer",), problems=("the answer has no citations",)),
    )

    assert problems == [
        "refused a question the text covers",
        "did not call search_rules",
        "answer problem: the answer has no citations",
    ]
