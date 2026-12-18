from construction_safety_rag.agent import AgentResult
from construction_safety_rag.agentcases import Turn
from construction_safety_rag.agentmetrics import behaviour_problems, decision_right, outcome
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


# asking

ASKING = Turn("text?", "ambiguous", ("a", "b"), ("x", "y"), ("search_rules",), ask=True)


def asked(tools: tuple[str, ...] = ("search_rules", "ask_user")) -> AgentResult:
    return AgentResult(Answer(False, "Which case?", ()), 2, tools, asked=True)


def test_asking_when_the_turn_says_to_ask_has_no_problems() -> None:
    assert behaviour_problems(ASKING, asked()) == []


def test_answering_when_the_turn_says_to_ask_is_a_problem() -> None:
    assert behaviour_problems(ASKING, result(answered=True)) == ["did not ask the user"]


def test_refusing_when_the_turn_says_to_ask_is_the_same_problem() -> None:
    assert behaviour_problems(ASKING, result(answered=False)) == ["did not ask the user"]


def test_asking_about_a_question_the_text_covers_is_a_problem() -> None:
    assert behaviour_problems(COVERED, asked()) == ["asked instead of answering"]


def test_asking_about_an_ambiguous_question_that_needs_no_ask_is_a_problem() -> None:
    turn = Turn("text?", "ambiguous", ("a", "b"), ("x", "y"), ("search_rules",))

    assert behaviour_problems(turn, asked()) == ["asked instead of answering"]


def test_asking_about_a_question_the_text_does_not_cover_is_a_problem() -> None:
    assert behaviour_problems(UNCOVERED, asked()) == ["asked instead of refusing"]


def test_an_ask_is_still_checked_for_the_tools_it_had_to_use() -> None:
    assert behaviour_problems(ASKING, asked(tools=("ask_user",))) == ["did not call search_rules"]


def test_the_decision_message_comes_before_the_tool_messages() -> None:
    assert behaviour_problems(COVERED, asked(tools=("ask_user",))) == [
        "asked instead of answering",
        "did not call search_rules",
    ]


# outcome and decision_right


def test_the_outcome_is_asked_answered_or_refused() -> None:
    assert outcome(asked()) == "asked"
    assert outcome(result(answered=True)) == "answered"
    assert outcome(result(answered=False)) == "refused"


def test_the_decision_is_right_when_the_agent_asks_if_the_turn_says_ask() -> None:
    assert decision_right(ASKING, asked())
    assert not decision_right(ASKING, result(answered=True))
    assert not decision_right(ASKING, result(answered=False))


def test_the_decision_is_right_when_it_answers_what_is_covered_and_refuses_what_is_not() -> None:
    assert decision_right(COVERED, result(answered=True))
    assert not decision_right(COVERED, result(answered=False))
    assert decision_right(UNCOVERED, result(answered=False))
    assert not decision_right(UNCOVERED, result(answered=True))


def test_an_ask_is_never_the_right_decision_on_a_turn_that_does_not_say_ask() -> None:
    assert not decision_right(COVERED, asked())
    assert not decision_right(UNCOVERED, asked())
