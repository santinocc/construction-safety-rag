import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from construction_safety_rag.agent import AgentResult
from construction_safety_rag.agentcases import Turn
from construction_safety_rag.agentcompare import ask_plain, format_side_by_side, format_turn_by_turn
from construction_safety_rag.agenteval import TurnRun
from construction_safety_rag.answer import Answer
from construction_safety_rag.bm25 import Index
from construction_safety_rag.chunks import build_chunks
from construction_safety_rag.evalanswers import AnswerRun
from construction_safety_rag.evalset import Question
from construction_safety_rag.llmcache import CachedLLM
from construction_safety_rag.parser import load_sections

INDEX = Index(build_chunks(load_sections(Path("data/ecfr"), "2026-12-01")))
COVERED = Turn(
    "How high must the top rail of a guardrail be?",
    "answerable",
    ("1926.502(b)(1)",),
    ("42 inches",),
    ("search_rules",),
)
UNCOVERED = Turn("How do I bake a pizza?", "not_covered", (), (), ("search_rules",))


def agent_run(
    turn: Turn = COVERED,
    answered: bool = True,
    text: str = "42 inches",
    citations: tuple[str, ...] = ("1926.502(b)(1)",),
    model_calls: int = 3,
    tokens: int = 3000,
    number: int = 1,
) -> TurnRun:
    answer = Answer(answered, text, citations)
    return TurnRun("case", number, turn, AgentResult(answer, 2, ()), model_calls, 0, tokens, 1.0)


def plain_run(
    turn: Turn = COVERED,
    answered: bool = True,
    text: str = "42 inches",
    citations: tuple[str, ...] = ("1926.502(b)(1)",),
    called_model: bool = True,
    cached: bool = False,
    tokens: int = 1000,
) -> AnswerRun:
    question = Question(
        "case#1", turn.text, turn.kind, "dev", turn.expected_sections, turn.key_facts
    )
    answer = Answer(answered, text, citations)
    return AnswerRun(question, answer, (), 9.0, called_model, cached, tokens, 1.0)


class CitingLLM:
    def __init__(self) -> None:
        self.calls = 0
        self.last_tokens = 0

    def complete(self, system: str, user: str, schema: Mapping[str, Any]) -> str:
        self.calls += 1
        self.last_tokens = 1200
        label = user.split("[", 1)[1].split("]", 1)[0]
        return json.dumps({"answered": True, "answer": "42 inches", "citations": [label]})


# ask_plain


def test_each_turn_is_asked_as_a_single_question_in_order(tmp_path: Path) -> None:
    runs = [agent_run(number=1), agent_run(UNCOVERED, number=2)]
    llm = CachedLLM(CitingLLM(), tmp_path, "m")

    answers = ask_plain(runs, "dev", INDEX, llm, None, "bm25", sleep=lambda seconds: None)

    assert [answer.question.id for answer in answers] == ["case#1", "case#2"]
    assert answers[0].question.text == COVERED.text
    assert answers[0].question.expected_sections == ("1926.502(b)(1)",)
    assert answers[0].answer.answered
    assert not answers[1].called_model


def test_it_waits_only_after_a_call_that_reached_the_model(tmp_path: Path) -> None:
    runs = [agent_run(number=1), agent_run(UNCOVERED, number=2)]
    llm = CachedLLM(CitingLLM(), tmp_path, "m")
    waits: list[float] = []

    ask_plain(runs, "dev", INDEX, llm, None, "bm25", pause=7.0, sleep=waits.append)
    ask_plain(runs, "dev", INDEX, llm, None, "bm25", pause=7.0, sleep=waits.append)

    assert waits == [7.0]


# format_side_by_side


def test_the_summary_says_how_many_turns_were_compared() -> None:
    text = format_side_by_side([agent_run()], [plain_run()])

    assert text.splitlines()[0] == "agent and plain ask on the same 1 turns:"


def test_the_decisions_are_counted_for_each_side() -> None:
    agent = [agent_run(), agent_run(UNCOVERED, answered=True)]
    plain = [plain_run(), plain_run(UNCOVERED, answered=False)]

    text = format_side_by_side(agent, plain)

    assert "decision right: agent 1/2 (" in text
    assert "plain 2/2 (" in text


def test_facts_and_sections_are_counted_over_the_covered_turns_only() -> None:
    agent = [agent_run(), agent_run(text="nothing", citations=()), agent_run(UNCOVERED)]
    plain = [plain_run(), plain_run(), plain_run(UNCOVERED, answered=False)]

    text = format_side_by_side(agent, plain)

    assert "every key fact found (covered turns): agent 1/2 (" in text
    assert "plain 2/2 (" in text
    assert "every expected section cited (covered turns): agent 1/2 (" in text


def test_the_plain_answer_is_judged_with_the_facts_of_the_turn() -> None:
    plain = [plain_run(text="no number here", citations=())]

    text = format_side_by_side([agent_run()], plain)

    assert "agent 1/1 (" in text.splitlines()[2]
    assert "plain 0/1 (" in text.splitlines()[2]


def test_the_cost_counts_what_this_run_spent() -> None:
    agent = [agent_run(model_calls=3, tokens=3000), agent_run(model_calls=2, tokens=2000)]
    plain = [plain_run(tokens=1000), plain_run(cached=True, tokens=0)]

    text = format_side_by_side(agent, plain)

    assert "model calls in this run: agent 5, plain 1" in text
    assert "tokens in this run: agent 5000, plain 1000" in text


def test_no_turns_do_not_fail() -> None:
    assert "same 0 turns" in format_side_by_side([], [])


# format_turn_by_turn


def test_each_turn_shows_what_both_sides_did() -> None:
    agent = [agent_run(), agent_run(UNCOVERED, answered=True, number=2)]
    plain = [plain_run(answered=False, called_model=False), plain_run(UNCOVERED, answered=False)]

    lines = format_turn_by_turn(agent, plain).splitlines()

    assert lines[0].startswith("case#1")
    assert "agent answered ok" in lines[0]
    assert "plain refused WRONG (gate)" in lines[0]
    assert "agent answered WRONG" in lines[1]
    assert lines[1].endswith("plain refused ok")


def test_no_turns_give_no_lines() -> None:
    assert format_turn_by_turn([], []) == ""


# asking

ASKING = Turn("At what height?", "ambiguous", ("a", "b"), ("x", "y"), ("search_rules",), ask=True)


def ask_run(number: int = 1) -> TurnRun:
    result = AgentResult(Answer(False, "Which case?", ()), 2, ("ask_user",), asked=True)
    return TurnRun("case", number, ASKING, result, 2, 0, 1000, 1.0)


def test_asking_when_the_turn_says_ask_is_a_right_decision_and_is_not_counted_in_facts() -> None:
    agent = [ask_run(), agent_run(number=2)]
    plain = [plain_run(ASKING), plain_run()]

    text = format_side_by_side(agent, plain)

    assert "decision right: agent 2/2 (34%-100%), plain 2/2 (34%-100%)" in text
    assert "every key fact found (covered turns): agent 1/1" in text


def test_the_turn_by_turn_line_says_asked_for_an_ask() -> None:
    lines = format_turn_by_turn([ask_run()], [plain_run(ASKING)]).splitlines()

    assert "agent asked ok" in lines[0]
    assert "plain answered ok" in lines[0]


def test_asking_on_a_turn_that_did_not_say_ask_is_wrong() -> None:
    wrong = TurnRun(
        "case",
        1,
        UNCOVERED,
        AgentResult(Answer(False, "Which?", ()), 1, ("ask_user",), asked=True),
        1,
        0,
        100,
        1.0,
    )

    line = format_turn_by_turn([wrong], [plain_run(UNCOVERED, answered=False)])

    assert "agent asked WRONG" in line
