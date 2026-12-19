from construction_safety_rag.agent import AgentResult
from construction_safety_rag.agentcases import Turn
from construction_safety_rag.agenteval import TurnRun
from construction_safety_rag.agentreport import (
    format_agent_summary,
    format_ask_lines,
    format_checklist_lines,
    format_turns,
)
from construction_safety_rag.agenttools import ChecklistItem
from construction_safety_rag.answer import Answer

COVERED = Turn("a?", "answerable", ("1926.501(b)(1)",), ("6 feet",), ("search_rules",))
UNCOVERED = Turn("b?", "not_covered", (), (), ("search_rules",))


def make_run(
    turn: Turn = COVERED,
    answered: bool = True,
    text: str = "6 feet",
    citations: tuple[str, ...] = ("1926.501(b)(1)",),
    tools: tuple[str, ...] = ("search_rules", "answer"),
    steps: int = 2,
    case: str = "edge",
    number: int = 1,
    model_calls: int = 2,
    cached_calls: int = 0,
    tokens: int = 1000,
) -> TurnRun:
    answer = Answer(answered, text, citations)
    return TurnRun(
        case,
        number,
        turn,
        AgentResult(answer, steps, tools),
        model_calls,
        cached_calls,
        tokens,
        1.0,
    )


def test_a_turn_line_names_the_case_the_outcome_and_what_was_found() -> None:
    line = format_turns([make_run(number=2)])

    assert line.startswith("edge#2")
    assert "answered" in line
    assert "facts 1/1  cited 1/1" in line
    assert "steps 2" in line
    assert "1000 tok" in line


def test_a_turn_the_text_does_not_cover_has_no_facts_to_count() -> None:
    line = format_turns([make_run(UNCOVERED, answered=False, text="not covered", citations=())])

    assert "refused" in line
    assert "facts" not in line


def test_each_behaviour_problem_has_a_line_under_the_turn() -> None:
    lines = format_turns([make_run(answered=False, tools=("answer",))]).splitlines()

    assert lines[1:] == [
        "    - refused a question the text covers",
        "    - did not call search_rules",
    ]


def test_the_summary_counts_the_turns_and_the_cases() -> None:
    runs = [make_run(case="a"), make_run(case="a", number=2), make_run(case="b")]

    assert format_agent_summary(runs).splitlines()[0] == "agent run: 3 turns in 2 cases"


def test_the_summary_counts_the_turns_without_behaviour_problems() -> None:
    runs = [make_run(), make_run(answered=False)]

    assert "turns without behaviour problems: 1/2 (" in format_agent_summary(runs)


def test_facts_and_sections_are_counted_over_the_covered_turns_only() -> None:
    runs = [
        make_run(),
        make_run(text="nothing", citations=()),
        make_run(UNCOVERED, answered=False, text="no", citations=()),
    ]

    summary = format_agent_summary(runs)

    assert "every key fact found (covered turns): 1/2 (" in summary
    assert "every expected section cited (covered turns): 1/2 (" in summary


def test_the_summary_gives_the_mean_steps_and_the_cost() -> None:
    runs = [
        make_run(steps=1, model_calls=1, tokens=500),
        make_run(steps=4, model_calls=3, cached_calls=2, tokens=1500),
    ]

    summary = format_agent_summary(runs)

    assert "steps: 2.5 on average" in summary
    assert "model calls 4, from the cache 2; 2000 tokens, 2 s" in summary


def test_a_summary_of_no_runs_does_not_fail() -> None:
    assert "agent run: 0 turns in 0 cases" in format_agent_summary([])


# asking

ASKING = Turn("c?", "ambiguous", ("a", "b"), ("x", "y"), ("search_rules",), ask=True)


def make_ask(turn: Turn = ASKING, text: str = "Which case?", number: int = 1) -> TurnRun:
    return TurnRun(
        "height",
        number,
        turn,
        AgentResult(Answer(False, text, ()), 2, ("search_rules", "ask_user"), asked=True),
        2,
        0,
        1000,
        1.0,
    )


def test_a_turn_that_ended_in_a_question_says_asked_and_has_no_facts_to_count() -> None:
    line = format_turns([make_ask()])

    assert " asked " in line
    assert "facts" not in line


def test_a_turn_where_the_agent_had_to_ask_is_not_counted_in_facts_or_sections() -> None:
    summary = format_agent_summary([make_ask(), make_run(number=2)])

    assert "every key fact found (covered turns): 1/1" in summary
    assert "every expected section cited (covered turns): 1/1" in summary


def test_the_ask_lines_count_the_asks_where_they_were_needed_and_where_they_were_not() -> None:
    runs = [
        make_ask(number=1),  # had to ask, asked
        make_ask(ASKING, number=2),  # had to ask, asked
        make_run(number=3),  # answered
        make_ask(COVERED, number=4),  # asked about a covered question: too many
        make_run(UNCOVERED, answered=False, text="no", citations=(), number=5),
        make_ask(UNCOVERED, number=6),  # asked instead of refusing
    ]

    assert format_ask_lines(runs) == [
        "  asked when it had to: 2/2 (34%-100%)",
        "  asked when it should not: 2/4 (15%-85%)",
        "  asked on turns the text does not cover: 1/2 (9%-91%)",
    ]


def test_without_turns_that_must_ask_that_line_is_left_out() -> None:
    lines = format_ask_lines([make_run(), make_run(UNCOVERED, answered=False, citations=())])

    assert lines == [
        "  asked when it should not: 0/2 (0%-66%)",
        "  asked on turns the text does not cover: 0/1 (0%-79%)",
    ]


def test_the_ask_lines_of_no_turns_do_not_fail() -> None:
    assert format_ask_lines([]) == [
        "  asked when it should not: 0/0 (0%-100%)",
        "  asked on turns the text does not cover: 0/0 (0%-100%)",
    ]


def test_the_summary_shows_the_ask_lines_after_the_behaviour_line() -> None:
    lines = format_agent_summary([make_run()]).splitlines()

    assert lines[1].startswith("  turns without behaviour problems")
    assert lines[2] == "  asked when it should not: 0/1 (0%-79%)"


# checklists

LISTING = Turn(
    "l?", "answerable", ("1926.502(b)(1)",), ("42 inches",), ("search_rules", "build_checklist")
)


def make_list(
    turn: Turn = LISTING,
    items: tuple[ChecklistItem, ...] = (ChecklistItem("Top rail 42 inches", "1926.502(b)(1)"),),
    problems: tuple[str, ...] = (),
    number: int = 1,
) -> TurnRun:
    answer = Answer(
        True, "Rails\n- Top rail 42 inches (1926.502(b)(1))", ("1926.502(b)(1)",), problems
    )
    result = AgentResult(answer, 2, ("search_rules", "build_checklist"), items=items)
    return TurnRun("list", number, turn, result, 2, 0, 1000, 1.0)


def test_the_checklist_lines_count_the_checklists_built_when_asked_and_when_not() -> None:
    runs = [
        make_list(number=1),  # asked for, built
        make_run(LISTING, number=2),  # asked for, answered in text
        make_run(number=3),  # not asked for, answered
        make_list(COVERED, number=4),  # built when nobody asked
    ]

    assert format_checklist_lines(runs)[:2] == [
        "  built a checklist when asked: 1/2 (9%-91%)",
        "  built a checklist when not asked: 1/2 (9%-91%)",
    ]


def test_the_checklist_lines_count_the_items_with_a_problem() -> None:
    items = (ChecklistItem("a", "1926.502(b)(1)"), ChecklistItem("b", ""), ChecklistItem("c", "x"))
    problems = ("item 2 has no citation", "item 3 cites a section that the tools did not show: x")
    runs = [make_list(items=items, problems=problems), make_list(number=2)]

    assert format_checklist_lines(runs)[-1] == "  checklist items with a problem: 2/4 (15%-85%)"


def test_without_checklists_the_asked_line_and_the_items_line_are_left_out() -> None:
    assert format_checklist_lines([make_run()]) == [
        "  built a checklist when not asked: 0/1 (0%-79%)",
    ]


def test_the_checklist_lines_of_no_turns_do_not_fail() -> None:
    assert format_checklist_lines([]) == ["  built a checklist when not asked: 0/0 (0%-100%)"]


def test_a_checklist_turn_has_its_facts_and_sections_counted_like_an_answer() -> None:
    line = format_turns([make_list()])

    assert "answered" in line and "cited 1/1" in line
    assert "facts 1/1" in line


def test_the_summary_shows_the_checklist_lines_after_the_ask_lines() -> None:
    lines = format_agent_summary([make_run()]).splitlines()

    assert lines[4] == "  built a checklist when not asked: 0/1 (0%-79%)"
