from construction_safety_rag.agent import AgentResult
from construction_safety_rag.agentcases import Turn
from construction_safety_rag.agenteval import TurnRun
from construction_safety_rag.agentreport import format_agent_summary, format_turns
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
