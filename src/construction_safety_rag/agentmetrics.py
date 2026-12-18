"""Judging what the agent did in one turn of a case: behaviour, not wording."""

from construction_safety_rag.agent import AgentResult
from construction_safety_rag.agentcases import Turn
from construction_safety_rag.answermetrics import refusal_correct
from construction_safety_rag.evalset import COVERED


def behaviour_problems(turn: Turn, result: AgentResult) -> list[str]:
    """What went wrong in the turn, one message each; no messages mean the behaviour was right.

    In this order, first the decision, with only one of these messages:
    - "did not ask the user", when the turn says the agent must ask and it did not;
    - "asked instead of answering" (a turn the text covers) or "asked instead of refusing" (one it
      does not cover), when the agent asked and the turn does not say it must;
    - "refused a question the text covers", or "answered a question the text does not cover",
      when the agent did the opposite of what the kind of the turn asks (only when it did not ask
      and was not asked to).
    Then:
    - "did not call X" for each tool of `turn.must_use` that the agent never called;
    - "answer problem: P" for each problem the answer itself has (a citation the tools never
      showed, no citations, the step limit).
    """
    problems = []
    if turn.ask and not result.asked:
        problems.append("did not ask the user")
    elif result.asked and not turn.ask:
        problems.append(
            "asked instead of answering" if turn.kind in COVERED else "asked instead of refusing"
        )
    elif not turn.ask and not refusal_correct(turn.kind, result.answer.answered):
        problems.append(
            "refused a question the text covers"
            if turn.kind in COVERED
            else "answered a question the text does not cover"
        )
    problems += [f"did not call {tool}" for tool in turn.must_use if tool not in result.tools]
    problems += [f"answer problem: {problem}" for problem in result.answer.problems]
    return problems


def outcome(result: AgentResult) -> str:
    """What the agent did in the turn: "asked", "answered" or "refused"."""
    if result.asked:
        return "asked"
    return "answered" if result.answer.answered else "refused"


def decision_right(turn: Turn, result: AgentResult) -> bool:
    """Whether the agent did what the turn asks: ask when it says ask, else answer or refuse.

    A turn that must be asked is right only if the agent asked. Any other turn is right only if
    the agent did not ask and answered a question the text covers or refused one it does not.
    """
    if turn.ask:
        return result.asked
    return not result.asked and refusal_correct(turn.kind, result.answer.answered)
