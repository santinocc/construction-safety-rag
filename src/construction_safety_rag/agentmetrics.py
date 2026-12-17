"""Judging what the agent did in one turn of a case: behaviour, not wording."""

from construction_safety_rag.agent import AgentResult
from construction_safety_rag.agentcases import Turn
from construction_safety_rag.answermetrics import refusal_correct
from construction_safety_rag.evalset import COVERED


def behaviour_problems(turn: Turn, result: AgentResult) -> list[str]:
    """What went wrong in the turn, one message each; no messages mean the behaviour was right.

    In this order:
    - "refused a question the text covers", or "answered a question the text does not cover",
      when the agent did the opposite of what the kind of the turn asks;
    - "did not call X" for each tool of `turn.must_use` that the agent never called;
    - "answer problem: P" for each problem the answer itself has (a citation the tools never
      showed, no citations, the step limit).
    """
    problems = []
    if not refusal_correct(turn.kind, result.answer.answered):
        problems.append(
            "refused a question the text covers"
            if turn.kind in COVERED
            else "answered a question the text does not cover"
        )
    problems += [f"did not call {tool}" for tool in turn.must_use if tool not in result.tools]
    problems += [f"answer problem: {problem}" for problem in result.answer.problems]
    return problems
