"""The agent next to the plain pipeline: the same turns asked with `csrag ask`'s way of answering.

The plain pipeline has no tools and no memory: it searches once with the text of the turn and
answers. A turn that only makes sense after the one before it is a harder question for it, and
that is part of what the agent is for.
"""

import time
from collections.abc import Callable, Sequence

from construction_safety_rag.agenteval import TurnRun
from construction_safety_rag.agentmetrics import decision_right, outcome
from construction_safety_rag.answer import Retriever, hit_gate
from construction_safety_rag.answermetrics import expected_cited, facts_found, refusal_correct
from construction_safety_rag.bm25 import Index
from construction_safety_rag.evalanswers import AnswerRun, run_question
from construction_safety_rag.evalretrieval import format_count
from construction_safety_rag.evalset import COVERED, Question
from construction_safety_rag.llmcache import CachedLLM


def ask_plain(
    runs: Sequence[TurnRun],
    split: str,
    index: Index,
    llm: CachedLLM,
    retrieve: Retriever | None,
    retrieval: str,
    pause: float = 0.0,
    sleep: Callable[[float], None] = time.sleep,
) -> list[AnswerRun]:
    """Asks each turn of the agent's runs as a single question, in the same order.

    The question is named "<case>#<turn number>", as in the agent report. After each call that
    really reached the model the run waits `pause` seconds, as the other evaluations do.
    """
    answers = []
    for run in runs:
        turn = run.turn
        question = Question(
            f"{run.case}#{run.number}",
            turn.text,
            turn.kind,
            split,
            turn.expected_sections,
            turn.key_facts,
        )
        answer = run_question(question, index, llm, retrieve, min_hit_score=hit_gate(retrieval))
        answers.append(answer)
        if answer.called_model and not answer.cached:
            sleep(pause)
    return answers


def format_side_by_side(agent: Sequence[TurnRun], plain: Sequence[AnswerRun]) -> str:
    """The agent and the plain pipeline on the same turns, as counts with their 95% intervals.

    `agent` and `plain` have the same turns in the same order. The facts and the sections are
    counted over the turns the text covers only (not the turns where the agent had to ask), and
    the decision is right when the agent asks if the turn says so, else answers if the text covers
    it and refuses if it does not. The plain pipeline cannot ask: it is right on a turn where the
    agent must ask when it answers. The cost is what this run spent:
    an answer from the cache counts 0.
    """
    pairs = list(zip(agent, plain, strict=True))
    covered = [
        (run, other) for run, other in pairs if run.turn.kind in COVERED and not run.turn.ask
    ]
    right_agent = sum(decision_right(run.turn, run.result) for run, _ in pairs)
    right_plain = sum(refusal_correct(run.turn.kind, other.answer.answered) for run, other in pairs)
    facts_agent = sum(
        facts_found(run.result.answer.text, run.turn.key_facts) == len(run.turn.key_facts)
        for run, _ in covered
    )
    facts_plain = sum(
        facts_found(other.answer.text, run.turn.key_facts) == len(run.turn.key_facts)
        for run, other in covered
    )
    cited_agent = sum(
        expected_cited(run.result.answer.citations, run.turn.expected_sections)
        == len(run.turn.expected_sections)
        for run, _ in covered
    )
    cited_plain = sum(
        expected_cited(other.answer.citations, run.turn.expected_sections)
        == len(run.turn.expected_sections)
        for run, other in covered
    )
    turns = len(pairs)
    calls_plain = sum(other.called_model and not other.cached for other in plain)
    return "\n".join(
        [
            f"agent and plain ask on the same {turns} turns:",
            f"  decision right: agent {format_count(right_agent, turns)}, "
            f"plain {format_count(right_plain, turns)}",
            f"  every key fact found (covered turns): "
            f"agent {format_count(facts_agent, len(covered))}, "
            f"plain {format_count(facts_plain, len(covered))}",
            f"  every expected section cited (covered turns): "
            f"agent {format_count(cited_agent, len(covered))}, "
            f"plain {format_count(cited_plain, len(covered))}",
            f"  model calls in this run: agent {sum(run.model_calls for run in agent)}, "
            f"plain {calls_plain}",
            f"  tokens in this run: agent {sum(run.tokens for run in agent)}, "
            f"plain {sum(other.tokens for other in plain)}",
        ]
    )


def _outcome(done: str, right: bool) -> str:
    """ "answered ok", "asked WRONG" and so on: what was done, and whether it was right."""
    return f"{done} {'ok' if right else 'WRONG'}"


def format_turn_by_turn(agent: Sequence[TurnRun], plain: Sequence[AnswerRun]) -> str:
    """One line for each turn: what the agent did and what the plain pipeline did, side by side.

    The plain pipeline says "gate" when a gate stopped the turn before the model was asked.
    """
    width = max((len(f"{run.case}#{run.number}") for run in agent), default=0)
    lines = []
    for run, other in zip(agent, plain, strict=True):
        kind = run.turn.kind
        gate = " (gate)" if not other.called_model else ""
        plain_done = "answered" if other.answer.answered else "refused"
        lines.append(
            f"{f'{run.case}#{run.number}':<{width}}  {kind:<11}"
            f"  agent {_outcome(outcome(run.result), decision_right(run.turn, run.result)):<15}"
            f"  plain {_outcome(plain_done, refusal_correct(kind, other.answer.answered))}{gate}"
        )
    return "\n".join(lines)
