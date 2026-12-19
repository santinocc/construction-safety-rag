"""Running the agent cases: the turns of each case in order, with the memory kept between them.

Like the answer evaluation, a run has a budget of tokens, a pause between real calls, a cache
(a run that stops continues where it was) and a trace of every turn.
"""

import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from construction_safety_rag.agent import MAX_STEPS, AgentResult, run_agent
from construction_safety_rag.agentcases import Case, Turn
from construction_safety_rag.agentmetrics import behaviour_problems
from construction_safety_rag.agenttools import ChecklistItem, ToolBox
from construction_safety_rag.answer import Answer, Retriever
from construction_safety_rag.bm25 import Index
from construction_safety_rag.evalanswers import TOKENS_PER_CALL
from construction_safety_rag.llm import LLMError
from construction_safety_rag.llmcache import CachedChat
from construction_safety_rag.memory import remember
from construction_safety_rag.trace import TraceWriter

DEFAULT_MEMORY = 4  # turns remembered, as in `csrag agent`


@dataclass(frozen=True)
class TurnRun:
    """One turn of a case: what the agent did, and what it took."""

    case: str
    number: int  # the turn's place in the case, from 1
    turn: Turn
    result: AgentResult
    model_calls: int  # calls that really reached the model
    cached_calls: int  # calls answered from the cache
    tokens: int  # tokens the real calls used
    seconds: float


@dataclass(frozen=True)
class AgentEvaluation:
    runs: tuple[TurnRun, ...]
    stopped_early: bool  # some turns were not asked: the budget was passed or the model failed
    error: str | None = None  # why the model could not go on, if that is why it stopped


def run_case(
    case: Case,
    chat: CachedChat,
    index: Index,
    retrieve: Retriever | None,
    max_steps: int = MAX_STEPS,
    memory: int = DEFAULT_MEMORY,
) -> Iterator[TurnRun]:
    """Asks the turns of a case in order, giving each TurnRun as soon as its turn is done.

    The agent remembers the earlier turns of the case (up to `memory`). A new ToolBox is made for
    each turn, so a citation counts only if a tool showed that section in that turn.
    """
    history: list[dict[str, str]] = []
    for number, turn in enumerate(case.turns, start=1):
        calls, hits, tokens = chat.calls, chat.hits, chat.tokens
        started = time.monotonic()
        result = run_agent(turn.text, chat, ToolBox(index, retrieve), history, max_steps)
        yield TurnRun(
            case=case.id,
            number=number,
            turn=turn,
            result=result,
            model_calls=chat.calls - calls - (chat.hits - hits),
            cached_calls=chat.hits - hits,
            tokens=chat.tokens - tokens,
            seconds=time.monotonic() - started,
        )
        history = remember(history, turn.text, result.answer, memory)


def trace_record(run: TurnRun, retrieval: str, model: str) -> dict[str, object]:
    """The line of the trace for one turn."""
    answer = run.result.answer
    return {
        "case": run.case,
        "turn": run.number,
        "text": run.turn.text,
        "retrieval": retrieval,
        "model": model,
        "answered": answer.answered,
        "asked": run.result.asked,
        "items": [{"text": item.text, "citation": item.citation} for item in run.result.items],
        "answer": answer.text,
        "citations": list(answer.citations),
        "problems": list(answer.problems),
        "steps": run.result.steps,
        "tools": list(run.result.tools),
        "model_calls": run.model_calls,
        "cached_calls": run.cached_calls,
        "tokens": run.tokens,
        "seconds": round(run.seconds, 3),
    }


def run_from_record(record: Mapping[str, Any], cases: Mapping[str, Case]) -> TurnRun:
    """The reverse of `trace_record`: a TurnRun from a line of the trace.

    The turn comes from `cases` (by case id and turn number), so a report uses the checks as they
    are now. Raises KeyError for a case that is not there, and IndexError for a turn that is not.
    """
    case = cases[str(record["case"])]
    number = int(record["turn"])
    answer = Answer(
        bool(record["answered"]),
        str(record["answer"]),
        tuple(record["citations"]),
        tuple(record["problems"]),
    )
    return TurnRun(
        case=case.id,
        number=number,
        turn=case.turns[number - 1],
        result=AgentResult(
            answer,
            int(record["steps"]),
            tuple(record["tools"]),
            bool(record.get("asked", False)),
            tuple(ChecklistItem(i["text"], i["citation"]) for i in record.get("items", [])),
        ),
        model_calls=int(record["model_calls"]),
        cached_calls=int(record["cached_calls"]),
        tokens=int(record["tokens"]),
        seconds=float(record["seconds"]),
    )


def evaluate_agent(
    cases: Sequence[Case],
    chat: CachedChat,
    index: Index,
    retrieve: Retriever | None,
    *,
    retrieval: str,
    max_tokens: int,
    trace: TraceWriter | None = None,
    max_steps: int = MAX_STEPS,
    memory: int = DEFAULT_MEMORY,
) -> AgentEvaluation:
    """Runs the cases in order and stops, without asking more, before the budget would be passed.

    Before each turn the run checks whether one more call (about TOKENS_PER_CALL) would pass
    `max_tokens`. A run that stops is run again, and the cache makes the second run continue
    where the first stopped: a case that was cut in the middle starts again, with its finished
    turns answered from the cache for nothing. If the model fails (for example a daily limit) the
    run stops with the reason in `error`. Each turn is added to the trace as soon as it is done.
    """
    runs: list[TurnRun] = []
    spent = 0
    for case in cases:
        turns = run_case(case, chat, index, retrieve, max_steps, memory)
        while True:
            if spent + TOKENS_PER_CALL > max_tokens:
                return AgentEvaluation(tuple(runs), stopped_early=True)
            try:
                run = next(turns)
            except StopIteration:
                break
            except LLMError as error:
                return AgentEvaluation(tuple(runs), stopped_early=True, error=str(error))
            spent += run.tokens
            runs.append(run)
            if trace is not None:
                trace.write(trace_record(run, retrieval, chat.model))
    return AgentEvaluation(tuple(runs), stopped_early=False)


def behaviour_of(run: TurnRun) -> list[str]:
    """What went wrong in a turn, from `behaviour_problems`."""
    return behaviour_problems(run.turn, run.result)
