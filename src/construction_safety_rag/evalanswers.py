"""Asking the model the evaluation questions, with a cache, a token budget and a trace.

The answer comes from `answer_question`, the same code `csrag ask` uses: this module only watches
it (which chunks it sent, whether the model was called, what it cost) and keeps the records.
"""

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from construction_safety_rag.answer import (
    DEFAULT_LEVEL,
    MIN_SCORE,
    NOT_COVERED,
    TOP_K,
    Answer,
    Retriever,
    answer_question,
    hit_gate,
)
from construction_safety_rag.bm25 import Hit, Index, search
from construction_safety_rag.evalset import Question
from construction_safety_rag.llm import LLMError
from construction_safety_rag.llmcache import CachedLLM
from construction_safety_rag.spanish import Translator
from construction_safety_rag.trace import TraceWriter

# What a call to the model costs, about: 4 chunks and the question, and the answer. Used only to
# stop before the budget would be passed.
TOKENS_PER_CALL = 2000


@dataclass(frozen=True)
class AnswerRun:
    """One question asked: what came back, and what it took."""

    question: Question
    answer: Answer
    sent: tuple[str, ...]  # the paths of the chunks sent to the model, in order
    gate_score: float  # the best BM25 score: what the "not covered" check looked at
    called_model: bool
    cached: bool  # the answer came from the cache
    tokens: int  # tokens the call used (0 from the cache or without a call)
    seconds: float
    searched: str = ""  # the English translation the search used, for a translated question


@dataclass(frozen=True)
class Evaluation:
    runs: tuple[AnswerRun, ...]
    stopped_early: bool  # the rest of the questions was not asked: budget passed or model error
    error: str | None = None  # why the model could not go on, if that is why it stopped


def run_question(
    question: Question,
    index: Index,
    llm: CachedLLM,
    retrieve: Retriever | None,
    top_k: int = TOP_K,
    level: str = DEFAULT_LEVEL,
    min_hit_score: float | None = None,
    system: str | None = None,
    not_covered: str = NOT_COVERED,
    min_score: float = MIN_SCORE,
    translate: Translator | None = None,
) -> AnswerRun:
    """Asks one question the way `csrag ask` does, and records what happened.

    `system`, `not_covered` and `min_score` are those of the jurisdiction or the language (see
    `answer_question`). With `translate`, the question is first translated into English and the
    search uses the translation; the tokens of the translation are counted in `tokens`.
    """
    sent: list[Hit] = []

    def watched(text: str, count: int) -> list[Hit]:
        hits = retrieve(text, count) if retrieve else search(index, text, count)
        sent[:] = hits
        return hits

    started = time.monotonic()
    searched = translate(question.text) if translate else ""
    translation_tokens = translate.tokens if translate else 0
    calls_before = llm.calls
    answer = answer_question(
        question.text,
        index,
        llm,
        top_k,
        min_score,
        retrieve=watched,
        level=level,
        min_hit_score=min_hit_score,
        system=system,
        not_covered=not_covered,
        search_question=searched or None,
    )
    seconds = time.monotonic() - started
    called = llm.calls > calls_before
    best = search(index, searched or question.text, 1)
    return AnswerRun(
        question=question,
        answer=answer,
        sent=tuple(hit.chunk.path for hit in sent),
        gate_score=best[0].score if best else 0.0,
        called_model=called,
        cached=called and llm.last_hit,
        tokens=(llm.last_tokens if called else 0) + translation_tokens,
        seconds=seconds,
        searched=searched,
    )


def trace_record(
    run: AnswerRun, retrieval: str, model: str, level: str = DEFAULT_LEVEL
) -> dict[str, object]:
    """The line of the trace for one question."""
    return {
        "id": run.question.id,
        "kind": run.question.kind,
        "split": run.question.split,
        "text": run.question.text,
        "retrieval": retrieval,
        "model": model,
        "level": level,
        "gate_score": round(run.gate_score, 3),
        "sent": list(run.sent),
        "called_model": run.called_model,
        "cached": run.cached,
        "tokens": run.tokens,
        "seconds": round(run.seconds, 2),
        "searched": run.searched,
        "answered": run.answer.answered,
        "answer": run.answer.text,
        "citations": list(run.answer.citations),
        "problems": list(run.answer.problems),
    }


def evaluate_answers(
    questions: Sequence[Question],
    index: Index,
    llm: CachedLLM,
    retrieve: Retriever | None,
    *,
    retrieval: str,
    max_tokens: int,
    trace: TraceWriter | None = None,
    top_k: int = TOP_K,
    pause: float = 0.0,
    level: str = DEFAULT_LEVEL,
    sleep: Callable[[float], None] = time.sleep,
    system: str | None = None,
    not_covered: str = NOT_COVERED,
    min_score: float = MIN_SCORE,
    translate: Translator | None = None,
) -> Evaluation:
    """Asks the questions in order and stops, without asking more, before the budget is passed.

    `max_tokens` is the most this run may spend. Before each question the run checks whether
    one more call (about TOKENS_PER_CALL) would pass it, and if so stops, even if that question
    would have been answered from the cache for nothing: a run that stops is run again, and the
    cache makes the second run continue where the first stopped. Answers from the cache and
    questions the "not covered" check settles cost nothing, so they never use up the budget. Each
    question is added to the trace as soon as it is answered.

    After each call that really reached the model the run waits `pause` seconds, to stay under the
    free limit of requests and tokens per minute. If the model fails (for example the daily limit
    is reached) the run stops and returns what it has, with the reason in `error`: the questions
    answered so far are in the trace and in the cache.
    """
    runs: list[AnswerRun] = []
    spent = 0
    for question in questions:
        if spent + TOKENS_PER_CALL > max_tokens:
            return Evaluation(tuple(runs), stopped_early=True)
        try:
            run = run_question(
                question,
                index,
                llm,
                retrieve,
                top_k,
                level,
                hit_gate(retrieval),
                system=system,
                not_covered=not_covered,
                min_score=min_score,
                translate=translate,
            )
        except LLMError as error:
            return Evaluation(tuple(runs), stopped_early=True, error=str(error))
        spent += run.tokens
        runs.append(run)
        if trace is not None:
            trace.write(trace_record(run, retrieval, llm.model, level))
        if run.called_model and not run.cached:
            sleep(pause)
    return Evaluation(tuple(runs), stopped_early=False)


def run_from_record(record: Mapping[str, Any], questions: Mapping[str, Question]) -> AnswerRun:
    """The reverse of `trace_record`: an AnswerRun from a line of the trace.

    The question itself comes from `questions` (by its id), because the trace does not keep the
    expected sections and key facts: they may be corrected after a run, and a report should use
    the current ones. Raises KeyError if the id is not among the questions.
    """
    question = questions[str(record["id"])]
    answer = Answer(
        bool(record["answered"]),
        str(record["answer"]),
        tuple(record["citations"]),
        tuple(record["problems"]),
    )
    return AnswerRun(
        question=question,
        answer=answer,
        sent=tuple(record["sent"]),
        gate_score=float(record["gate_score"]),
        called_model=bool(record["called_model"]),
        cached=bool(record["cached"]),
        tokens=int(record["tokens"]),
        seconds=float(record["seconds"]),
        searched=str(record.get("searched", "")),
    )
