import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from construction_safety_rag.answer import NOT_COVERED
from construction_safety_rag.bm25 import Hit, Index, search
from construction_safety_rag.chunks import build_chunks
from construction_safety_rag.evalanswers import (
    TOKENS_PER_CALL,
    evaluate_answers,
    run_from_record,
    run_question,
    trace_record,
)
from construction_safety_rag.evalset import Question
from construction_safety_rag.llmcache import CachedLLM
from construction_safety_rag.parser import load_sections
from construction_safety_rag.trace import TraceWriter

CHUNKS = build_chunks(load_sections(Path("data/ecfr"), "2026-12-01"))
INDEX = Index(CHUNKS)
TOP_RAIL = "How high must the top rail of a guardrail be?"
PLANKS = "How wide must a scaffold platform be?"
PIZZA = "How do I bake a pizza?"


def covered(id: str, text: str, kind: str = "answerable") -> Question:
    return Question(id, text, kind, "dev", ("1926.502(b)(1)",), ("42 inches",))


def uncovered(id: str, text: str) -> Question:
    return Question(id, text, "not_covered", "dev")


class CitingLLM:
    """Answers every question citing the first excerpt it was sent, and says what it cost."""

    def __init__(self, tokens: int = 3000) -> None:
        self.calls = 0
        self.last_tokens = 0
        self.tokens = tokens

    def complete(self, system: str, user: str, schema: Mapping[str, Any]) -> str:
        self.calls += 1
        self.last_tokens = self.tokens
        label = user.split("[", 1)[1].split("]", 1)[0]
        return json.dumps({"answered": True, "answer": "42 inches", "citations": [label]})


def cached(tmp_path: Path, inner: CitingLLM | None = None) -> CachedLLM:
    return CachedLLM(inner or CitingLLM(), tmp_path / "cache", "test-model")


# run_question


def test_the_hits_gate_stops_a_question_before_the_model(tmp_path: Path) -> None:
    llm = CitingLLM()
    weak = [Hit(hit.chunk, -5.0) for hit in search(INDEX, TOP_RAIL, 2)]

    run = run_question(
        covered("rail", TOP_RAIL),
        INDEX,
        cached(tmp_path, llm),
        lambda q, k: weak,
        min_hit_score=-2.0,
    )

    assert run.answer.text == NOT_COVERED
    assert not run.called_model
    assert llm.calls == 0


def test_a_question_that_reaches_the_model_is_recorded(tmp_path: Path) -> None:
    llm = cached(tmp_path)

    run = run_question(covered("q", TOP_RAIL), INDEX, llm, None)

    best = search(INDEX, TOP_RAIL, 4)
    assert run.answer.answered
    assert run.answer.problems == ()
    assert run.sent == tuple(hit.chunk.path for hit in best)
    assert run.gate_score == best[0].score
    assert run.called_model
    assert not run.cached
    assert run.tokens == 3000
    assert run.seconds >= 0.0


def test_the_same_question_again_comes_from_the_cache_for_nothing(tmp_path: Path) -> None:
    llm = cached(tmp_path)
    run_question(covered("q", TOP_RAIL), INDEX, llm, None)

    run = run_question(covered("q", TOP_RAIL), INDEX, llm, None)

    assert run.called_model
    assert run.cached
    assert run.tokens == 0


def test_a_question_the_check_refuses_does_not_reach_the_model(tmp_path: Path) -> None:
    inner = CitingLLM()

    run = run_question(uncovered("q", PIZZA), INDEX, cached(tmp_path, inner), None)

    assert not run.answer.answered
    assert run.answer.text == NOT_COVERED
    assert run.sent == ()
    assert not run.called_model
    assert not run.cached
    assert run.tokens == 0
    assert inner.calls == 0
    assert run.gate_score < 7.0


def test_a_refusal_after_a_call_does_not_inherit_its_tokens(tmp_path: Path) -> None:
    llm = cached(tmp_path)
    run_question(covered("a", TOP_RAIL), INDEX, llm, None)

    run = run_question(uncovered("b", PIZZA), INDEX, llm, None)

    assert run.tokens == 0
    assert not run.called_model


def test_a_refusal_after_an_answer_from_the_cache_is_not_from_the_cache(tmp_path: Path) -> None:
    llm = cached(tmp_path)
    run_question(covered("a", TOP_RAIL), INDEX, llm, None)
    assert run_question(covered("a", TOP_RAIL), INDEX, llm, None).cached

    run = run_question(uncovered("b", PIZZA), INDEX, llm, None)

    assert not run.cached


def test_a_retriever_decides_what_is_sent(tmp_path: Path) -> None:
    chosen = [Hit(chunk, 1.0) for chunk in CHUNKS[100:102]]

    run = run_question(
        covered("q", TOP_RAIL), INDEX, cached(tmp_path), lambda question, count: chosen
    )

    assert run.sent == (CHUNKS[100].path, CHUNKS[101].path)
    assert run.answer.citations == (CHUNKS[100].path,)


def test_the_number_of_chunks_sent_is_top_k(tmp_path: Path) -> None:
    run = run_question(covered("q", TOP_RAIL), INDEX, cached(tmp_path), None, top_k=2)

    assert len(run.sent) == 2


def test_a_problem_of_the_answer_is_kept(tmp_path: Path) -> None:
    class Wrong(CitingLLM):
        def complete(self, system: str, user: str, schema: Mapping[str, Any]) -> str:
            super().complete(system, user, schema)
            return json.dumps({"answered": True, "answer": "x", "citations": ["1926.999(z)"]})

    run = run_question(covered("q", TOP_RAIL), INDEX, cached(tmp_path, Wrong()), None)

    assert run.answer.problems == ("it cites sections that were not in the text sent: 1926.999(z)",)


# trace_record


def test_the_trace_line_has_what_is_needed_to_explain_an_answer(tmp_path: Path) -> None:
    run = run_question(covered("top-rail", TOP_RAIL), INDEX, cached(tmp_path), None)

    record = trace_record(run, "bm25", "test-model")

    assert record["id"] == "top-rail"
    assert record["kind"] == "answerable"
    assert record["split"] == "dev"
    assert record["text"] == TOP_RAIL
    assert record["retrieval"] == "bm25"
    assert record["model"] == "test-model"
    assert record["sent"] == list(run.sent)
    assert record["called_model"] is True
    assert record["cached"] is False
    assert record["tokens"] == 3000
    assert record["answered"] is True
    assert record["answer"] == "42 inches"
    assert record["citations"] == [run.sent[0]]
    assert record["problems"] == []
    assert isinstance(record["gate_score"], float)
    json.dumps(record)  # it can be written


# evaluate_answers


def test_the_questions_are_asked_in_order_and_each_is_traced(tmp_path: Path) -> None:
    questions = [covered("a", TOP_RAIL), uncovered("b", PIZZA), covered("c", PLANKS)]
    trace = TraceWriter(tmp_path / "run.jsonl")

    result = evaluate_answers(
        questions, INDEX, cached(tmp_path), None, retrieval="bm25", max_tokens=100_000, trace=trace
    )

    lines = (tmp_path / "run.jsonl").read_text(encoding="utf-8").splitlines()
    assert [run.question.id for run in result.runs] == ["a", "b", "c"]
    assert [json.loads(line)["id"] for line in lines] == ["a", "b", "c"]
    assert not result.stopped_early


def test_without_a_trace_nothing_is_written(tmp_path: Path) -> None:
    evaluate_answers(
        [covered("a", TOP_RAIL)], INDEX, cached(tmp_path), None, retrieval="bm25", max_tokens=10**6
    )

    assert list(tmp_path.glob("*.jsonl")) == []


def test_the_run_stops_before_the_budget_would_be_passed(tmp_path: Path) -> None:
    questions = [covered("a", TOP_RAIL), covered("b", PLANKS), covered("c", TOP_RAIL + " ")]
    trace = TraceWriter(tmp_path / "run.jsonl")

    result = evaluate_answers(
        questions,
        INDEX,
        cached(tmp_path),
        None,
        retrieval="bm25",
        max_tokens=TOKENS_PER_CALL,
        trace=trace,
    )

    assert [run.question.id for run in result.runs] == ["a"]
    assert result.stopped_early
    assert len((tmp_path / "run.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_a_budget_for_exactly_the_calls_that_fit_does_not_stop_the_run(tmp_path: Path) -> None:
    questions = [covered("a", TOP_RAIL), covered("b", PLANKS)]

    result = evaluate_answers(
        questions,
        INDEX,
        cached(tmp_path, CitingLLM(tokens=1000)),
        None,
        retrieval="bm25",
        max_tokens=TOKENS_PER_CALL + 1000,
    )

    assert len(result.runs) == 2
    assert not result.stopped_early


def test_a_second_run_continues_where_the_first_stopped(tmp_path: Path) -> None:
    questions = [covered("a", TOP_RAIL), covered("b", PLANKS)]
    inner = CitingLLM()
    first = evaluate_answers(
        questions,
        INDEX,
        cached(tmp_path, inner),
        None,
        retrieval="bm25",
        max_tokens=TOKENS_PER_CALL,
    )

    second = evaluate_answers(
        questions,
        INDEX,
        cached(tmp_path, inner),
        None,
        retrieval="bm25",
        max_tokens=TOKENS_PER_CALL,
    )

    assert len(first.runs) == 1
    assert [run.question.id for run in second.runs] == ["a", "b"]
    assert second.runs[0].cached
    assert not second.runs[1].cached
    assert inner.calls == 2


def test_answers_from_the_cache_and_refusals_do_not_use_the_budget(tmp_path: Path) -> None:
    evaluate_answers(
        [covered("a", TOP_RAIL)], INDEX, cached(tmp_path), None, retrieval="bm25", max_tokens=10**6
    )
    questions = [
        uncovered("x", PIZZA),
        covered("a", TOP_RAIL),
        uncovered("y", PIZZA),
        covered("again", TOP_RAIL),
    ]

    result = evaluate_answers(
        questions,
        INDEX,
        cached(tmp_path),
        None,
        retrieval="bm25",
        max_tokens=TOKENS_PER_CALL,
    )

    assert len(result.runs) == 4
    assert not result.stopped_early
    assert sum(run.tokens for run in result.runs) == 0


def test_a_budget_of_zero_asks_nothing(tmp_path: Path) -> None:
    inner = CitingLLM()

    result = evaluate_answers(
        [covered("a", TOP_RAIL)],
        INDEX,
        cached(tmp_path, inner),
        None,
        retrieval="bm25",
        max_tokens=0,
    )

    assert result.runs == ()
    assert result.stopped_early
    assert inner.calls == 0


def test_no_questions_is_an_empty_run(tmp_path: Path) -> None:
    result = evaluate_answers([], INDEX, cached(tmp_path), None, retrieval="bm25", max_tokens=0)

    assert result.runs == ()
    assert not result.stopped_early


def test_an_error_of_the_model_stops_the_run_and_keeps_what_was_done(tmp_path: Path) -> None:
    from construction_safety_rag.llm import LLMError

    class FailsOnTheSecond(CitingLLM):
        def complete(self, system: str, user: str, schema: Mapping[str, Any]) -> str:
            if self.calls == 1:
                raise LLMError("Groq's rate limit is reached")
            return super().complete(system, user, schema)

    trace = TraceWriter(tmp_path / "run.jsonl")

    evaluation = evaluate_answers(
        [covered("a", TOP_RAIL), covered("b", PLANKS)],
        INDEX,
        cached(tmp_path, FailsOnTheSecond()),
        None,
        retrieval="bm25",
        max_tokens=10**6,
        trace=trace,
    )

    assert [run.question.id for run in evaluation.runs] == ["a"]
    assert evaluation.stopped_early
    assert evaluation.error == "Groq's rate limit is reached"
    assert len((tmp_path / "run.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_a_pause_follows_each_call_that_reached_the_model(tmp_path: Path) -> None:
    waits: list[float] = []

    evaluate_answers(
        [covered("a", TOP_RAIL), uncovered("b", PIZZA), covered("c", PLANKS)],
        INDEX,
        cached(tmp_path),
        None,
        retrieval="bm25",
        max_tokens=10**6,
        pause=30.0,
        sleep=waits.append,
    )

    assert waits == [30.0, 30.0]  # not after the pizza question, which the gate settled


def test_no_pause_follows_an_answer_from_the_cache(tmp_path: Path) -> None:
    questions = [covered("a", TOP_RAIL)]
    evaluate_answers(questions, INDEX, cached(tmp_path), None, retrieval="bm25", max_tokens=10**6)
    waits: list[float] = []

    evaluate_answers(
        questions,
        INDEX,
        cached(tmp_path),
        None,
        retrieval="bm25",
        max_tokens=10**6,
        pause=30.0,
        sleep=waits.append,
    )

    assert waits == []


def test_a_run_is_rebuilt_from_its_trace_line(tmp_path: Path) -> None:
    question = covered("a", TOP_RAIL)
    run = run_question(question, INDEX, cached(tmp_path), None)
    record = json.loads(json.dumps(trace_record(run, "bm25", "test-model")))

    rebuilt = run_from_record(record, {"a": question})

    assert rebuilt.question == question
    assert rebuilt.answer == run.answer
    assert rebuilt.sent == run.sent
    assert rebuilt.called_model == run.called_model
    assert rebuilt.tokens == run.tokens
    assert rebuilt.gate_score == pytest.approx(run.gate_score, abs=0.001)


def test_a_trace_line_of_an_unknown_question_is_an_error(tmp_path: Path) -> None:
    run = run_question(covered("a", TOP_RAIL), INDEX, cached(tmp_path), None)
    record = trace_record(run, "bm25", "test-model")

    with pytest.raises(KeyError):
        run_from_record(record, {})
