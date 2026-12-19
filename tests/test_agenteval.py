import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from construction_safety_rag.agentcases import Case, Turn
from construction_safety_rag.agenteval import (
    AgentEvaluation,
    evaluate_agent,
    run_case,
    run_from_record,
    trace_record,
)
from construction_safety_rag.bm25 import Index
from construction_safety_rag.chunks import build_chunks
from construction_safety_rag.llm import ChatReply, LLMError, ToolCall
from construction_safety_rag.llmcache import CachedChat
from construction_safety_rag.parser import load_sections
from construction_safety_rag.trace import TraceWriter

INDEX = Index(build_chunks(load_sections(Path("data/ecfr"), "2026-12-01")))
RAIL = Turn(
    "How high must the top rail of a guardrail be?",
    "answerable",
    ("1926.502(b)(1)",),
    ("42 inches",),
    ("search_rules",),
)
TYPO = Turn(
    "And the midrail?", "answerable", ("1926.502(b)(2)",), ("21 inches",), ("search_rules",)
)
PIZZA = Turn("How do I bake a pizza?", "not_covered", (), (), ("search_rules",))


def search(query: str, id: str = "s1") -> ToolCall:
    return ToolCall(id, "search_rules", json.dumps({"query": query}))


def final(text: str, citations: list[str], answered: bool = True) -> ToolCall:
    return ToolCall(
        "a1", "answer", json.dumps({"answered": answered, "answer": text, "citations": citations})
    )


class Script:
    """Plays the replies in order, and says each call used 100 tokens."""

    last_tokens = 100

    def __init__(self, *replies: ChatReply | Exception) -> None:
        self.replies = list(replies)
        self.seen: list[list[dict[str, Any]]] = []

    def chat(
        self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]]
    ) -> ChatReply:
        self.seen.append([dict(m) for m in messages])
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def two_turns() -> Script:
    return Script(
        ChatReply("", (search("top rail height"),)),
        ChatReply("", (final("42 inches.", ["1926.502(b)(1)"]),)),
        ChatReply("", (search("midrail height"),)),
        ChatReply("", (final("21 inches.", ["1926.502(b)(2)"]),)),
    )


def chat_for(tmp_path: Path, script: Script, **kwargs: Any) -> CachedChat:
    return CachedChat(script, tmp_path / "cache", "test-model", **kwargs)


# run_case


def test_the_turns_of_a_case_come_in_order_with_what_each_cost(tmp_path: Path) -> None:
    case = Case("rails", "dev", (RAIL, TYPO))

    first, second = run_case(case, chat_for(tmp_path, two_turns()), INDEX, None)

    assert (first.case, first.number, second.number) == ("rails", 1, 2)
    assert first.result.answer.text == "42 inches."
    assert first.result.tools == ("search_rules", "answer")
    assert (first.model_calls, first.cached_calls, first.tokens) == (2, 0, 200)
    assert second.result.answer.text == "21 inches."


def test_the_second_turn_is_asked_with_the_memory_of_the_first(tmp_path: Path) -> None:
    script = two_turns()

    list(run_case(Case("rails", "dev", (RAIL, TYPO)), chat_for(tmp_path, script), INDEX, None))

    third_call = [m["content"] for m in script.seen[2]][1:]
    assert third_call == [RAIL.text, "42 inches.\n(Sources: 1926.502(b)(1))", TYPO.text]


def test_a_memory_of_zero_asks_each_turn_alone(tmp_path: Path) -> None:
    script = two_turns()

    list(
        run_case(
            Case("rails", "dev", (RAIL, TYPO)), chat_for(tmp_path, script), INDEX, None, memory=0
        )
    )

    assert [m["content"] for m in script.seen[2]][1:] == [TYPO.text]


def test_a_second_run_is_answered_from_the_cache_for_nothing(tmp_path: Path) -> None:
    case = Case("rails", "dev", (RAIL,))
    script = Script(
        ChatReply("", (search("top rail height"),)),
        ChatReply("", (final("42 inches.", ["1926.502(b)(1)"]),)),
    )
    chat = chat_for(tmp_path, script)
    list(run_case(case, chat, INDEX, None))

    (again,) = run_case(case, chat, INDEX, None)

    assert (again.model_calls, again.cached_calls, again.tokens) == (0, 2, 0)


# evaluate_agent


def test_every_turn_of_every_case_is_run_and_traced(tmp_path: Path) -> None:
    script = Script(
        ChatReply("", (search("top rail height"),)),
        ChatReply("", (final("42 inches.", ["1926.502(b)(1)"]),)),
        ChatReply("", (search("pizza"),)),
        ChatReply("", (final("not covered", [], answered=False),)),
    )
    cases = [Case("rail", "dev", (RAIL,)), Case("pizza", "dev", (PIZZA,))]
    trace = tmp_path / "trace.jsonl"

    result = evaluate_agent(
        cases,
        chat_for(tmp_path, script),
        INDEX,
        None,
        retrieval="bm25",
        max_tokens=100_000,
        trace=TraceWriter(trace),
    )

    assert not result.stopped_early and result.error is None
    assert [(run.case, run.number) for run in result.runs] == [("rail", 1), ("pizza", 1)]
    lines = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    assert [line["case"] for line in lines] == ["rail", "pizza"]
    assert lines[0]["tools"] == ["search_rules", "answer"] and lines[0]["retrieval"] == "bm25"
    assert lines[0]["model"] == "test-model" and lines[0]["tokens"] == 200


def test_the_run_stops_before_the_budget_would_be_passed(tmp_path: Path) -> None:
    script = Script(
        ChatReply("", (search("top rail height"),)),
        ChatReply("", (final("42 inches.", ["1926.502(b)(1)"]),)),
    )
    case = Case("rails", "dev", (RAIL, TYPO))

    result = evaluate_agent(
        [case], chat_for(tmp_path, script), INDEX, None, retrieval="bm25", max_tokens=2100
    )

    assert result.stopped_early and result.error is None
    assert [run.number for run in result.runs] == [1]  # 200 spent; 200 + 2000 would pass 2100


def test_a_model_error_stops_the_run_and_keeps_the_turns_done(tmp_path: Path) -> None:
    script = Script(
        ChatReply("", (search("top rail height"),)),
        ChatReply("", (final("42 inches.", ["1926.502(b)(1)"]),)),
        LLMError("Groq's rate limit is reached"),
    )
    case = Case("rails", "dev", (RAIL, TYPO))

    result = evaluate_agent(
        [case], chat_for(tmp_path, script), INDEX, None, retrieval="bm25", max_tokens=100_000
    )

    assert result.stopped_early
    assert result.error == "Groq's rate limit is reached"
    assert [run.number for run in result.runs] == [1]


def test_no_cases_is_an_empty_run(tmp_path: Path) -> None:
    result = evaluate_agent(
        [], chat_for(tmp_path, Script()), INDEX, None, retrieval="bm25", max_tokens=0
    )

    assert result == AgentEvaluation((), stopped_early=False)


def test_a_pause_follows_each_call_that_reached_the_model(tmp_path: Path) -> None:
    waits: list[float] = []
    case = Case("rails", "dev", (RAIL,))
    script = Script(
        ChatReply("", (search("top rail height"),)),
        ChatReply("", (final("42 inches.", ["1926.502(b)(1)"]),)),
    )
    chat = chat_for(tmp_path, script, pause=7.0, sleep=waits.append)

    list(run_case(case, chat, INDEX, None))
    list(run_case(case, chat, INDEX, None))  # the same again, from the cache

    assert waits == [7.0, 7.0]


# the trace


def test_a_turn_is_rebuilt_from_its_trace_line(tmp_path: Path) -> None:
    case = Case("rails", "dev", (RAIL, TYPO))
    runs = list(run_case(case, chat_for(tmp_path, two_turns()), INDEX, None))
    record = json.loads(json.dumps(trace_record(runs[1], "bm25", "test-model")))

    rebuilt = run_from_record(record, {"rails": case})

    assert rebuilt.turn == TYPO
    assert rebuilt.result == runs[1].result
    assert (rebuilt.number, rebuilt.model_calls, rebuilt.tokens) == (2, 2, 200)


def test_an_ask_is_kept_in_the_trace_and_the_memory_goes_on(tmp_path: Path) -> None:
    asking = Turn("At what height do I need fall protection?", "ambiguous", ask=True)
    case = Case("height", "dev", (asking, RAIL))
    ask = ToolCall("q1", "ask_user", json.dumps({"question": "At an edge or on a scaffold?"}))
    script = Script(
        ChatReply("", (ask,)),
        ChatReply("", (search("top rail"),)),
        ChatReply("", (final("42 inches.", ["1926.502(b)(1)"]),)),
    )

    first, second = run_case(case, chat_for(tmp_path, script), INDEX, None)

    assert first.result.asked and not second.result.asked
    assert script.seen[1][1:3] == [
        {"role": "user", "content": asking.text},
        {"role": "assistant", "content": "At an edge or on a scaffold?"},
    ]
    record = json.loads(json.dumps(trace_record(first, "bm25", "m")))
    assert record["asked"] is True
    assert run_from_record(record, {"height": case}).result == first.result


def test_a_trace_line_from_before_asking_existed_is_not_an_ask(tmp_path: Path) -> None:
    case = Case("rails", "dev", (RAIL,))
    (run,) = run_case(
        case,
        chat_for(tmp_path, Script(ChatReply("", (final("x", [], answered=False),)))),
        INDEX,
        None,
    )
    record = json.loads(json.dumps(trace_record(run, "bm25", "m")))
    del record["asked"]

    assert not run_from_record(record, {"rails": case}).result.asked


def test_a_checklist_is_kept_in_the_trace_with_its_items(tmp_path: Path) -> None:
    turn = Turn(
        "Make a checklist for guardrails.", "answerable", ("1926.502(b)(1)",), (), ("search_rules",)
    )
    case = Case("list", "dev", (turn,))
    arguments = {"title": "Rails", "items": [{"text": "Top rail", "citation": "1926.502(b)(1)"}]}
    checklist = ToolCall("k1", "build_checklist", json.dumps(arguments))
    script = Script(ChatReply("", (search("top rail"),)), ChatReply("", (checklist,)))

    (run,) = run_case(case, chat_for(tmp_path, script), INDEX, None)

    record = json.loads(json.dumps(trace_record(run, "bm25", "m")))
    assert record["items"] == [{"text": "Top rail", "citation": "1926.502(b)(1)"}]
    assert run_from_record(record, {"list": case}).result == run.result
    assert run.result.items[0].citation == "1926.502(b)(1)"


def test_a_trace_line_from_before_checklists_existed_has_no_items(tmp_path: Path) -> None:
    case = Case("rails", "dev", (RAIL,))
    (run,) = run_case(
        case,
        chat_for(tmp_path, Script(ChatReply("", (final("x", [], answered=False),)))),
        INDEX,
        None,
    )
    record = json.loads(json.dumps(trace_record(run, "bm25", "m")))
    del record["items"]

    assert run_from_record(record, {"rails": case}).result.items == ()


def test_a_trace_line_of_an_unknown_case_is_an_error(tmp_path: Path) -> None:
    case = Case("rails", "dev", (RAIL,))
    (run,) = run_case(
        case,
        chat_for(tmp_path, Script(ChatReply("", (final("x", [], answered=False),)))),
        INDEX,
        None,
    )
    record = json.loads(json.dumps(trace_record(run, "bm25", "m")))

    with pytest.raises(KeyError):
        run_from_record(record, {})
