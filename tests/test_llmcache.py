import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from construction_safety_rag.llm import ChatReply, LLMError, ToolCall
from construction_safety_rag.llmcache import CachedChat, CachedLLM, cache_key, chat_key

SCHEMA: dict[str, Any] = {"type": "object"}


class Counting:
    """An LLM that answers "answer N" for the Nth call, and says it used 100 tokens."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.last_tokens = 0

    def complete(self, system: str, user: str, schema: Mapping[str, Any]) -> str:
        self.calls.append((system, user))
        self.last_tokens = 100
        return f"answer {len(self.calls)}"


class Failing:
    def complete(self, system: str, user: str, schema: Mapping[str, Any]) -> str:
        raise LLMError("Groq's rate limit is reached")


def test_the_first_time_the_model_is_asked_and_the_answer_is_saved(tmp_path: Path) -> None:
    inner = Counting()
    llm = CachedLLM(inner, tmp_path, "m")

    assert llm.complete("sys", "user", SCHEMA) == "answer 1"

    assert len(inner.calls) == 1
    assert len(list(tmp_path.glob("*.json"))) == 1
    assert not llm.last_hit
    assert llm.last_tokens == 100


def test_the_second_time_the_cache_answers_for_nothing(tmp_path: Path) -> None:
    inner = Counting()
    llm = CachedLLM(inner, tmp_path, "m")
    llm.complete("sys", "user", SCHEMA)

    assert llm.complete("sys", "user", SCHEMA) == "answer 1"

    assert len(inner.calls) == 1
    assert llm.last_hit
    assert llm.last_tokens == 0
    assert (llm.calls, llm.hits) == (2, 1)


def test_the_cache_is_kept_between_runs(tmp_path: Path) -> None:
    CachedLLM(Counting(), tmp_path, "m").complete("sys", "user", SCHEMA)
    inner = Counting()

    assert CachedLLM(inner, tmp_path, "m").complete("sys", "user", SCHEMA) == "answer 1"
    assert inner.calls == []


@pytest.mark.parametrize(
    "change",
    [
        {"model": "other"},
        {"system": "other system"},
        {"user": "other user"},
        {"schema": {"type": "array"}},
    ],
)
def test_a_change_to_anything_the_answer_depends_on_asks_the_model_again(
    tmp_path: Path, change: dict[str, Any]
) -> None:
    inner = Counting()
    CachedLLM(inner, tmp_path, "m").complete("sys", "user", SCHEMA)
    asked = {"model": "m", "system": "sys", "user": "user", "schema": SCHEMA} | change

    answer = CachedLLM(inner, tmp_path, asked["model"]).complete(
        asked["system"], asked["user"], asked["schema"]
    )

    assert answer == "answer 2"
    assert len(inner.calls) == 2


def test_the_key_does_not_depend_on_the_order_of_the_keys_of_the_schema() -> None:
    assert cache_key("m", "s", "u", {"a": 1, "b": 2}) == cache_key("m", "s", "u", {"b": 2, "a": 1})


def test_the_key_keeps_the_messages_apart() -> None:
    assert cache_key("m", "ab", "c", SCHEMA) != cache_key("m", "a", "bc", SCHEMA)


def test_an_error_is_not_cached(tmp_path: Path) -> None:
    llm = CachedLLM(Failing(), tmp_path, "m")

    with pytest.raises(LLMError):
        llm.complete("sys", "user", SCHEMA)

    assert list(tmp_path.glob("*")) == []


@pytest.mark.parametrize("content", ["not json", "[1, 2]", '{"response": 5}', '{"other": "x"}'])
def test_a_file_that_cannot_be_trusted_is_asked_again_and_replaced(
    tmp_path: Path, content: str
) -> None:
    inner = Counting()
    llm = CachedLLM(inner, tmp_path, "m")
    llm.complete("sys", "user", SCHEMA)
    (path,) = tmp_path.glob("*.json")
    path.write_text(content, encoding="utf-8")

    assert llm.complete("sys", "user", SCHEMA) == "answer 2"

    assert json.loads(path.read_text(encoding="utf-8")) == {"response": "answer 2"}


def test_a_model_that_does_not_report_tokens_counts_zero(tmp_path: Path) -> None:
    class Silent:
        def complete(self, system: str, user: str, schema: Mapping[str, Any]) -> str:
            return "x"

    llm = CachedLLM(Silent(), tmp_path, "m")
    llm.complete("sys", "user", SCHEMA)

    assert llm.last_tokens == 0


def test_the_folder_is_made_when_it_does_not_exist(tmp_path: Path) -> None:
    llm = CachedLLM(Counting(), tmp_path / "deep" / "cache", "m")

    llm.complete("sys", "user", SCHEMA)

    assert len(list((tmp_path / "deep" / "cache").glob("*.json"))) == 1


def test_no_temporary_file_is_left_behind(tmp_path: Path) -> None:
    CachedLLM(Counting(), tmp_path, "m").complete("sys", "user", SCHEMA)

    assert list(tmp_path.glob("*.tmp")) == []


# CachedChat

MESSAGES = [{"role": "user", "content": "hi"}]
TOOLS = [{"type": "function", "function": {"name": "search_rules"}}]


class Chatting:
    """A chat model that sends a tool call the first time and text after that."""

    def __init__(self) -> None:
        self.calls = 0
        self.last_tokens = 0

    def chat(
        self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]]
    ) -> ChatReply:
        self.calls += 1
        self.last_tokens = 50
        if self.calls == 1:
            return ChatReply("", (ToolCall("c1", "search_rules", '{"query": "x"}'),))
        return ChatReply(f"text {self.calls}")


def test_a_chat_reply_with_tool_calls_comes_back_from_the_cache_as_it_was(tmp_path: Path) -> None:
    inner = Chatting()
    chat = CachedChat(inner, tmp_path, "m")

    first = chat.chat(MESSAGES, TOOLS)
    second = chat.chat(MESSAGES, TOOLS)

    assert first == second == ChatReply("", (ToolCall("c1", "search_rules", '{"query": "x"}'),))
    assert inner.calls == 1
    assert (chat.calls, chat.hits, chat.last_hit, chat.last_tokens) == (2, 1, True, 0)


def test_the_first_chat_call_reports_the_tokens_it_used(tmp_path: Path) -> None:
    chat = CachedChat(Chatting(), tmp_path, "m")

    chat.chat(MESSAGES, TOOLS)

    assert (chat.last_hit, chat.last_tokens) == (False, 50)


def test_another_conversation_tools_or_model_is_another_reply() -> None:
    base = chat_key("m", MESSAGES, TOOLS)

    assert chat_key("m", MESSAGES + [{"role": "user", "content": "more"}], TOOLS) != base
    assert chat_key("m", MESSAGES, []) != base
    assert chat_key("other", MESSAGES, TOOLS) != base
    assert chat_key("m", MESSAGES, TOOLS) == base


def test_a_chat_error_is_not_cached(tmp_path: Path) -> None:
    class Broken:
        def chat(
            self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]]
        ) -> ChatReply:
            raise LLMError("limit")

    chat = CachedChat(Broken(), tmp_path, "m")

    with pytest.raises(LLMError):
        chat.chat(MESSAGES, TOOLS)

    assert list(tmp_path.iterdir()) == []


def test_a_damaged_chat_file_is_asked_again(tmp_path: Path) -> None:
    inner = Chatting()
    chat = CachedChat(inner, tmp_path, "m")
    chat.chat(MESSAGES, TOOLS)
    (saved,) = tmp_path.iterdir()
    saved.write_text("{not json", encoding="utf-8")

    chat.chat(MESSAGES, TOOLS)

    assert inner.calls == 2


def test_a_chat_adds_up_the_tokens_of_the_calls_that_reached_the_model(tmp_path: Path) -> None:
    chat = CachedChat(Chatting(), tmp_path, "m")

    chat.chat(MESSAGES, TOOLS)
    chat.chat(MESSAGES, TOOLS)  # from the cache
    chat.chat([{"role": "user", "content": "other"}], TOOLS)

    assert chat.tokens == 100
