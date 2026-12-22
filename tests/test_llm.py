import json
from pathlib import Path

import httpx
import pytest

from construction_safety_rag.config import load_dotenv
from construction_safety_rag.llm import (
    API_URL,
    DEFAULT_MODEL,
    MAX_RETRIES,
    MAX_WAIT,
    BadToolCall,
    ChatReply,
    GroqClient,
    LLMError,
    RateLimited,
    ToolCall,
    groq_from_env,
)

KEY = "gsk_test_key_123"
SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}}


def reply(
    content: str = '{"answer": "ok"}', finish_reason: str = "stop", usage: object = None
) -> httpx.Response:
    choice = {"message": {"role": "assistant", "content": content}, "finish_reason": finish_reason}
    body: dict[str, object] = {"choices": [choice]}
    if usage is not None:
        body["usage"] = usage
    return httpx.Response(200, json=body)


def client_for(
    responses: list[httpx.Response],
    requests: list[httpx.Request] | None = None,
    model: str = DEFAULT_MODEL,
) -> tuple[GroqClient, list[float]]:
    """A Groq client whose server sends `responses` one by one; the second value lists the waits."""
    queue = list(responses)
    waits: list[float] = []

    def answer(request: httpx.Request) -> httpx.Response:
        if requests is not None:
            requests.append(request)
        return queue.pop(0)

    http = httpx.Client(transport=httpx.MockTransport(answer))
    return GroqClient(KEY, model, client=http, sleep=waits.append), waits


def test_the_request_has_the_model_the_messages_and_the_schema() -> None:
    requests: list[httpx.Request] = []
    client, _ = client_for([reply()], requests)

    client.complete("be brief", "what is 1+1?", SCHEMA)

    (request,) = requests
    body = json.loads(request.content)
    assert str(request.url) == API_URL
    assert body["model"] == DEFAULT_MODEL
    assert body["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "what is 1+1?"},
    ]
    assert body["temperature"] == 0
    assert body["reasoning_effort"] == "low"
    assert body["max_completion_tokens"] == 1500
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "answer", "strict": True, "schema": SCHEMA},
    }


def test_the_tokens_a_call_used_are_remembered() -> None:
    client, _ = client_for([reply(usage={"total_tokens": 1234, "prompt_tokens": 1000})])

    client.complete("s", "u", SCHEMA)

    assert client.last_tokens == 1234


def test_the_tokens_are_zero_when_groq_does_not_say() -> None:
    client, _ = client_for([reply()])

    client.complete("s", "u", SCHEMA)

    assert client.last_tokens == 0


@pytest.mark.parametrize("usage", ["many", {"total_tokens": "many"}, {"prompt_tokens": 5}, [1]])
def test_the_tokens_are_zero_when_the_usage_is_not_in_the_shape_we_know(usage: object) -> None:
    client, _ = client_for([reply(usage=usage)])

    client.complete("s", "u", SCHEMA)

    assert client.last_tokens == 0


def test_the_tokens_are_those_of_the_last_call() -> None:
    client, _ = client_for([reply(usage={"total_tokens": 900}), reply()])

    client.complete("s", "u", SCHEMA)
    client.complete("s", "u", SCHEMA)

    assert client.last_tokens == 0


def test_the_key_goes_in_the_authorization_header_and_nowhere_else() -> None:
    requests: list[httpx.Request] = []
    client, _ = client_for([reply()], requests)

    client.complete("s", "u", SCHEMA)

    (request,) = requests
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert KEY not in str(request.url)
    assert KEY.encode() not in request.content


def test_the_text_of_the_answer_comes_back() -> None:
    client, _ = client_for([reply('{"answer": "yes"}')])

    assert client.complete("s", "u", SCHEMA) == '{"answer": "yes"}'


def test_a_model_other_than_the_default_can_be_asked() -> None:
    requests: list[httpx.Request] = []
    client, _ = client_for([reply()], requests, model="openai/gpt-oss-20b")

    client.complete("s", "u", SCHEMA)

    assert json.loads(requests[0].content)["model"] == "openai/gpt-oss-20b"


def test_too_many_requests_waits_as_told_and_tries_again() -> None:
    limited = httpx.Response(429, headers={"retry-after": "2"})
    client, waits = client_for([limited, reply()])

    assert client.complete("s", "u", SCHEMA) == '{"answer": "ok"}'
    assert waits == [2.0]


def test_without_retry_after_the_wait_is_five_seconds() -> None:
    client, waits = client_for([httpx.Response(429), reply()])

    client.complete("s", "u", SCHEMA)

    assert waits == [5.0]


def test_it_gives_up_after_the_retries() -> None:
    limited = [httpx.Response(429, headers={"retry-after": "1"}) for _ in range(MAX_RETRIES + 1)]
    requests: list[httpx.Request] = []
    client, waits = client_for(limited, requests)

    with pytest.raises(LLMError, match="rate limit"):
        client.complete("s", "u", SCHEMA)

    assert len(requests) == MAX_RETRIES + 1
    assert len(waits) == MAX_RETRIES


def test_a_wait_that_is_too_long_is_an_error_at_once() -> None:
    requests: list[httpx.Request] = []
    client, waits = client_for([httpx.Response(429, headers={"retry-after": "3600"})], requests)

    with pytest.raises(LLMError, match="3600 seconds"):
        client.complete("s", "u", SCHEMA)

    assert waits == []
    assert len(requests) == 1


def test_a_refused_key_says_it_may_be_expired() -> None:
    client, _ = client_for([httpx.Response(401, json={"error": {"message": "Invalid API Key"}})])

    with pytest.raises(LLMError, match="expired") as error:
        client.complete("s", "u", SCHEMA)

    assert KEY not in str(error.value)


def test_another_error_shows_the_status_and_the_message() -> None:
    bad = httpx.Response(400, json={"error": {"message": "model does not exist"}})
    client, _ = client_for([bad])

    with pytest.raises(LLMError, match="400.*model does not exist"):
        client.complete("s", "u", SCHEMA)


def test_a_tool_call_that_groq_cannot_read_is_its_own_error() -> None:
    bad = httpx.Response(
        400, json={"error": {"message": "Failed to parse tool call arguments as JSON"}}
    )
    client, _ = client_for([bad])

    with pytest.raises(BadToolCall, match="could not read the model's tool call"):
        client.chat([{"role": "user", "content": "u"}], [])


def test_a_bad_tool_call_shows_the_start_of_what_the_model_wrote() -> None:
    error = {
        "message": "Failed to parse tool call arguments as JSON",
        "failed_generation": '{"answer": "' + "x" * 500,
    }
    client, _ = client_for([httpx.Response(400, json={"error": error})])

    with pytest.raises(BadToolCall) as raised:
        client.chat([{"role": "user", "content": "u"}], [])

    text = str(raised.value)
    assert 'the model wrote: {"answer": "xxx' in text
    assert "x" * 300 not in text


def test_a_bad_tool_call_without_what_the_model_wrote_has_no_detail() -> None:
    bad = httpx.Response(
        400, json={"error": {"message": "Failed to parse tool call arguments as JSON"}}
    )
    client, _ = client_for([bad])

    with pytest.raises(BadToolCall) as raised:
        client.chat([{"role": "user", "content": "u"}], [])

    assert "the model wrote" not in str(raised.value)


def test_a_bad_tool_call_is_still_an_llm_error() -> None:
    assert issubclass(BadToolCall, LLMError)


def test_another_400_is_not_a_bad_tool_call() -> None:
    bad = httpx.Response(400, json={"error": {"message": "model does not exist"}})
    client, _ = client_for([bad])

    with pytest.raises(LLMError) as raised:
        client.chat([{"role": "user", "content": "u"}], [])

    assert not isinstance(raised.value, BadToolCall)


def test_an_error_without_details_still_has_a_message() -> None:
    client, _ = client_for([httpx.Response(500, text="oops")])

    with pytest.raises(LLMError, match="500"):
        client.complete("s", "u", SCHEMA)


def test_an_answer_cut_off_by_the_token_limit_is_an_error() -> None:
    client, _ = client_for([reply('{"answer": "par', finish_reason="length")])

    with pytest.raises(LLMError, match="cut off"):
        client.complete("s", "u", SCHEMA)


def test_an_empty_answer_is_an_error() -> None:
    client, _ = client_for([reply("")])

    with pytest.raises(LLMError, match="empty"):
        client.complete("s", "u", SCHEMA)


def test_an_answer_in_an_unknown_shape_is_an_error() -> None:
    client, _ = client_for([httpx.Response(200, json={"nothing": 1})])

    with pytest.raises(LLMError, match="shape"):
        client.complete("s", "u", SCHEMA)


def test_a_network_failure_is_an_error() -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no network")

    client = GroqClient(KEY, client=httpx.Client(transport=httpx.MockTransport(fail)))

    with pytest.raises(LLMError, match="could not reach Groq"):
        client.complete("s", "u", SCHEMA)


def test_the_client_is_made_from_the_environment() -> None:
    client = groq_from_env({"GROQ_API_KEY": KEY, "GROQ_MODEL": "openai/gpt-oss-20b"})

    assert client.api_key == KEY
    assert client.model == "openai/gpt-oss-20b"


def test_the_default_model_is_used_when_none_is_set() -> None:
    assert groq_from_env({"GROQ_API_KEY": KEY}).model == DEFAULT_MODEL
    assert groq_from_env({"GROQ_API_KEY": KEY, "GROQ_MODEL": ""}).model == DEFAULT_MODEL


@pytest.mark.parametrize("environ", [{}, {"GROQ_API_KEY": ""}])
def test_a_missing_key_says_where_to_put_it(environ: dict[str, str]) -> None:
    with pytest.raises(LLMError, match=r"\.env"):
        groq_from_env(environ)


def test_the_env_file_fills_the_environment(tmp_path: Path) -> None:
    file = tmp_path / ".env"
    file.write_text(
        '# a comment\n# OLD_KEY=ignored\n\nGROQ_API_KEY=abc\nGROQ_MODEL = "m"\n'
        "NO_EQUALS\nURL=a=b\n",
        encoding="utf-8",
    )
    environ: dict[str, str] = {}

    load_dotenv(file, environ)

    assert environ == {"GROQ_API_KEY": "abc", "GROQ_MODEL": "m", "URL": "a=b"}


def test_a_variable_that_is_already_set_wins_over_the_file(tmp_path: Path) -> None:
    file = tmp_path / ".env"
    file.write_text("GROQ_API_KEY=from-file\n", encoding="utf-8")
    environ = {"GROQ_API_KEY": "from-shell"}

    load_dotenv(file, environ)

    assert environ["GROQ_API_KEY"] == "from-shell"


def test_a_missing_env_file_is_not_an_error(tmp_path: Path) -> None:
    environ: dict[str, str] = {}

    load_dotenv(tmp_path / "nothing", environ)

    assert environ == {}


def test_the_settings_are_the_ones_we_chose() -> None:
    assert DEFAULT_MODEL == "openai/gpt-oss-120b"
    assert (MAX_RETRIES, MAX_WAIT) == (3, 60.0)


# chat (the conversation with tools)

TOOLS = [
    {"type": "function", "function": {"name": "search_rules", "parameters": {"type": "object"}}}
]


def calls_reply(*calls: dict[str, object], content: str | None = None) -> httpx.Response:
    message: dict[str, object] = {
        "role": "assistant",
        "content": content,
        "tool_calls": list(calls),
    }
    return httpx.Response(
        200, json={"choices": [{"message": message, "finish_reason": "tool_calls"}]}
    )


def call(id: str, name: str, arguments: str) -> dict[str, object]:
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


def test_the_conversation_and_the_tools_are_sent_without_a_schema() -> None:
    requests: list[httpx.Request] = []
    client, _ = client_for([reply("hello")], requests)
    messages = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]

    client.chat(messages, TOOLS)

    body = json.loads(requests[0].content)
    assert body["messages"] == messages
    assert body["tools"] == TOOLS
    assert body["tool_choice"] == "auto"
    assert body["temperature"] == 0
    assert "response_format" not in body
    assert requests[0].headers["authorization"] == f"Bearer {KEY}"


def test_a_text_reply_has_no_tool_calls() -> None:
    client, _ = client_for([reply("42 inches", usage={"total_tokens": 321})])

    result = client.chat([{"role": "user", "content": "hi"}], TOOLS)

    assert result == ChatReply("42 inches", ())
    assert client.last_tokens == 321


def test_tool_calls_are_read_with_their_ids_names_and_arguments() -> None:
    client, _ = client_for(
        [calls_reply(call("c1", "search_rules", '{"query": "top rail"}'), call("c2", "open", "{}"))]
    )

    result = client.chat([{"role": "user", "content": "hi"}], TOOLS)

    assert result.content == ""
    assert result.tool_calls == (
        ToolCall("c1", "search_rules", '{"query": "top rail"}'),
        ToolCall("c2", "open", "{}"),
    )


def test_a_reply_with_tool_calls_goes_back_into_the_conversation_as_the_api_expects() -> None:
    result = ChatReply("", (ToolCall("c1", "search_rules", '{"query": "x"}'),))

    assert result.as_message() == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "search_rules", "arguments": '{"query": "x"}'},
            }
        ],
    }
    assert ChatReply("done").as_message() == {"role": "assistant", "content": "done"}


def test_a_reply_without_text_or_calls_is_an_empty_reply_not_an_error() -> None:
    client, _ = client_for([reply(content="")])

    answer = client.chat([{"role": "user", "content": "hi"}], TOOLS)

    assert answer.content == "" and answer.tool_calls == ()


def test_a_reply_in_a_shape_we_do_not_know_is_an_error() -> None:
    client, _ = client_for([httpx.Response(200, json={"choices": []})])

    with pytest.raises(LLMError, match="shape"):
        client.chat([{"role": "user", "content": "hi"}], TOOLS)


def test_a_chat_that_was_cut_off_is_an_error() -> None:
    client, _ = client_for([reply("half", finish_reason="length")])

    with pytest.raises(LLMError, match="cut off"):
        client.chat([{"role": "user", "content": "hi"}], TOOLS)


def test_a_chat_retries_when_there_are_too_many_requests() -> None:
    limited = httpx.Response(429, headers={"retry-after": "2"}, json={})
    client, waits = client_for([limited, reply("ok")])

    assert client.chat([{"role": "user", "content": "hi"}], TOOLS).content == "ok"
    assert waits == [2.0]


def test_a_rate_limit_error_says_how_long_to_wait_and_is_still_an_llm_error() -> None:
    client, _ = client_for([httpx.Response(429, headers={"retry-after": "3600"})])

    with pytest.raises(RateLimited) as caught:
        client.complete("s", "u", SCHEMA)

    assert isinstance(caught.value, LLMError)
    assert caught.value.wait == 3600.0
    assert "3600 seconds" in str(caught.value)


def test_other_errors_are_not_rate_limit_errors() -> None:
    client, _ = client_for([httpx.Response(401, json={"error": {"message": "bad key"}})])

    with pytest.raises(LLMError) as caught:
        client.complete("s", "u", SCHEMA)

    assert not isinstance(caught.value, RateLimited)
