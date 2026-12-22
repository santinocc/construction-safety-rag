"""Talking to the language model.

The rest of the program only knows the `LLM` interface: give it a system message, a user message
and the JSON schema the answer must follow, and get the answer's text back. `GroqClient` is the
one real implementation; the tests use a fake one, so they never call the network or need a key.

The agent talks differently: it sends the whole conversation and the tools the model may call,
and gets back either an answer or calls to those tools (`ChatLLM`).
"""

import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"
# The limit counts the model's reasoning tokens as well as the answer's.
MAX_COMPLETION_TOKENS = 1500
# What Groq says (with a 400) when the arguments of a tool call are not valid JSON.
BAD_TOOL_CALL_TEXT = "Failed to parse tool call arguments"
FAILED_GENERATION_CHARS = 300  # how much of what the model wrote goes in the error
MAX_RETRIES = 3  # how many times a "too many requests" answer is retried
MAX_WAIT = 60.0  # the longest we wait for a retry, in seconds; longer waits become an error
DEFAULT_WAIT = 5.0  # used when Groq does not say how long to wait


class LLMError(Exception):
    """Something went wrong talking to the model. The message is safe to show to the user."""


class RateLimited(LLMError):
    """Groq's "too many requests" limit was reached and waiting is not worth it.

    `wait` is how many seconds Groq asked us to wait. A web page can show it ("try again in 58
    seconds") and give the avatar a tired look, which it could not do with a plain LLMError.
    """

    def __init__(self, message: str, wait: float) -> None:
        super().__init__(message)
        self.wait = wait


class BadToolCall(LLMError):
    """The model wrote a tool call that Groq could not read (its arguments were not valid JSON).

    It is a mistake of the model, and another try may work, so the agent handles it.
    """


class LLM(Protocol):
    def complete(self, system: str, user: str, schema: Mapping[str, Any]) -> str:
        """Returns the text of the model's answer, which follows `schema`."""
        ...


@dataclass(frozen=True)
class ToolCall:
    """One call the model asks us to make: its id, the tool's name and the arguments as JSON text.

    The arguments are what the model wrote, so they may not be valid JSON or may miss a field:
    whoever runs the tool checks them.
    """

    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ChatReply:
    """What the model sent in a conversation: some text, and the tools it wants called.

    Either may be empty. A reply with tool calls is not the final answer: we run the tools, add
    their results to the conversation and ask again.
    """

    content: str
    tool_calls: tuple[ToolCall, ...] = ()

    def as_message(self) -> dict[str, Any]:
        """The reply as a message to add to the conversation, as the API expects it back."""
        message: dict[str, Any] = {"role": "assistant", "content": self.content or None}
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
                for call in self.tool_calls
            ]
        return message


class ChatLLM(Protocol):
    def chat(
        self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]]
    ) -> ChatReply:
        """The model's next message in this conversation, which may call some of `tools`.

        A reply may have no text and no tool calls: the agent treats it like a text reply.
        """
        ...


def _wait_seconds(response: httpx.Response) -> float:
    try:
        return float(response.headers["retry-after"])
    except (KeyError, ValueError):
        return DEFAULT_WAIT


def _tokens_used(data: object) -> int:
    """The total tokens Groq says a call used (prompt and answer), or 0 if it does not say."""
    usage = data.get("usage") if isinstance(data, dict) else None
    total = usage.get("total_tokens") if isinstance(usage, dict) else None
    return total if isinstance(total, int) else 0


def _error_message(response: httpx.Response) -> str:
    """The message Groq sent with an error, or a short description when there is none."""
    try:
        message = response.json()["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return "no details"
    return str(message)[:300]


def _failed_generation(response: httpx.Response) -> str:
    """What the model wrote when Groq could not read its tool call (the start of it), or "".

    Groq sends it in the error as "failed_generation". It is the model's own text, so it shows
    why the arguments were not valid JSON.
    """
    try:
        text = response.json()["error"]["failed_generation"]
    except (ValueError, KeyError, TypeError):
        return ""
    return str(text)[:FAILED_GENERATION_CHARS]


class GroqClient:
    """Asks a model on Groq, with the key sent in a header and never written anywhere else."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.client = client or httpx.Client(timeout=60.0)
        self.sleep = sleep
        self.last_tokens = 0  # the tokens the last call used, to keep a daily budget

    def complete(self, system: str, user: str, schema: Mapping[str, Any]) -> str:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_completion_tokens": MAX_COMPLETION_TOKENS,
            "reasoning_effort": "low",
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer", "strict": True, "schema": dict(schema)},
            },
        }
        response = self._post(body)
        try:
            data = response.json()
            choice = data["choices"][0]
            content = choice["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise LLMError("Groq sent an answer in a shape we do not know") from error
        self.last_tokens = _tokens_used(data)
        if choice.get("finish_reason") == "length":
            raise LLMError("the answer was cut off: it used all the tokens it was allowed")
        if not content:
            raise LLMError("Groq sent an empty answer")
        return str(content)

    def chat(
        self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]]
    ) -> ChatReply:
        body = {
            "model": self.model,
            "messages": [dict(message) for message in messages],
            "tools": [dict(tool) for tool in tools],
            "tool_choice": "auto",
            "temperature": 0,
            "max_completion_tokens": MAX_COMPLETION_TOKENS,
            "reasoning_effort": "low",
        }
        response = self._post(body)
        try:
            data = response.json()
            choice = data["choices"][0]
            message = choice["message"]
            content = message.get("content") or ""
            calls = tuple(
                ToolCall(call["id"], call["function"]["name"], call["function"]["arguments"])
                for call in message.get("tool_calls") or []
            )
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
            raise LLMError("Groq sent an answer in a shape we do not know") from error
        self.last_tokens = _tokens_used(data)
        if choice.get("finish_reason") == "length":
            raise LLMError("the answer was cut off: it used all the tokens it was allowed")
        return ChatReply(str(content), calls)

    def _post(self, body: dict[str, Any]) -> httpx.Response:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        for attempt in range(MAX_RETRIES + 1):
            try:
                response = self.client.post(API_URL, json=body, headers=headers)
            except httpx.HTTPError as error:
                raise LLMError(f"could not reach Groq: {type(error).__name__}") from error
            if response.status_code != 429:
                break
            wait = _wait_seconds(response)
            if wait > MAX_WAIT or attempt == MAX_RETRIES:
                raise RateLimited(
                    f"Groq's rate limit is reached: try again in {wait:.0f} seconds", wait
                )
            self.sleep(wait)
        if response.status_code == 401:
            raise LLMError("Groq refused the key (401): it may be wrong or expired")
        if response.status_code >= 400:
            message = _error_message(response)
            if response.status_code == 400 and BAD_TOOL_CALL_TEXT in message:
                written = _failed_generation(response)
                detail = f"; the model wrote: {written}" if written else ""
                raise BadToolCall(f"Groq could not read the model's tool call: {message}{detail}")
            raise LLMError(f"Groq answered {response.status_code}: {message}")
        return response


def groq_from_env(environ: Mapping[str, str] = os.environ) -> GroqClient:
    """A Groq client set up from GROQ_API_KEY and, optionally, GROQ_MODEL."""
    key = environ.get("GROQ_API_KEY", "")
    if not key:
        raise LLMError("GROQ_API_KEY is not set: put it in the .env file (see .env.example)")
    return GroqClient(key, environ.get("GROQ_MODEL") or DEFAULT_MODEL)
