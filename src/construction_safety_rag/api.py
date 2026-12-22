"""A small web API over the pipeline: the back end of the chat in construction-safety-web.

One endpoint, `POST /api/ask`, takes a question and the language it is asked in, and returns
what the chat needs to show: the text, its citations, what could not be checked, and an
`outcome` that says what kind of reply it is (an answer, a refusal, a question for the user, a
checklist, a rate limit or an error). The chat uses the outcome to choose its avatar's mood, so
no extra model call is needed for that.

Which pipeline answers depends on the language, as on the command line:
- `en`: the agent on the US rules (it can ask the user a question or build a checklist).
- `es`: the plain pipeline on the US rules; a model translates the question for the search and
  the answer is written in Spanish. There is no agent in Spanish yet.
- `ja`: the plain pipeline on Japan's rules, in Japanese. No agent in Japanese yet either.

Every outcome the chat can show is an HTTP 200, even `rate_limited` and `error`, so that the
chat reads one shape. A request that is not valid (an empty question, an unknown language) gets
the usual 422 from FastAPI.
"""

import logging
import math
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Literal, Protocol

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, StringConstraints

from construction_safety_rag import cli, db
from construction_safety_rag.agent import MAX_STEPS, run_agent
from construction_safety_rag.agenttools import ChecklistItem, ToolBox
from construction_safety_rag.answer import (
    TOP_K,
    Answer,
    BadAnswer,
    Retriever,
    answer_question,
    hit_gate,
)
from construction_safety_rag.bm25 import Index
from construction_safety_rag.embeddings import EmbeddingError
from construction_safety_rag.jurisdictions import JP, US
from construction_safety_rag.llm import LLM, ChatLLM, LLMError, RateLimited
from construction_safety_rag.memory import remember
from construction_safety_rag.spanish import NOT_COVERED_ES, SPANISH_PROMPT

log = logging.getLogger(__name__)

Language = Literal["en", "es", "ja"]
Outcome = Literal["answered", "not_covered", "ask_user", "checklist", "rate_limited", "error"]

MAX_QUESTION_CHARS = 500
MEMORY_TURNS = 4  # earlier questions the agent remembers, as `csrag agent --memory`
MAX_MESSAGE_CHARS = 4000  # an answer with its sources is longer than a question
DEFAULT_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"  # the Vite dev server
SEARCH_DOWN = "the search is not available right now"
UNREADABLE = "the model's answer could not be read: try again"


class Message(BaseModel):
    """One earlier message of the conversation (English only: the agent remembers them)."""

    role: Literal["user", "assistant"]
    content: Annotated[str, StringConstraints(max_length=MAX_MESSAGE_CHARS)]


class AskRequest(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_CHARS)
    ]
    language: Language = "en"
    # What the last reply sent back as `history`. Used to follow up on a question the agent asked.
    history: list[Message] = Field(default_factory=list, max_length=2 * MEMORY_TURNS)


class ChecklistEntry(BaseModel):
    text: str
    citation: str


class AskResponse(BaseModel):
    outcome: Outcome
    language: Language
    text: str  # the answer, the refusal, the question for the user or the error
    citations: list[str] = Field(default_factory=list)
    # What could not be checked, such as a citation that was not among the sections sent. A reply
    # with problems should not be trusted, and the chat says so.
    problems: list[str] = Field(default_factory=list)
    checklist: list[ChecklistEntry] = Field(default_factory=list)
    retry_after_s: int | None = None  # only for rate_limited
    history: list[Message] = Field(default_factory=list)  # send it back with the next question


@dataclass(frozen=True)
class Reply:
    """What an assistant gives back, before it becomes JSON."""

    outcome: Outcome
    text: str
    citations: tuple[str, ...] = ()
    problems: tuple[str, ...] = ()
    items: tuple[ChecklistItem, ...] = ()
    history: tuple[Mapping[str, str], ...] = ()


class Assistant(Protocol):
    def ask(
        self, question: str, language: Language, history: Sequence[Mapping[str, str]]
    ) -> Reply: ...


def outcome_of(answer: Answer, asked: bool = False, items: Sequence[ChecklistItem] = ()) -> Outcome:
    """The kind of reply an answer is.

    An agent that gives up (it ran out of steps, or the model never called the answer tool)
    leaves an answer that is not "answered" and has problems: that is an error, not a refusal.
    """
    if asked:
        return "ask_user"
    if items:
        return "checklist"
    if answer.answered:
        return "answered"
    return "error" if answer.problems else "not_covered"


class RagAssistant:
    """The real assistant: the agent in English, the plain pipeline in Spanish and Japanese.

    The models are loaded once, when it is built. Requests are answered one at a time (a lock),
    because the search models and the database connection are shared and this is a demo for one
    person, not a service for many.
    """

    def __init__(
        self,
        *,
        us_index: Index,
        us_retrieve: Retriever | None,
        jp_index: Index,
        jp_retrieve: Retriever | None,
        chat: ChatLLM,
        llm: LLM,
        translate: Callable[[str], str],
        us_min_score: float = US.min_score,
        us_hit_min_score: float | None = hit_gate("rerank"),
        jp_min_score: float = JP.min_score,
        memory: int = MEMORY_TURNS,
        max_steps: int = MAX_STEPS,
    ) -> None:
        self.us_index = us_index
        self.us_retrieve = us_retrieve
        self.jp_index = jp_index
        self.jp_retrieve = jp_retrieve
        self.chat = chat
        self.llm = llm
        self.translate = translate
        self.us_min_score = us_min_score
        self.us_hit_min_score = us_hit_min_score
        self.jp_min_score = jp_min_score
        self.memory = memory
        self.max_steps = max_steps
        self._lock = threading.Lock()

    def ask(self, question: str, language: Language, history: Sequence[Mapping[str, str]]) -> Reply:
        with self._lock:
            if language == "en":
                return self._agent(question, history)
            if language == "es":
                return self._spanish(question)
            return self._japanese(question)

    def _agent(self, question: str, history: Sequence[Mapping[str, str]]) -> Reply:
        result = run_agent(
            question,
            self.chat,
            ToolBox(self.us_index, self.us_retrieve),
            history,
            self.max_steps,
        )
        answer = result.answer
        return Reply(
            outcome_of(answer, result.asked, result.items),
            answer.text,
            answer.citations,
            answer.problems,
            result.items,
            tuple(remember(history, question, answer, self.memory)),
        )

    def _spanish(self, question: str) -> Reply:
        answer = answer_question(
            question,
            self.us_index,
            self.llm,
            TOP_K,
            self.us_min_score,
            retrieve=self.us_retrieve,
            min_hit_score=self.us_hit_min_score,
            system=SPANISH_PROMPT,
            not_covered=NOT_COVERED_ES,
            search_question=self.translate(question),
        )
        return Reply(outcome_of(answer), answer.text, answer.citations, answer.problems)

    def _japanese(self, question: str) -> Reply:
        answer = answer_question(
            question,
            self.jp_index,
            self.llm,
            TOP_K,
            self.jp_min_score,
            retrieve=self.jp_retrieve,
            system=JP.system,
            not_covered=JP.not_covered,
        )
        return Reply(outcome_of(answer), answer.text, answer.citations, answer.problems)


def build_assistant() -> RagAssistant:
    """The assistant on the real pipeline: Groq, the database, the search and rerank models.

    Needs GROQ_API_KEY (in the environment or the .env file), the database with `csrag index`
    done for both the US and the Japanese rules, and the embeddings group installed.
    """
    groq = cli.make_groq(None)
    us_index, us_retrieve = cli.prepare_retrieval("rerank", None, None, US)
    jp_index, jp_retrieve = cli.prepare_retrieval("hybrid", None, None, JP)
    return RagAssistant(
        us_index=us_index,
        us_retrieve=us_retrieve,
        jp_index=jp_index,
        jp_retrieve=jp_retrieve,
        chat=groq,
        llm=groq,
        translate=cli.make_translator(),
    )


def to_response(reply: Reply, language: Language, retry_after_s: int | None = None) -> AskResponse:
    return AskResponse(
        outcome=reply.outcome,
        language=language,
        text=reply.text,
        citations=list(reply.citations),
        problems=list(reply.problems),
        checklist=[ChecklistEntry(text=item.text, citation=item.citation) for item in reply.items],
        retry_after_s=retry_after_s,
        history=[Message.model_validate(dict(message)) for message in reply.history],
    )


def create_app(assistant: Assistant, origins: Sequence[str] | None = None) -> FastAPI:
    """The web app. `origins` are the pages allowed to call it from a browser (CORS).

    The default is the Vite dev server on this machine only. The Groq key never leaves the
    server: the browser only ever sees the replies.
    """
    app = FastAPI(title="Construction safety assistant", docs_url="/api/docs", redoc_url=None)
    allowed = (
        list(origins)
        if origins is not None
        else [o for o in os.environ.get("CSRAG_CORS_ORIGINS", DEFAULT_ORIGINS).split(",") if o]
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed,
        allow_methods=["GET", "POST"],
        allow_headers=["content-type"],
    )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        history = [message.model_dump() for message in request.history]
        # When something goes wrong the chat keeps the conversation it had.
        kept = tuple(history)
        try:
            reply = assistant.ask(request.question, request.language, history)
            return to_response(reply, request.language)
        except RateLimited as error:
            reply = Reply("rate_limited", str(error), history=kept)
            return to_response(reply, request.language, math.ceil(error.wait))
        except LLMError as error:  # its message is written to be shown
            return to_response(Reply("error", str(error), history=kept), request.language)
        except BadAnswer:
            return to_response(Reply("error", UNREADABLE, history=kept), request.language)
        except (db.DatabaseError, EmbeddingError):
            log.exception("the search failed")
            return to_response(Reply("error", SEARCH_DOWN, history=kept), request.language)

    return app
