"""The tools the agent may call: search the rules, open a section, answer, ask, or make a checklist.

A tool never raises for what the model did wrong (an unknown tool, bad arguments, a section that
does not exist): it answers with a text that starts with "error:" and says what to fix, because
the model reads the result and can try again. The toolbox also remembers every section it showed,
so that the answer's citations can be checked against what the agent really saw.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from construction_safety_rag.answer import ANSWER_SCHEMA, TOP_K, Retriever, format_context
from construction_safety_rag.bm25 import Hit, Index, search
from construction_safety_rag.chunks import matches
from construction_safety_rag.llm import ToolCall

NO_EXCERPTS = (
    "No excerpts found for this search. Try other words, or say that the text does not cover it."
)


def _spec(name: str, description: str, field: str, field_description: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {field: {"type": "string", "description": field_description}},
                "required": [field],
                "additionalProperties": False,
            },
        },
    }


SEARCH_RULES = _spec(
    "search_rules",
    "Search the OSHA 1926 excerpts (subparts L, M, P, X). Returns the best excerpts, each "
    "starting with its label in square brackets.",
    "query",
    "words that the rule is likely to use, such as 'guardrail top rail height'",
)
OPEN_SECTION = _spec(
    "open_section",
    "Show every excerpt of one section, for example when a search result is cut or refers to "
    "another section.",
    "path",
    "the label of the section, such as 1926.502(b)(1)",
)
ANSWER_TOOL = "answer"
# The tool that ends the agent's work: calling it is how the model gives its final answer. It is
# not run by the toolbox; the agent reads its arguments, which follow the same schema as before.
ANSWER = {
    "type": "function",
    "function": {
        "name": ANSWER_TOOL,
        "description": "Give the final answer, once, when you have what you need. Use "
        "answered=false when the excerpts you found do not answer the question.",
        "parameters": ANSWER_SCHEMA,
    },
}
ASK_TOOL = "ask_user"
# The other tool that ends a turn: the agent asks the user which case they mean, and the user's
# reply is the next turn. Like `answer`, it is not run by the toolbox.
ASK_USER = _spec(
    ASK_TOOL,
    "Ask the user one short question, instead of answering, when the excerpts give different "
    "answers for different cases and the question does not say which case it means.",
    "question",
    "the question for the user, such as 'Is the worker on a scaffold, at an edge, or on a ladder?'",
)
CHECKLIST_TOOL = "build_checklist"
MAX_ITEMS = 8  # a long checklist is a long reply, and the free tier allows few tokens a minute
CHECKLIST_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "items": {
            "type": "array",
            "maxItems": MAX_ITEMS,
            "items": {
                "type": "object",
                "properties": {"text": {"type": "string"}, "citation": {"type": "string"}},
                "required": ["text", "citation"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["title", "items"],
    "additionalProperties": False,
}
# The third tool that ends a turn: a checklist whose every item names the section it comes from,
# so that each item can be checked against what the tools showed.
BUILD_CHECKLIST = {
    "type": "function",
    "function": {
        "name": CHECKLIST_TOOL,
        "description": "Give the final answer as a checklist, once, when the user asks for one: "
        f"a short title and at most {MAX_ITEMS} items, each one rule of the text with the label "
        "of the section it comes from.",
        "parameters": CHECKLIST_SCHEMA,
    },
}
TOOLS = [SEARCH_RULES, OPEN_SECTION, ANSWER, ASK_USER, BUILD_CHECKLIST]


@dataclass(frozen=True)
class ChecklistItem:
    """One line of a checklist: what to check, and the section that says so."""

    text: str
    citation: str


class ToolBox:
    """Runs the tools of the agent and remembers which sections they showed."""

    def __init__(self, index: Index, retrieve: Retriever | None = None, top_k: int = TOP_K) -> None:
        self.index = index
        self.retrieve = retrieve
        self.top_k = top_k
        self.seen: set[str] = set()  # the paths of every excerpt shown to the model
        self._tools: dict[str, tuple[str, Callable[[str], str]]] = {
            "search_rules": ("query", self.search_rules),
            "open_section": ("path", self.open_section),
        }

    def run(self, call: ToolCall) -> str:
        """The result of a call, as the text the model reads. Mistakes give "error: ..." texts."""
        if call.name not in self._tools:
            return f"error: unknown tool {call.name!r}; the tools are {', '.join(self._tools)}"
        field, tool = self._tools[call.name]
        try:
            arguments = json.loads(call.arguments)
        except json.JSONDecodeError:
            return f"error: the arguments of {call.name} are not valid JSON"
        value = arguments.get(field) if isinstance(arguments, dict) else None
        if not isinstance(value, str) or not value.strip():
            return f"error: {call.name} needs {field!r}, a non-empty text"
        return tool(value.strip())

    def search_rules(self, query: str) -> str:
        hits = (
            self.retrieve(query, self.top_k)
            if self.retrieve
            else search(self.index, query, self.top_k)
        )
        return self._show(hits) or NO_EXCERPTS

    def open_section(self, path: str) -> str:
        found = [Hit(chunk, 0.0) for chunk in self.index.chunks if matches(path, chunk.path)]
        return self._show(found) or f"error: there is no section {path!r} in the text"

    def _show(self, hits: list[Hit]) -> str:
        self.seen.update(hit.chunk.path for hit in hits)
        return format_context(hits)
