"""The agent: a model that searches the rules with tools, then answers, in a loop with limits.

Each turn of the loop asks the model for its next message. If the message calls tools, we run them
and put their results in the conversation; if it calls `answer`, that is the end. The loop stops
at `max_steps` model calls, so a model that keeps searching cannot run up the free allowance.
The guardrails are in code: a citation must be a section that the tools really showed.
"""

import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from construction_safety_rag.agenttools import (
    ANSWER,
    ANSWER_TOOL,
    ASK_TOOL,
    ASK_USER,
    BUILD_CHECKLIST,
    CHECKLIST_TOOL,
    MAX_ITEMS,
    TOOLS,
    ChecklistItem,
    ToolBox,
)
from construction_safety_rag.answer import Answer, BadAnswer, clean_citation, parse_answer
from construction_safety_rag.chunks import matches
from construction_safety_rag.llm import BadToolCall, ChatLLM, ToolCall

MAX_STEPS = 4  # model calls for one question: a search or two, and the answer

AGENT_PROMPT = """\
You answer questions about US construction safety rules (OSHA 29 CFR Part 1926: subparts L \
scaffolds, M fall protection, P excavations, X stairways and ladders) with tools.

How to work:
- Call search_rules with the words the rule is likely to use. Call open_section to read a whole \
section. Search again with other words if the excerpts do not answer the question.
- Finish by calling answer, once, always: with answered=true and the answer, or answered=false \
when the excerpts do not answer the question. Do this also when the earlier answers in this \
conversation are plain text: they were written by the answer tool, and you must still call it.
- If the excerpts give different answers for different cases (for example another height on a \
scaffold than at an edge) and the question does not say which case it means, call ask_user with \
one short question instead of answering. Ask only then: not when the question is clear, and not \
when the text does not cover it. If the user already replied and does not know, answer with \
every case.
- If the user asks for a checklist, finish with build_checklist instead of answer: a short title \
and at most 8 items, one rule of the text in each, and in each item the label of the section it \
comes from. Use only what the tools showed; if the excerpts do not cover the topic, call answer \
with answered=false.

Rules:
- Use only what the tools showed you. Never answer from memory.
- Answer only the question that was asked. If the excerpts answer a related question (another \
case, another kind of thing, another number) but not this one, answer with answered=false and \
say what is missing.
- Put in citations the label of every excerpt your answer uses, copied exactly as written between \
the square brackets, and no other label.
- Answer in plain English, in a few sentences, with the numbers of the rule.
- You explain what the text says. You do not give legal or safety advice."""

NO_ANSWER_CALL = "the model did not call the answer tool"
LAST_STEP_HINT = (
    "This is your last step: call the answer tool with what the excerpts show, or with "
    "answered=false if they do not answer the question. Only if the question needs a case that "
    "the user did not give, call ask_user. If a checklist was asked for, call build_checklist."
)
ANSWER_NUDGE = "Call the answer tool now with your answer. Do not reply with plain text."
STEP_LIMIT = "The agent could not finish within its step limit."
STEP_LIMIT_PROBLEM = "the agent reached the step limit without an answer"
BAD_TOOL_CALL = "The agent could not finish: the model wrote a tool call that could not be read."
BAD_TOOL_CALL_PROBLEM = "the model's tool call could not be read, twice"
BAD_CALL_HINT = (
    "Your last tool call was not valid JSON. Call the tool again, with the arguments as a JSON "
    "object: for answer, the fields answered, answer and citations."
)
BAD_CALL_RETRIES = 1  # a call that could not be read is tried again this many times


@dataclass(frozen=True)
class AgentResult:
    """What the agent did: the answer, how many model calls it used and the tools it called."""

    answer: Answer
    steps: int
    tools: tuple[str, ...]
    asked: bool = False  # the turn ended with a question for the user: it is in answer.text
    items: tuple[ChecklistItem, ...] = ()  # the items, when the turn ended in a checklist


def check_tool_citations(citations: Sequence[str], seen: Collection[str]) -> list[str]:
    """The citations that none of the sections the tools showed answers for, in order.

    A shown section answers for a citation when it is the citation or one of its parts, as in
    `check_citations`.
    """
    return [c for c in citations if not any(matches(c, path) for path in seen)]


def read_answer_call(call: ToolCall, seen: Collection[str]) -> Answer | str:
    """The final answer in a call to `answer`, with its problems; or an "error:" text.

    The error text goes back to the model, which may call `answer` again, when the arguments are
    not the JSON that was asked for. `problems` lists an answer without citations and the
    citations that the tools never showed.
    """
    try:
        answer = parse_answer(call.arguments)
    except BadAnswer as error:
        return f"error: {error}; call answer again with answered, answer and citations"
    problems = []
    if answer.answered and not answer.citations:
        problems.append("the answer has no citations")
    unknown = check_tool_citations(answer.citations, seen)
    if unknown:
        problems.append("it cites sections that the tools did not show: " + ", ".join(unknown))
    return replace(answer, problems=tuple(problems))


def check_items(items: Sequence[ChecklistItem], seen: Collection[str]) -> list[str]:
    """What is wrong with the items of a checklist, one message at most for each item.

    Items are numbered from 1, in order. An item with no citation gives "item N has no citation".
    An item whose citation no shown section answers for (see `check_tool_citations`) gives
    "item N cites a section that the tools did not show: C". No problems give [].
    """
    problems = []
    for number, item in enumerate(items, start=1):
        if not item.citation:
            problems.append(f"item {number} has no citation")
        elif check_tool_citations([item.citation], seen):
            problems.append(
                f"item {number} cites a section that the tools did not show: {item.citation}"
            )
    return problems


def render_checklist(title: str, items: Sequence[ChecklistItem]) -> str:
    """The checklist as text: the title, then a line "- text (citation)" for each item."""
    lines = [title]
    for item in items:
        lines.append(f"- {item.text} ({item.citation})" if item.citation else f"- {item.text}")
    return "\n".join(lines)


def read_checklist_call(
    call: ToolCall, seen: Collection[str]
) -> tuple[Answer, tuple[ChecklistItem, ...]] | str:
    """The checklist in a call to `build_checklist`, as an answer and its items; or "error:".

    The error text goes back to the model, which may call a tool again, when the arguments are
    not a JSON object with a "title" text and a list of one to MAX_ITEMS items that each have a
    "text" and a "citation" (which may be empty: `check_items` reports it). The answer is the
    rendered checklist, with the citations of the items (once each) and the problems of
    `check_items`.
    """
    try:
        arguments = json.loads(call.arguments)
    except json.JSONDecodeError:
        return "error: the arguments of build_checklist are not valid JSON"
    title = arguments.get("title") if isinstance(arguments, dict) else None
    raw = arguments.get("items") if isinstance(arguments, dict) else None
    if not isinstance(title, str) or not title.strip() or not isinstance(raw, list) or not raw:
        return "error: build_checklist needs a 'title' and a non-empty list of 'items'"
    if len(raw) > MAX_ITEMS:
        return f"error: a checklist has at most {MAX_ITEMS} items; shorten it and call again"
    items = []
    for entry in raw:
        text = entry.get("text") if isinstance(entry, dict) else None
        citation = entry.get("citation") if isinstance(entry, dict) else None
        if not isinstance(text, str) or not text.strip() or not isinstance(citation, str):
            return "error: each item needs a 'text' and a 'citation' (the section label)"
        items.append(ChecklistItem(text.strip(), clean_citation(citation)))
    cited = tuple(dict.fromkeys(item.citation for item in items if item.citation))
    answer = Answer(
        True,
        render_checklist(title.strip(), items),
        cited,
        tuple(check_items(items, seen)),
    )
    return answer, tuple(items)


def read_ask_call(call: ToolCall) -> str:
    """The question for the user in a call to `ask_user`; or an "error:" text.

    The error text goes back to the model, which may call a tool again, when the arguments are
    not a JSON object with a non-empty "question" text.
    """
    try:
        arguments = json.loads(call.arguments)
    except json.JSONDecodeError:
        return "error: the arguments of ask_user are not valid JSON"
    question = arguments.get("question") if isinstance(arguments, dict) else None
    if not isinstance(question, str) or not question.strip():
        return "error: ask_user needs 'question', a non-empty text"
    return question.strip()


def run_agent(
    question: str,
    llm: ChatLLM,
    toolbox: ToolBox,
    history: Sequence[Mapping[str, Any]] = (),
    max_steps: int = MAX_STEPS,
) -> AgentResult:
    """Answers a question by letting the model call tools, for at most `max_steps` model calls.

    `history` are earlier messages of the conversation, put before the question. Each tool call
    is answered with a "tool" message that has the call's id. A reply with text and no tool calls
    is not an answer: it ends the run as not answered, with the problem NO_ANSWER_CALL. A call to
    `ask_user` ends the run too: `asked` is set and the question is the text of the answer. So
    does `build_checklist`: the answer is the rendered checklist and `items` are its items. When
    the steps run out the result is not answered, with the problem STEP_LIMIT_PROBLEM. The tools
    called are listed in order, `answer` and `ask_user` included.
    """
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": AGENT_PROMPT},
        *(dict(message) for message in history),
        {"role": "user", "content": question},
    ]
    used: list[str] = []
    failures = 0
    nudged = False
    for step in range(1, max_steps + 1):
        last = step == max_steps
        if last:
            messages.append({"role": "user", "content": LAST_STEP_HINT})
        try:
            reply = llm.chat(messages, [ANSWER, ASK_USER, BUILD_CHECKLIST] if last else TOOLS)
        except BadToolCall:
            failures += 1
            if failures > BAD_CALL_RETRIES:
                answer = Answer(False, BAD_TOOL_CALL, (), (BAD_TOOL_CALL_PROBLEM,))
                return AgentResult(answer, step, tuple(used))
            messages.append({"role": "user", "content": BAD_CALL_HINT})
            continue
        messages.append(reply.as_message())
        if not reply.tool_calls:
            if nudged:
                answer = Answer(False, reply.content, (), (NO_ANSWER_CALL,))
                return AgentResult(answer, step, tuple(used))
            nudged = True
            messages.append({"role": "user", "content": ANSWER_NUDGE})
            continue
        for call in reply.tool_calls:
            used.append(call.name)
            if call.name == ANSWER_TOOL:
                result = read_answer_call(call, toolbox.seen)
            elif call.name == CHECKLIST_TOOL:
                made = read_checklist_call(call, toolbox.seen)
                if not isinstance(made, str):
                    return AgentResult(made[0], step, tuple(used), items=made[1])
                result = made
            elif call.name == ASK_TOOL:
                result = read_ask_call(call)
                if not result.startswith("error:"):
                    return AgentResult(Answer(False, result, ()), step, tuple(used), asked=True)
            else:
                result = toolbox.run(call)
            if isinstance(result, Answer):
                return AgentResult(result, step, tuple(used))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    answer = Answer(False, STEP_LIMIT, (), (STEP_LIMIT_PROBLEM,))
    return AgentResult(answer, max_steps, tuple(used))
