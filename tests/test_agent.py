import json
from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from construction_safety_rag.agent import (
    AGENT_PROMPT,
    ANSWER_NUDGE,
    BAD_CALL_HINT,
    BAD_TOOL_CALL,
    BAD_TOOL_CALL_PROBLEM,
    LAST_STEP_HINT,
    MAX_STEPS,
    NO_ANSWER_CALL,
    STEP_LIMIT,
    STEP_LIMIT_PROBLEM,
    AgentResult,
    check_items,
    check_tool_citations,
    read_answer_call,
    read_checklist_call,
    render_checklist,
    run_agent,
)
from construction_safety_rag.agenttools import TOOLS, ChecklistItem, ToolBox
from construction_safety_rag.answer import Answer
from construction_safety_rag.bm25 import Index
from construction_safety_rag.llm import BadToolCall, ChatReply, ToolCall
from construction_safety_rag.models import Chunk


def chunk(path: str, text: str, heading: str = "Guardrails") -> Chunk:
    return Chunk(path=path, section_id="1926.502", heading=heading, subpart="M", text=text)


CHUNKS = [
    chunk("1926.502(b)(1)", "The top rail must be 42 inches high"),
    chunk("1926.502(c) (part 1)", "Safety nets must be near the work", heading="Nets"),
]


class FakeChat:
    """Sends the scripted replies one by one and remembers the conversation of every call."""

    def __init__(self, *replies: ChatReply | Exception) -> None:
        self.replies = list(replies)
        self.seen: list[list[dict[str, Any]]] = []
        self.tools: list[Sequence[Mapping[str, Any]]] = []

    def chat(
        self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]]
    ) -> ChatReply:
        self.seen.append([dict(message) for message in messages])
        self.tools.append(tools)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def calls(*items: ToolCall) -> ChatReply:
    return ChatReply("", tuple(items))


def search(query: str = "top rail", id: str = "s1") -> ToolCall:
    return ToolCall(id, "search_rules", json.dumps({"query": query}))


def answer_call(
    text: str = "42 inches.",
    citations: tuple[str, ...] = ("1926.502(b)(1)",),
    answered: bool = True,
    id: str = "a1",
) -> ToolCall:
    arguments = {"answered": answered, "answer": text, "citations": list(citations)}
    return ToolCall(id, "answer", json.dumps(arguments))


def box() -> ToolBox:
    return ToolBox(Index(CHUNKS))


# check_tool_citations and read_answer_call


def test_a_citation_is_known_when_a_shown_section_or_one_of_its_parts_is_it() -> None:
    seen = {"1926.502(b)(1)", "1926.502(c) (part 1)"}

    assert check_tool_citations(["1926.502(b)(1)", "1926.502(c)"], seen) == []
    assert check_tool_citations(["1926.502(c)", "1926.999", "1926.502(b)(2)"], seen) == [
        "1926.999",
        "1926.502(b)(2)",
    ]


def test_an_answer_call_with_known_citations_has_no_problems() -> None:
    result = read_answer_call(answer_call(), {"1926.502(b)(1)"})

    assert result == Answer(True, "42 inches.", ("1926.502(b)(1)",), ())


def test_an_answer_call_that_cites_what_was_not_shown_has_a_problem() -> None:
    result = read_answer_call(answer_call(), set())

    assert isinstance(result, Answer)
    assert result.problems == ("it cites sections that the tools did not show: 1926.502(b)(1)",)


def test_an_answer_without_citations_has_a_problem_but_a_refusal_has_none() -> None:
    answered = read_answer_call(answer_call(citations=()), set())
    refused = read_answer_call(answer_call("not covered", (), answered=False), set())

    assert isinstance(answered, Answer) and answered.problems == ("the answer has no citations",)
    assert isinstance(refused, Answer) and refused.problems == ()


def test_arguments_that_are_not_the_answer_are_an_error_text_for_the_model() -> None:
    result = read_answer_call(ToolCall("a1", "answer", '{"answer": 5}'), set())

    assert isinstance(result, str)
    assert result.startswith("error: ") and "call answer again" in result


# run_agent


def test_the_agent_searches_then_answers_with_citations_it_has_seen() -> None:
    llm = FakeChat(calls(search()), calls(answer_call()))

    result = run_agent("How high is the top rail?", llm, box())

    assert result == AgentResult(
        Answer(True, "42 inches.", ("1926.502(b)(1)",), ()), 2, ("search_rules", "answer")
    )


def test_the_conversation_has_the_prompt_the_question_and_each_tool_result() -> None:
    llm = FakeChat(calls(search()), calls(answer_call()))

    run_agent("How high is the top rail?", llm, box())

    first, second = llm.seen
    assert first == [
        {"role": "system", "content": AGENT_PROMPT},
        {"role": "user", "content": "How high is the top rail?"},
    ]
    assert [message["role"] for message in second] == ["system", "user", "assistant", "tool"]
    assert second[2]["tool_calls"][0]["id"] == "s1"
    assert second[3]["tool_call_id"] == "s1"
    assert "42 inches high" in second[3]["content"]
    assert llm.tools == [TOOLS, TOOLS]


def test_the_history_goes_before_the_question() -> None:
    llm = FakeChat(calls(answer_call("no", (), answered=False)))
    history = [
        {"role": "user", "content": "What about nets?"},
        {"role": "assistant", "content": "Nets are inspected weekly."},
    ]

    run_agent("And scaffolds?", llm, box(), history)

    roles = [message["content"] for message in llm.seen[0]]
    assert roles == [
        AGENT_PROMPT,
        "What about nets?",
        "Nets are inspected weekly.",
        "And scaffolds?",
    ]


def test_an_answer_that_cites_what_no_tool_showed_has_a_problem() -> None:
    llm = FakeChat(calls(answer_call()))  # answers from memory, without searching

    result = run_agent("How high is the top rail?", llm, box())

    assert result.answer.problems == (
        "it cites sections that the tools did not show: 1926.502(b)(1)",
    )
    assert result.tools == ("answer",)


def test_a_tool_error_goes_back_to_the_model_which_can_go_on() -> None:
    bad = ToolCall("x1", "fly", "{}")
    llm = FakeChat(calls(bad), calls(search(id="s1")), calls(answer_call()))

    result = run_agent("How high is the top rail?", llm, box())

    assert llm.seen[1][-1]["content"].startswith("error: unknown tool 'fly'")
    assert result.steps == 3
    assert result.tools == ("fly", "search_rules", "answer")
    assert result.answer.problems == ()


def test_an_answer_call_with_bad_arguments_goes_back_as_an_error_and_may_be_repeated() -> None:
    llm = FakeChat(
        calls(search()),
        calls(ToolCall("a0", "answer", "{}")),
        calls(answer_call(id="a1")),
    )

    result = run_agent("How high is the top rail?", llm, box())

    assert llm.seen[2][-1]["tool_call_id"] == "a0"
    assert llm.seen[2][-1]["content"].startswith("error: ")
    assert result.answer.answered and result.steps == 3


def test_several_calls_in_one_reply_are_all_answered() -> None:
    llm = FakeChat(
        calls(search(id="s1"), search("net", id="s2")), calls(answer_call("no", (), False))
    )

    run_agent("How high is the top rail?", llm, box())

    results = [message for message in llm.seen[1] if message["role"] == "tool"]
    assert [message["tool_call_id"] for message in results] == ["s1", "s2"]


def test_two_replies_with_text_and_no_tool_call_are_not_an_answer() -> None:
    llm = FakeChat(ChatReply("It is 42 inches, I think."), ChatReply("Really, 42 inches."))

    result = run_agent("How high is the top rail?", llm, box())

    assert result.answer == Answer(False, "Really, 42 inches.", (), (NO_ANSWER_CALL,))
    assert result.steps == 2 and result.tools == ()


def test_a_reply_with_text_gets_one_nudge_and_the_agent_may_then_answer() -> None:
    llm = FakeChat(ChatReply("It is 42 inches, I think."), calls(answer_call(citations=())))

    result = run_agent("How high is the top rail?", llm, box())

    assert result.answer.answered
    assert result.steps == 2
    nudged = llm.seen[1]
    assert nudged[-2] == {"role": "assistant", "content": "It is 42 inches, I think."}
    assert nudged[-1] == {"role": "user", "content": ANSWER_NUDGE}


def test_an_empty_reply_gets_the_nudge_too() -> None:
    llm = FakeChat(ChatReply(""), calls(answer_call(citations=())))

    result = run_agent("How high is the top rail?", llm, box())

    assert result.answer.answered
    assert llm.seen[1][-1] == {"role": "user", "content": ANSWER_NUDGE}


def test_the_nudge_is_given_once_in_a_turn() -> None:
    llm = FakeChat(ChatReply("text"), calls(search()), ChatReply("more text"), calls(answer_call()))

    result = run_agent("How high is the top rail?", llm, box())

    assert result.answer.problems == (NO_ANSWER_CALL,)
    assert result.tools == ("search_rules",)


def test_an_agent_that_keeps_searching_stops_at_the_step_limit() -> None:
    llm = FakeChat(*[calls(search(id=f"s{n}")) for n in range(10)])

    result = run_agent("How high is the top rail?", llm, box(), max_steps=3)

    assert result.answer == Answer(False, STEP_LIMIT, (), (STEP_LIMIT_PROBLEM,))
    assert result.steps == 3
    assert len(llm.seen) == 3


def test_the_default_limit_is_a_small_number_of_model_calls() -> None:
    llm = FakeChat(*[calls(search(id=f"s{n}")) for n in range(10)])

    result = run_agent("x", llm, box())

    assert result.steps == MAX_STEPS == len(llm.seen)


# A tool call that Groq cannot read


def test_a_tool_call_that_could_not_be_read_is_tried_again_with_a_hint() -> None:
    chat = FakeChat(BadToolCall("bad json"), calls(answer_call(citations=())))

    result = run_agent("How high?", chat, box())

    assert result.answer.answered
    assert result.steps == 2
    assert chat.seen[1] == [*chat.seen[0], {"role": "user", "content": BAD_CALL_HINT}]


def test_a_second_tool_call_that_could_not_be_read_ends_the_run_without_an_answer() -> None:
    chat = FakeChat(BadToolCall("bad json"), BadToolCall("bad json"))

    result = run_agent("How high?", chat, box())

    assert result.answer == Answer(False, BAD_TOOL_CALL, (), (BAD_TOOL_CALL_PROBLEM,))
    assert result.steps == 2
    assert result.tools == ()


def test_the_failures_of_a_turn_add_up_even_when_a_good_call_comes_between() -> None:
    chat = FakeChat(BadToolCall("bad json"), calls(search()), BadToolCall("bad json"))

    result = run_agent("How high?", chat, box())

    assert result.answer.problems == (BAD_TOOL_CALL_PROBLEM,)
    assert result.tools == ("search_rules",)


def test_a_call_that_could_not_be_read_uses_a_step() -> None:
    chat = FakeChat(BadToolCall("bad json"), calls(answer_call(citations=())))

    result = run_agent("How high?", chat, box(), max_steps=1)

    assert result.answer.problems == (STEP_LIMIT_PROBLEM,)


# The last step


def names(tools: Sequence[Mapping[str, Any]]) -> list[str]:
    return [tool["function"]["name"] for tool in tools]


def test_the_last_step_offers_only_the_ending_tools_and_says_so() -> None:
    chat = FakeChat(calls(search()), calls(search()), calls(answer_call(citations=())))

    result = run_agent("How high?", chat, box(), max_steps=3)

    assert result.answer.answered
    assert [names(tools) for tools in chat.tools] == [
        ["search_rules", "open_section", "answer", "ask_user", "build_checklist"],
        ["search_rules", "open_section", "answer", "ask_user", "build_checklist"],
        ["answer", "ask_user", "build_checklist"],
    ]
    assert chat.seen[-1][-1] == {"role": "user", "content": LAST_STEP_HINT}
    assert all(LAST_STEP_HINT not in str(messages) for messages in chat.seen[:-1])


def test_with_one_step_only_the_ending_tools_are_offered_at_once() -> None:
    chat = FakeChat(calls(answer_call(citations=())))

    run_agent("How high?", chat, box(), max_steps=1)

    assert [names(tools) for tools in chat.tools] == [["answer", "ask_user", "build_checklist"]]


# ask_user


def ask_call(
    question: str = "On a scaffold, at an edge or on a ladder?", id: str = "q1"
) -> ToolCall:
    return ToolCall(id, "ask_user", json.dumps({"question": question}))


def test_a_call_to_ask_user_ends_the_turn_with_the_question() -> None:
    chat = FakeChat(calls(search()), calls(ask_call()))

    result = run_agent("At what height do I need fall protection?", chat, box())

    assert result == AgentResult(
        Answer(False, "On a scaffold, at an edge or on a ladder?", ()),
        2,
        ("search_rules", "ask_user"),
        asked=True,
    )


def test_an_ask_can_be_the_first_thing_the_agent_does() -> None:
    result = run_agent("How high?", FakeChat(calls(ask_call())), box())

    assert result.asked
    assert result.steps == 1


def test_an_answer_is_not_an_ask() -> None:
    result = run_agent("How high?", FakeChat(calls(answer_call())), box())

    assert not result.asked


def test_an_ask_without_a_question_goes_back_to_the_model() -> None:
    empty = ToolCall("q1", "ask_user", json.dumps({"question": "  "}))
    chat = FakeChat(calls(empty), calls(answer_call()))

    result = run_agent("How high?", chat, box())

    assert not result.asked
    assert result.answer.answered
    assert chat.seen[1][-1]["content"] == "error: ask_user needs 'question', a non-empty text"


def test_an_ask_that_is_not_json_goes_back_to_the_model() -> None:
    broken = ToolCall("q1", "ask_user", "not json")
    chat = FakeChat(calls(broken), calls(ask_call()))

    result = run_agent("How high?", chat, box())

    assert result.asked
    assert chat.seen[1][-1]["content"] == "error: the arguments of ask_user are not valid JSON"


def test_the_question_is_remembered_as_the_assistant_message() -> None:
    from construction_safety_rag.memory import remember

    result = run_agent("How high?", FakeChat(calls(ask_call())), box())

    history = remember([], "How high?", result.answer, 4)

    assert history[-1] == {
        "role": "assistant",
        "content": "On a scaffold, at an edge or on a ladder?",
    }


# build_checklist


def checklist_call(
    items: list[dict[str, str]] | None = None, title: str = "Guardrails"
) -> ToolCall:
    if items is None:
        items = [{"text": "Top rail 42 inches", "citation": "1926.502(b)(1)"}]
    return ToolCall("c1", "build_checklist", json.dumps({"title": title, "items": items}))


SEEN = {"1926.502(b)(1)", "1926.502(c) (part 1)"}
TOP = ChecklistItem("Top rail 42 inches", "1926.502(b)(1)")
NETS = ChecklistItem("Nets near the work", "1926.502(c)")


def test_items_that_cite_what_the_tools_showed_have_no_problems() -> None:
    assert check_items([TOP, NETS], SEEN) == []


def test_an_item_without_a_citation_is_a_problem() -> None:
    assert check_items([TOP, ChecklistItem("Wear a hat", "")], SEEN) == ["item 2 has no citation"]


def test_an_item_citing_a_section_nobody_showed_is_a_problem() -> None:
    items = [ChecklistItem("Midrail 21 inches", "1926.502(b)(2)"), TOP]

    assert check_items(items, SEEN) == [
        "item 1 cites a section that the tools did not show: 1926.502(b)(2)"
    ]


def test_each_item_has_at_most_one_problem_and_the_numbers_follow_the_order() -> None:
    items = [TOP, ChecklistItem("x", ""), ChecklistItem("y", "1926.999"), NETS]

    assert check_items(items, SEEN) == [
        "item 2 has no citation",
        "item 3 cites a section that the tools did not show: 1926.999",
    ]


def test_a_checklist_is_rendered_as_a_title_and_a_line_for_each_item() -> None:
    text = render_checklist("Guardrails", [TOP, ChecklistItem("Wear a hat", "")])

    assert text == "Guardrails\n- Top rail 42 inches (1926.502(b)(1))\n- Wear a hat"


def test_a_checklist_call_gives_an_answer_with_the_items_and_their_citations() -> None:
    items = [
        {"text": "Top rail 42 inches", "citation": "[1926.502(b)(1)]"},
        {"text": "Rail strong enough", "citation": "1926.502(b)(1)"},
    ]

    made = read_checklist_call(checklist_call(items), SEEN)

    assert not isinstance(made, str)
    answer, kept = made
    assert answer.answered
    assert answer.citations == ("1926.502(b)(1)",)
    assert answer.problems == ()
    assert answer.text.startswith("Guardrails\n- Top rail 42 inches (1926.502(b)(1))")
    assert kept == (TOP, ChecklistItem("Rail strong enough", "1926.502(b)(1)"))


def test_a_checklist_call_reports_the_problems_of_its_items() -> None:
    made = read_checklist_call(checklist_call([{"text": "x", "citation": "1926.999"}]), SEEN)

    assert not isinstance(made, str)
    assert made[0].problems == ("item 1 cites a section that the tools did not show: 1926.999",)


@pytest.mark.parametrize(
    "arguments",
    [
        "not json",
        "[]",
        json.dumps({"title": "", "items": [{"text": "x", "citation": "y"}]}),
        json.dumps({"title": "T", "items": []}),
        json.dumps({"title": "T", "items": "x"}),
        json.dumps({"title": "T", "items": [{"text": "x"}]}),
        json.dumps({"title": "T", "items": [{"text": " ", "citation": "y"}]}),
        json.dumps({"title": "T", "items": ["x"]}),
        json.dumps({"title": "T", "items": [{"text": "x", "citation": "y"}] * 9}),
    ],
)
def test_a_checklist_call_that_is_not_in_the_format_is_an_error_for_the_model(
    arguments: str,
) -> None:
    made = read_checklist_call(ToolCall("c1", "build_checklist", arguments), SEEN)

    assert isinstance(made, str) and made.startswith("error:")


def test_a_checklist_ends_the_turn_with_its_items() -> None:
    chat = FakeChat(calls(search()), calls(checklist_call()))

    result = run_agent("Make a checklist for guardrails.", chat, box())

    assert result.steps == 2
    assert result.tools == ("search_rules", "build_checklist")
    assert result.items == (TOP,)
    assert result.answer.answered and not result.asked
    assert result.answer.problems == ()


def test_a_checklist_item_that_no_tool_showed_is_kept_and_marked() -> None:
    wrong = checklist_call([{"text": "Midrail 21 inches", "citation": "1926.502(b)(2)"}])

    result = run_agent("Make a checklist.", FakeChat(calls(wrong)), box())

    assert len(result.items) == 1
    assert result.answer.problems == (
        "item 1 cites a section that the tools did not show: 1926.502(b)(2)",
    )


def test_a_checklist_with_too_many_items_goes_back_to_the_model() -> None:
    many = checklist_call([{"text": "x", "citation": "1926.502(b)(1)"}] * 9)
    chat = FakeChat(calls(search()), calls(many), calls(checklist_call()))

    result = run_agent("Make a checklist.", chat, box())

    assert result.items == (TOP,)
    assert chat.seen[2][-1]["content"].startswith("error: a checklist has at most 8 items")


def test_a_turn_that_did_not_build_a_checklist_has_no_items() -> None:
    result = run_agent("How high?", FakeChat(calls(answer_call())), box())

    assert result.items == ()
