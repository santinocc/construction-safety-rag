import json

from construction_safety_rag.agenttools import NO_EXCERPTS, TOOLS, ToolBox
from construction_safety_rag.bm25 import Hit, Index
from construction_safety_rag.llm import ToolCall
from construction_safety_rag.models import Chunk


def chunk(path: str, text: str, heading: str = "Guardrails") -> Chunk:
    return Chunk(path=path, section_id="1926.502", heading=heading, subpart="M", text=text)


CHUNKS = [
    chunk("1926.502(b)(1)", "The top rail must be 42 inches high"),
    chunk("1926.502(b)(2)", "Midrails are 21 inches high"),
    chunk("1926.502(c) (part 1)", "Safety nets must be near the work", heading="Nets"),
    chunk("1926.502(c) (part 2)", "Nets are inspected every week", heading="Nets"),
]


def call(name: str, **arguments: object) -> ToolCall:
    return ToolCall("c1", name, json.dumps(arguments))


def box() -> ToolBox:
    return ToolBox(Index(CHUNKS))


def test_the_tools_are_described_for_the_model() -> None:
    names = [tool["function"]["name"] for tool in TOOLS]

    assert names == ["search_rules", "open_section", "answer", "ask_user", "build_checklist"]
    for tool in TOOLS:
        assert tool["function"]["parameters"]["additionalProperties"] is False


def test_a_search_shows_the_best_excerpts_with_their_labels() -> None:
    result = box().run(call("search_rules", query="top rail height"))

    assert result.startswith("[1926.502(b)(1)] Guardrails\nThe top rail must be 42 inches high")


def test_a_search_uses_the_retriever_it_was_given() -> None:
    chosen = [Hit(CHUNKS[1], 1.0)]
    toolbox = ToolBox(Index(CHUNKS), retrieve=lambda query, top_k: chosen)

    result = toolbox.run(call("search_rules", query="anything"))

    assert result.startswith("[1926.502(b)(2)]")


def test_a_search_without_results_says_so_and_shows_nothing() -> None:
    toolbox = box()

    assert toolbox.run(call("search_rules", query="pizza")) == NO_EXCERPTS
    assert toolbox.seen == set()


def test_opening_a_section_shows_all_its_parts() -> None:
    toolbox = box()

    result = toolbox.run(call("open_section", path="1926.502(c)"))

    assert "[1926.502(c) (part 1)]" in result and "[1926.502(c) (part 2)]" in result
    assert "top rail" not in result


def test_opening_a_section_that_does_not_exist_is_an_error_text() -> None:
    assert box().run(call("open_section", path="1926.999")).startswith("error: there is no section")


def test_the_sections_shown_are_remembered() -> None:
    toolbox = box()

    toolbox.run(call("search_rules", query="top rail"))
    toolbox.run(call("open_section", path="1926.502(c)"))
    toolbox.run(call("open_section", path="1926.999"))

    assert "1926.502(b)(1)" in toolbox.seen
    assert {"1926.502(c) (part 1)", "1926.502(c) (part 2)"} <= toolbox.seen
    assert "1926.999" not in toolbox.seen


def test_an_unknown_tool_is_an_error_that_names_the_tools() -> None:
    result = box().run(call("delete_everything"))

    assert result.startswith("error: unknown tool 'delete_everything'")
    assert "search_rules, open_section" in result


def test_arguments_that_are_not_json_are_an_error_text() -> None:
    result = box().run(ToolCall("c1", "search_rules", "{not json"))

    assert result == "error: the arguments of search_rules are not valid JSON"


def test_a_missing_or_empty_argument_is_an_error_text() -> None:
    toolbox = box()

    for arguments in ("{}", '{"query": ""}', '{"query": "  "}', '{"query": 5}', "[1]", '"x"'):
        result = toolbox.run(ToolCall("c1", "search_rules", arguments))
        assert result == "error: search_rules needs 'query', a non-empty text", arguments
