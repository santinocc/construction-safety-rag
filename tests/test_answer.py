import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from construction_safety_rag.answer import (
    ANSWER_SCHEMA,
    DEFAULT_LEVEL,
    LEVELS,
    MIN_SCORE,
    NOT_COVERED,
    RERANK_MIN_SCORE,
    SYSTEM_PROMPT,
    TOP_K,
    Answer,
    BadAnswer,
    answer_question,
    below_gate,
    check_citations,
    clean_citation,
    format_context,
    hit_gate,
    parse_answer,
    system_prompt,
)
from construction_safety_rag.bm25 import Hit, Index
from construction_safety_rag.chunks import build_chunks
from construction_safety_rag.models import Chunk
from construction_safety_rag.parser import load_sections


def chunk(path: str, text: str, heading: str = "Guardrails") -> Chunk:
    return Chunk(path=path, section_id="1926.502", heading=heading, subpart="M", text=text)


def hit(path: str, text: str = "text", heading: str = "Guardrails") -> Hit:
    return Hit(chunk(path, text, heading), 1.0)


class FakeLLM:
    """Stands in for the model: sends back a fixed answer and remembers what it was asked."""

    def __init__(self, raw: str) -> None:
        self.raw = raw
        self.calls: list[tuple[str, str, Mapping[str, Any]]] = []

    def complete(self, system: str, user: str, schema: Mapping[str, Any]) -> str:
        self.calls.append((system, user, schema))
        return self.raw


def reply(
    answered: bool = True, answer: str = "42 inches.", citations: list[str] | None = None
) -> str:
    return json.dumps({"answered": answered, "answer": answer, "citations": citations or []})


CHUNKS = [
    chunk("1926.502(b)(1)", "The top rail must be 42 inches high"),
    chunk("1926.502(b)(2)", "Midrails are 21 inches high"),
    chunk("1926.502(c)", "Safety nets must be near the work", heading="Nets"),
]


# format_context


def test_an_excerpt_is_its_label_and_heading_then_its_text() -> None:
    assert format_context([hit("1926.502(b)(1)", "Top rail 42 inches")]) == (
        "[1926.502(b)(1)] Guardrails\nTop rail 42 inches"
    )


def test_excerpts_are_separated_by_a_blank_line_in_order() -> None:
    context = format_context([hit("b", "second"), hit("a", "first", heading="Other")])

    assert context == "[b] Guardrails\nsecond\n\n[a] Other\nfirst"


def test_no_hits_make_an_empty_context() -> None:
    assert format_context([]) == ""


# parse_answer


def test_a_valid_answer_is_read() -> None:
    raw = reply(True, "The rail is 42 inches.", ["a", "b"])

    assert parse_answer(raw) == Answer(True, "The rail is 42 inches.", ("a", "b"))


def test_a_refusal_is_read() -> None:
    assert parse_answer(reply(False, "Not covered.")) == Answer(False, "Not covered.", ())


@pytest.mark.parametrize(
    "raw",
    [
        "not json at all",
        "",
        "[1, 2]",
        '"text"',
        "{}",
        '{"answered": true, "answer": "x"}',
        '{"answered": true, "citations": []}',
        '{"answer": "x", "citations": []}',
        '{"answered": "yes", "answer": "x", "citations": []}',
        '{"answered": true, "answer": 5, "citations": []}',
        '{"answered": true, "answer": "x", "citations": "a"}',
        '{"answered": true, "answer": "x", "citations": [1, 2]}',
        '{"answered": true, "answer": "x", "citations": ["a", null]}',
    ],
)
def test_an_answer_that_is_not_what_we_asked_for_is_refused(raw: str) -> None:
    with pytest.raises(BadAnswer):
        parse_answer(raw)


def test_extra_fields_are_ignored() -> None:
    raw = '{"answered": true, "answer": "x", "citations": [], "mood": "happy"}'

    assert parse_answer(raw) == Answer(True, "x", ())


# clean_citation


def test_a_citation_without_brackets_is_unchanged() -> None:
    assert clean_citation("1926.502(b)(1)") == "1926.502(b)(1)"


def test_the_square_brackets_around_a_citation_are_removed() -> None:
    assert clean_citation("[1926.502(b)(1)]") == "1926.502(b)(1)"


def test_spaces_outside_and_inside_the_brackets_are_removed() -> None:
    assert clean_citation("  [ 1926.502(b)(1) ]  ") == "1926.502(b)(1)"


def test_spaces_without_brackets_are_removed() -> None:
    assert clean_citation(" 1926.502(b)(1) ") == "1926.502(b)(1)"


def test_a_bracket_without_a_partner_stays() -> None:
    assert clean_citation("[1926.502(b)(1)") == "[1926.502(b)(1)"
    assert clean_citation("1926.502(b)(1)]") == "1926.502(b)(1)]"


def test_only_one_pair_of_brackets_is_removed() -> None:
    assert clean_citation("[[a]]") == "[a]"


def test_a_part_name_keeps_its_parentheses() -> None:
    assert clean_citation("[1926.450(b) (part 2)]") == "1926.450(b) (part 2)"


def test_a_heading_after_the_brackets_is_removed() -> None:
    assert clean_citation("[1926.502(b)(1)] Guardrail systems") == "1926.502(b)(1)"


def test_the_heading_of_a_part_of_an_appendix_is_removed() -> None:
    cited = (
        "[(Non-mandatory) Appendix A to Subpart L of Part 1926 (part 8)] Scaffold Specifications"
    )

    assert clean_citation(cited) == "(Non-mandatory) Appendix A to Subpart L of Part 1926 (part 8)"


def test_a_bracket_in_the_heading_does_not_change_the_citation() -> None:
    assert clean_citation("[a] heading [x]") == "a"


def test_parse_answer_cleans_the_citations() -> None:
    raw = reply(citations=["[a]", " b ", "c"])

    assert parse_answer(raw).citations == ("a", "b", "c")


def test_a_bracketed_citation_of_a_sent_chunk_is_not_a_problem() -> None:
    llm = FakeLLM(reply(citations=["[1926.502(b)(1)]"]))

    answer = answer_question("top rail height", Index(CHUNKS), llm, min_score=0)

    assert answer.citations == ("1926.502(b)(1)",)
    assert answer.problems == ()


# check_citations


def test_citations_among_the_hits_are_fine() -> None:
    hits = [hit("a"), hit("b")]

    assert check_citations(["b", "a"], hits) == []


def test_the_unknown_citations_come_back_in_the_order_cited() -> None:
    hits = [hit("a")]

    assert check_citations(["x", "a", "y"], hits) == ["x", "y"]


def test_no_citations_have_no_problems() -> None:
    assert check_citations([], [hit("a")]) == []


def test_a_citation_must_match_the_whole_path() -> None:
    assert check_citations(["1926.502(b)"], [hit("1926.502(b)(1)")]) == ["1926.502(b)"]


def test_a_section_is_found_among_the_parts_that_were_sent() -> None:
    assert check_citations(["1926.450(b)"], [hit("1926.450(b) (part 2)")]) == []


def test_a_part_that_was_not_sent_is_not_found() -> None:
    assert check_citations(["1926.450(b) (part 2)"], [hit("1926.450(b)")]) == [
        "1926.450(b) (part 2)"
    ]
    assert check_citations(["1926.450(b) (part 3)"], [hit("1926.450(b) (part 2)")]) == [
        "1926.450(b) (part 3)"
    ]


def test_a_longer_citation_than_the_path_is_not_found() -> None:
    assert check_citations(["1926.450(b)(1)"], [hit("1926.450(b)")]) == ["1926.450(b)(1)"]


def test_another_section_with_parts_is_not_found() -> None:
    assert check_citations(["1926.450(b)"], [hit("1926.450(bb) (part 1)")]) == ["1926.450(b)"]


# answer_question


def test_a_question_with_no_matching_word_does_not_call_the_model() -> None:
    llm = FakeLLM(reply())

    answer = answer_question("pizza recipe", Index(CHUNKS), llm, min_score=0)

    assert answer == Answer(False, NOT_COVERED, ())
    assert llm.calls == []


def test_a_best_score_under_the_minimum_does_not_call_the_model() -> None:
    llm = FakeLLM(reply())

    answer = answer_question("top rail", Index(CHUNKS), llm, min_score=1000)

    assert answer == Answer(False, NOT_COVERED, ())
    assert llm.calls == []


def test_a_best_score_at_the_minimum_does_call_the_model() -> None:
    index = Index(CHUNKS)
    best = index.scores("top rail")
    llm = FakeLLM(reply(citations=["1926.502(b)(1)"]))

    answer_question("top rail", index, llm, min_score=max(best))

    assert len(llm.calls) == 1


def test_a_good_answer_comes_back_without_problems() -> None:
    llm = FakeLLM(reply(True, "42 inches.", ["1926.502(b)(1)"]))

    answer = answer_question("How high is the top rail?", Index(CHUNKS), llm, min_score=0)

    assert answer == Answer(True, "42 inches.", ("1926.502(b)(1)",), ())


def test_the_model_gets_the_prompt_the_excerpts_the_question_and_the_schema() -> None:
    llm = FakeLLM(reply(citations=["1926.502(b)(1)"]))

    answer_question("How high is the top rail?", Index(CHUNKS), llm, min_score=0)

    ((system, user, schema),) = llm.calls
    assert system == SYSTEM_PROMPT
    assert schema == ANSWER_SCHEMA
    assert "[1926.502(b)(1)] Guardrails\nThe top rail must be 42 inches high" in user
    assert user.endswith("Question: How high is the top rail?")


def test_only_the_best_chunks_are_sent() -> None:
    chunks = [chunk(f"p{n}", "rail " * (n + 1)) for n in range(6)]
    llm = FakeLLM(reply(citations=["p0"]))

    answer_question("rail", Index(chunks), llm, top_k=2, min_score=0)

    user = llm.calls[0][1]
    assert user.count("[p") == 2


def test_the_default_is_four_chunks() -> None:
    chunks = [chunk(f"p{n}", "rail") for n in range(6)]
    llm = FakeLLM(reply(citations=["p0"]))

    answer_question("rail", Index(chunks), llm, min_score=0)

    assert TOP_K == 4
    assert llm.calls[0][1].count("[p") == TOP_K


def test_a_citation_that_was_not_sent_is_a_problem() -> None:
    llm = FakeLLM(reply(True, "42 inches.", ["1926.502(b)(1)", "1926.999(z)"]))

    answer = answer_question("top rail", Index(CHUNKS), llm, min_score=0)

    assert answer.answered
    assert len(answer.problems) == 1
    assert "1926.999(z)" in answer.problems[0]
    assert "1926.502(b)(1)" not in answer.problems[0]


def test_an_answer_without_citations_is_a_problem() -> None:
    llm = FakeLLM(reply(True, "42 inches.", []))

    answer = answer_question("top rail", Index(CHUNKS), llm, min_score=0)

    assert answer.problems == ("the answer has no citations",)


def test_a_refusal_by_the_model_is_not_a_problem() -> None:
    llm = FakeLLM(reply(False, "The excerpts do not cover this.", []))

    answer = answer_question("top rail", Index(CHUNKS), llm, min_score=0)

    assert answer == Answer(False, "The excerpts do not cover this.", (), ())


def test_a_broken_answer_from_the_model_is_an_error() -> None:
    with pytest.raises(BadAnswer):
        answer_question("top rail", Index(CHUNKS), FakeLLM("sorry"), min_score=0)


# the same, on the real text


@pytest.fixture(scope="module")
def real_index() -> Index:
    return Index(build_chunks(load_sections(Path("data/ecfr"))))


def test_a_real_question_reaches_the_model_with_the_guardrail_rule(real_index: Index) -> None:
    llm = FakeLLM(reply(True, "42 inches.", ["1926.502(b)(1)"]))

    answer = answer_question("How high must the top rail of a guardrail be?", real_index, llm)

    assert len(llm.calls) == 1
    assert "[1926.502(b)(1)]" in llm.calls[0][1]
    assert answer.problems == ()


@pytest.mark.parametrize("question", ["pizza recipe", "How do I bake a cake?"])
def test_a_question_about_something_else_is_not_covered_on_the_real_text(
    real_index: Index, question: str
) -> None:
    llm = FakeLLM(reply())

    answer = answer_question(question, real_index, llm)

    assert answer == Answer(False, NOT_COVERED, ())
    assert llm.calls == []


def test_the_minimum_score_is_the_one_we_measured() -> None:
    assert MIN_SCORE == 7.0


# the retriever


def test_a_given_retriever_decides_which_chunks_are_sent() -> None:
    llm = FakeLLM(reply(citations=["1926.502(b)(2)"]))
    chosen = [Hit(CHUNKS[1], 0.5)]

    answer = answer_question(
        "top rail", Index(CHUNKS), llm, min_score=0, retrieve=lambda question, top_k: chosen
    )

    (call,) = llm.calls
    assert "[1926.502(b)(2)]" in call[1]
    assert "[1926.502(b)(1)]" not in call[1]
    assert answer.problems == ()


def test_the_retriever_gets_the_question_and_top_k() -> None:
    seen: list[tuple[str, int]] = []

    def retrieve(question: str, top_k: int) -> list[Hit]:
        seen.append((question, top_k))
        return [Hit(CHUNKS[0], 1.0)]

    answer_question(
        "top rail", Index(CHUNKS), FakeLLM(reply()), top_k=3, min_score=0, retrieve=retrieve
    )

    assert seen == [("top rail", 3)]


def test_the_gate_uses_bm25_even_with_another_retriever() -> None:
    llm = FakeLLM(reply())
    retrieve_calls: list[str] = []

    def retrieve(question: str, top_k: int) -> list[Hit]:
        retrieve_calls.append(question)
        return [Hit(CHUNKS[0], 1.0)]

    answer = answer_question("pizza recipe", Index(CHUNKS), llm, min_score=0, retrieve=retrieve)

    assert answer == Answer(False, NOT_COVERED, ())
    assert llm.calls == []
    assert retrieve_calls == []


def test_a_retriever_that_finds_nothing_is_not_covered() -> None:
    llm = FakeLLM(reply())

    answer = answer_question(
        "top rail", Index(CHUNKS), llm, min_score=0, retrieve=lambda question, top_k: []
    )

    assert answer == Answer(False, NOT_COVERED, ())
    assert llm.calls == []


def test_a_citation_must_be_one_the_retriever_found() -> None:
    llm = FakeLLM(reply(citations=["1926.502(b)(1)"]))
    chosen = [Hit(CHUNKS[1], 0.5)]  # (b)(1) matches the question but was not retrieved

    answer = answer_question(
        "top rail", Index(CHUNKS), llm, min_score=0, retrieve=lambda question, top_k: chosen
    )

    assert answer.problems == ("it cites sections that were not in the text sent: 1926.502(b)(1)",)


def test_the_section_of_a_part_that_was_sent_is_not_a_problem() -> None:
    chunks = [chunk("1926.450(b) (part 2)", "rail")]
    llm = FakeLLM(reply(True, "A rail.", ["1926.450(b)"]))

    answer = answer_question("rail", Index(chunks), llm, min_score=0)

    assert answer.problems == ()


# system_prompt and the levels


def test_the_standard_level_is_the_default_and_the_prompt_we_always_had() -> None:
    assert DEFAULT_LEVEL == "standard"
    assert system_prompt() == SYSTEM_PROMPT
    assert system_prompt("standard") == SYSTEM_PROMPT
    assert LEVELS["standard"] in SYSTEM_PROMPT


def test_each_level_puts_its_style_in_the_prompt() -> None:
    for level, style in LEVELS.items():
        assert style in system_prompt(level)


def test_the_levels_give_different_prompts() -> None:
    assert len({system_prompt(level) for level in LEVELS}) == len(LEVELS)


def test_only_the_style_changes_between_levels() -> None:
    prompts = {system_prompt(level).replace(LEVELS[level], "STYLE") for level in LEVELS}

    assert len(prompts) == 1


def test_an_unknown_level_is_an_error_that_names_the_levels() -> None:
    with pytest.raises(ValueError, match=r"loud.*plain, standard, expert"):
        system_prompt("loud")


def test_the_level_of_the_question_reaches_the_model() -> None:
    llm = FakeLLM(reply(citations=["1926.502(b)(1)"]))

    answer_question("How high is the top rail?", Index(CHUNKS), llm, min_score=0, level="plain")

    ((system, _, _),) = llm.calls
    assert system == system_prompt("plain")


def test_an_unknown_level_is_refused_before_the_model_is_called() -> None:
    llm = FakeLLM(reply())

    with pytest.raises(ValueError):
        answer_question("top rail", Index(CHUNKS), llm, min_score=0, level="loud")

    assert llm.calls == []


def test_a_level_that_is_not_standard_starts_by_asking_whether_the_excerpts_answer() -> None:
    assert LEVELS["standard"] in SYSTEM_PROMPT
    for level in ("plain", "expert"):
        assert LEVELS[level].startswith("If the excerpts answer the question")
        assert LEVELS[level].endswith("follow the rules above.")


def test_the_plain_level_keeps_the_numbers_and_their_conditions() -> None:
    assert "every number, unit and condition" in LEVELS["plain"]


# below_gate and hit_gate


def scored(*scores: float) -> list[Hit]:
    return [Hit(chunk(f"1926.502({n})", "text"), score) for n, score in enumerate(scores)]


def test_hits_whose_best_score_is_under_the_threshold_are_too_weak() -> None:
    assert below_gate(scored(-5.0, -3.0), -2.0) is True
    assert below_gate(scored(1.0, -3.0), -2.0) is False


def test_a_score_equal_to_the_threshold_is_not_too_weak() -> None:
    assert below_gate(scored(-2.0, -4.0), -2.0) is False


def test_the_order_of_the_hits_does_not_matter_to_the_gate() -> None:
    assert below_gate(scored(-9.0, -1.0, -5.0), -2.0) is False
    assert below_gate(scored(-1.0, -9.0, -5.0), -2.0) is False


def test_no_hits_are_too_weak() -> None:
    assert below_gate([], -2.0) is True


def test_only_the_rerank_search_has_a_limit_for_its_hits() -> None:
    assert hit_gate("rerank") == RERANK_MIN_SCORE
    assert hit_gate("hybrid") is None
    assert hit_gate("bm25") is None
    assert hit_gate("vector") is None


def test_weak_hits_are_not_covered_and_the_model_is_not_called() -> None:
    llm = FakeLLM(reply())

    answer = answer_question(
        "top rail",
        Index(CHUNKS),
        llm,
        min_score=0,
        retrieve=lambda question, top_k: scored(-5.0),
        min_hit_score=-2.0,
    )

    assert answer == Answer(False, NOT_COVERED, ())
    assert llm.calls == []


def test_strong_hits_go_to_the_model_with_a_limit_on() -> None:
    llm = FakeLLM(reply(citations=["1926.502(0)"]))

    answer = answer_question(
        "top rail",
        Index(CHUNKS),
        llm,
        min_score=0,
        retrieve=lambda question, top_k: scored(3.0),
        min_hit_score=-2.0,
    )

    assert answer.answered
    assert len(llm.calls) == 1


def test_without_a_limit_weak_hits_still_go_to_the_model() -> None:
    llm = FakeLLM(reply())

    answer_question(
        "top rail",
        Index(CHUNKS),
        llm,
        min_score=0,
        retrieve=lambda question, top_k: scored(-5.0),
    )

    assert len(llm.calls) == 1
