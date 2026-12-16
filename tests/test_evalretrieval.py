import pytest

from construction_safety_rag.bm25 import Hit, Index
from construction_safety_rag.evalretrieval import (
    best_scores,
    format_gate,
    format_ranks,
    format_summary,
    make_retrievers,
    rank_questions,
)
from construction_safety_rag.evalset import Question
from construction_safety_rag.models import Chunk


def chunk(path: str, text: str) -> Chunk:
    return Chunk(path, "1926.1", "Heading", "X", text)


def answerable(id: str, text: str, *expected: str) -> Question:
    return Question(id, text, "answerable", "dev", tuple(expected), ("a fact",))


def ambiguous(id: str, text: str, *expected: str) -> Question:
    return Question(id, text, "ambiguous", "dev", tuple(expected), ("a fact", "another fact"))


def not_covered(id: str, text: str) -> Question:
    return Question(id, text, "not_covered", "dev")


class FixedSearch:
    """A search that gives, for each question text, the chunks it was told to, and remembers k."""

    def __init__(self, results: dict[str, list[str]]) -> None:
        self.results = results
        self.asked: list[tuple[str, int]] = []

    def __call__(self, question: str, top_k: int) -> list[Hit]:
        self.asked.append((question, top_k))
        return [Hit(chunk(path, ""), 1.0) for path in self.results[question]]


# rank_questions


def test_a_rank_is_found_for_each_answerable_question_in_order() -> None:
    questions = [answerable("q1", "one", "b(1)"), answerable("q2", "two", "a(1)")]
    search = FixedSearch({"one": ["a(1)", "b(1)"], "two": ["a(1)"]})

    assert rank_questions(questions, search) == [2, 1]


def test_an_ambiguous_question_is_ranked_by_the_first_of_its_cases_found() -> None:
    questions = [ambiguous("q1", "one", "b(1)", "c(1)")]
    search = FixedSearch({"one": ["a(1)", "c(1)", "b(1)"]})

    assert rank_questions(questions, search) == [2]


def test_a_question_that_is_not_covered_is_not_ranked() -> None:
    questions = [answerable("q1", "one", "a(1)"), not_covered("q2", "two")]
    search = FixedSearch({"one": ["a(1)"], "two": ["a(1)"]})

    assert rank_questions(questions, search) == [1]
    assert [text for text, _ in search.asked] == ["one"]


def test_a_missing_section_is_none() -> None:
    assert rank_questions([answerable("q1", "one", "z(1)")], FixedSearch({"one": ["a(1)"]})) == [
        None
    ]


def test_a_part_of_the_section_counts() -> None:
    search = FixedSearch({"one": ["x(1)", "a(1) (part 2)"]})

    assert rank_questions([answerable("q1", "one", "a(1)")], search) == [2]


def test_the_search_is_asked_for_depth_chunks() -> None:
    search = FixedSearch({"one": ["a(1)"]})

    rank_questions([answerable("q1", "one", "a(1)")], search, depth=7)

    assert search.asked == [("one", 7)]


# best_scores


def test_the_best_score_of_each_question_in_order_with_zero_for_no_match() -> None:
    index = Index([chunk("a(1)", "guardrail top rail"), chunk("b(1)", "trench depth")])
    questions = [answerable("q1", "guardrail", "a(1)"), not_covered("q2", "zzzz")]

    scores = best_scores(questions, index)

    assert scores[0] > 0.0
    assert scores[1] == 0.0


# format_ranks


def test_the_table_has_a_row_per_answerable_question_and_a_column_per_mode() -> None:
    questions = [
        answerable("first", "one", "a(1)"),
        not_covered("skipped", "two"),
        answerable("second", "three", "b(1)"),
    ]

    table = format_ranks(questions, {"bm25": [1, None], "vector": [3, 2]}, depth=20).splitlines()

    assert table[0].split() == ["question", "bm25", "vector"]
    assert table[1].split() == ["first", "1", "3"]
    assert table[2].split() == ["second", ">20", "2"]
    assert len(table) == 3


def test_the_table_has_a_row_for_an_ambiguous_question() -> None:
    questions = [answerable("first", "one", "a(1)"), ambiguous("second", "two", "b(1)", "c(1)")]

    table = format_ranks(questions, {"bm25": [1, 3]}, depth=20).splitlines()

    assert table[2].split() == ["second", "3"]


def test_the_missing_marker_names_the_depth() -> None:
    table = format_ranks([answerable("q", "one", "a(1)")], {"bm25": [None]}, depth=5)

    assert ">5" in table


# format_summary


def test_the_summary_gives_counts_with_intervals_and_mrr() -> None:
    summary = format_summary({"bm25": [1, None]}, depth=20)

    assert (
        summary == "    bm25  hit@1 1/2 (9%-91%)  hit@4 1/2 (9%-91%)  hit@8 1/2 (9%-91%)"
        "  hit@20 1/2 (9%-91%)  MRR 0.50"
    )


def test_the_summary_cuts_at_the_chunks_sent_to_the_model() -> None:
    summary = format_summary({"bm25": [1, 4, 5, 6]}, depth=20)

    assert "hit@1 1/4" in summary
    assert "hit@4 2/4" in summary
    assert "hit@8 4/4" in summary
    assert "hit@20 4/4" in summary


def test_the_first_place_is_not_the_second() -> None:
    assert "hit@1 1/2" in format_summary({"bm25": [2, 1]}, depth=20)


def test_the_summary_has_a_line_per_mode_in_order() -> None:
    lines = format_summary({"bm25": [1], "hybrid": [2]}, depth=20).splitlines()

    assert [line.split()[0] for line in lines] == ["bm25", "hybrid"]


# format_gate


def test_the_gate_counts_what_it_lets_through_and_what_it_stops() -> None:
    text = format_gate([8.0, 9.0, 6.0], [5.0, 8.5], min_score=7.0)

    assert "under 7.0" in text
    assert "lets through 2 of 3 answerable" in text
    assert "stops 1 of 2 not covered" in text


def test_a_score_equal_to_the_limit_is_let_through() -> None:
    text = format_gate([7.0], [7.0], min_score=7.0)

    assert "lets through 1 of 1 answerable and stops 0 of 1 not covered" in text


def test_equal_scores_of_the_two_kinds_overlap() -> None:
    assert "no limit separates them" in format_gate([8.0], [8.0])


def test_the_gate_says_when_a_limit_would_separate_the_two_kinds() -> None:
    text = format_gate([11.9, 20.0], [10.5, 11.1])

    assert "a limit between 11.1 and 11.9" in text


def test_the_gate_says_when_the_scores_overlap() -> None:
    text = format_gate([8.4, 20.0], [8.7, 5.0])

    assert "overlap" in text
    assert "8.7" in text
    assert "8.4" in text
    assert "separate" not in text.replace("no limit separates them", "")


def test_the_gate_gives_the_ranges_of_both_kinds() -> None:
    text = format_gate([11.9, 20.0], [10.5, 11.1])

    assert "answerable (2): scores from 11.9 to 20.0" in text
    assert "not covered (2): scores from 10.5 to 11.1" in text


def test_the_gate_with_only_one_kind_says_nothing_about_a_limit() -> None:
    text = format_gate([11.9], [])

    assert "not covered (0)" not in text
    assert "limit" not in text
    assert "lets through 1 of 1 answerable and stops 0 of 0 not covered" in text


# make_retrievers


def test_bm25_needs_no_database() -> None:
    index = Index([chunk("a(1)", "guardrail top rail")])

    retrievers = make_retrievers(["bm25"], index, None, None)

    assert [hit.chunk.path for hit in retrievers["bm25"]("guardrail", 5)] == ["a(1)"]


def test_vector_and_hybrid_need_the_database_and_an_embedder() -> None:
    index = Index([chunk("a(1)", "guardrail top rail")])

    with pytest.raises(ValueError, match="needs a database"):
        make_retrievers(["vector"], index, None, None)
    with pytest.raises(ValueError, match="needs a database"):
        make_retrievers(["hybrid"], index, None, None)


def test_a_connection_without_an_embedder_is_not_enough() -> None:
    with pytest.raises(ValueError, match="needs a database"):
        make_retrievers(["vector"], Index([]), object(), None)  # type: ignore[arg-type]


def test_an_unknown_mode_is_an_error() -> None:
    with pytest.raises(ValueError, match="unknown mode 'magic'"):
        make_retrievers(["magic"], Index([]), object(), object())  # type: ignore[arg-type]


def test_summary_leaves_out_the_wider_cut_off_when_the_depth_does_not_go_past_it() -> None:
    assert "hit@8" not in format_summary({"bm25": [1, 4]}, depth=6)
