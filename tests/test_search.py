from pathlib import Path

import pytest

from construction_safety_rag.bm25 import Index, search
from construction_safety_rag.chunks import build_chunks
from construction_safety_rag.models import Chunk
from construction_safety_rag.parser import load_sections


def chunk(path: str, text: str, heading: str = "Heading") -> Chunk:
    return Chunk(path=path, section_id="1926.1", heading=heading, subpart="M", text=text)


# Three chunks: "guardrail" is in two of them, "toeboard" in one, and the third has neither.
GUARDRAIL = chunk("a", "A guardrail needs a top rail")
BOTH = chunk("b", "A guardrail and a toeboard")
OTHER = chunk("c", "Ladders need rungs")


def test_there_is_one_score_per_chunk() -> None:
    assert len(Index([GUARDRAIL, BOTH, OTHER]).scores("guardrail")) == 3


def test_no_chunks_give_no_scores() -> None:
    assert Index([]).scores("guardrail") == []


def test_a_chunk_with_the_word_scores_and_one_without_does_not() -> None:
    scores = Index([GUARDRAIL, OTHER]).scores("guardrail")

    assert scores[0] > 0
    assert scores[1] == 0


def test_the_question_can_be_in_any_case() -> None:
    index = Index([GUARDRAIL, OTHER])

    assert index.scores("GuardRail") == index.scores("guardrail")


def test_a_word_that_no_chunk_has_scores_nothing() -> None:
    assert Index([GUARDRAIL, OTHER]).scores("pizza") == [0, 0]


def test_an_empty_question_scores_nothing() -> None:
    assert Index([GUARDRAIL, OTHER]).scores("") == [0, 0]


def test_the_heading_is_searched_too() -> None:
    chunks = [chunk("a", "Each employee", heading="Scaffolds"), chunk("b", "Each employee")]

    assert Index(chunks).scores("scaffolds") == [pytest.approx(0.6931, abs=1e-4), 0]


def test_a_rare_word_counts_more_than_a_common_one() -> None:
    scores_rare = Index([GUARDRAIL, BOTH, OTHER]).scores("toeboard")
    scores_common = Index([GUARDRAIL, BOTH, OTHER]).scores("guardrail")

    assert scores_rare[1] > scores_common[1]


def test_the_scores_of_the_words_add_up() -> None:
    index = Index([GUARDRAIL, BOTH, OTHER])
    both = index.scores("guardrail toeboard")
    one, other = index.scores("guardrail"), index.scores("toeboard")

    assert both == pytest.approx([a + b for a, b in zip(one, other, strict=True)])


def test_a_word_repeated_in_the_question_counts_once() -> None:
    index = Index([GUARDRAIL, BOTH, OTHER])

    assert index.scores("guardrail guardrail") == index.scores("guardrail")


def test_a_shorter_chunk_scores_higher_for_the_same_word() -> None:
    short = chunk("a", "guardrail")
    long = chunk("b", "guardrail " + "word " * 30)

    first, second = Index([short, long]).scores("guardrail")

    assert first > second


def test_the_length_penalty_can_be_turned_off() -> None:
    short = chunk("a", "guardrail")
    long = chunk("b", "guardrail " + "word " * 30)

    first, second = Index([short, long], b=0).scores("guardrail")

    assert first == second


def test_with_k1_zero_a_word_twice_scores_the_same_as_once() -> None:
    once = chunk("a", "guardrail x x x")
    twice = chunk("b", "guardrail guardrail x x")

    first, second = Index([once, twice], k1=0).scores("guardrail")

    assert first == second


def test_a_word_twice_scores_higher_than_once_in_chunks_of_the_same_length() -> None:
    once = chunk("a", "guardrail x x x")
    twice = chunk("b", "guardrail guardrail x x")

    first, second = Index([once, twice]).scores("guardrail")

    assert second > first


def test_a_number_with_dots_is_one_word() -> None:
    chunks = [chunk("a", "see 1926.501 for this"), chunk("b", "see 1926.502 for this")]

    assert Index(chunks).scores("1926.501")[1] == 0
    assert Index(chunks).scores("1926")[0] == 0


def test_the_score_has_the_expected_value() -> None:
    # Chunk a has 2 words and chunk b has 4, so the average is 3; idf(2, 1) is ln 2 = 0.6931 and
    # term_score(1, 2, 3) is 2.5 / 2.125 = 1.1765.
    chunks = [chunk("a", "guardrail", heading="x"), chunk("b", "ladder ladder ladder", heading="x")]

    assert Index(chunks).scores("guardrail")[0] == pytest.approx(0.8155, abs=1e-4)


def test_search_gives_the_best_chunk_first_with_its_score() -> None:
    hits = search(Index([OTHER, GUARDRAIL, BOTH]), "toeboard guardrail")

    assert [hit.chunk.path for hit in hits] == ["b", "a"]
    assert hits[0].score > hits[1].score > 0


def test_search_gives_at_most_top_k_hits() -> None:
    chunks = [chunk(str(n), "guardrail") for n in range(4)]

    assert len(search(Index(chunks), "guardrail", top_k=2)) == 2


def test_search_never_gives_a_chunk_that_scores_zero() -> None:
    hits = search(Index([GUARDRAIL, OTHER]), "guardrail", top_k=5)

    assert [hit.chunk.path for hit in hits] == ["a"]


def test_search_gives_nothing_when_no_word_matches() -> None:
    assert search(Index([GUARDRAIL, OTHER]), "pizza") == []


def test_chunks_with_the_same_score_keep_the_order_of_the_text() -> None:
    chunks = [chunk(path, "guardrail") for path in ("c", "a", "b")]

    assert [hit.chunk.path for hit in search(Index(chunks), "guardrail")] == ["c", "a", "b"]


@pytest.fixture(scope="module")
def real_index() -> Index:
    return Index(build_chunks(load_sections(Path("data/ecfr"))))


def test_the_guardrail_height_is_among_the_first_hits_on_the_real_text(real_index: Index) -> None:
    hits = search(real_index, "How high must the top rail of a guardrail be?", top_k=5)

    assert "1926.502(b)(1)" in [hit.chunk.path for hit in hits]


def test_a_question_about_something_else_finds_nothing_on_the_real_text(real_index: Index) -> None:
    assert search(real_index, "pizza recipe") == []
