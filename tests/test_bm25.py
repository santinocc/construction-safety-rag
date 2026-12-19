import pytest

from construction_safety_rag.bm25 import K1, B, Index, idf, search, term_score, tokenize
from construction_safety_rag.models import Chunk


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Fall Protection", ["fall", "protection"]),
        ("", []),
        ("   ...  ", []),
        ("at 1926.501.", ["at", "1926.501"]),
        ("6.5 feet", ["6.5", "feet"]),
        ("version 1.2.3", ["version", "1.2.3"]),
        ("(b)(1)(i)", ["b", "1", "i"]),
        ("1926.501(b)(1)", ["1926.501", "b", "1"]),
        ("a 6-foot (1.8 m) drop", ["a", "6", "foot", "1.8", "m", "drop"]),
        ("guardrail/toeboard", ["guardrail", "toeboard"]),
        ("employee's", ["employee", "s"]),
        ("end. 2 feet", ["end", "2", "feet"]),
        ("snake_case", ["snake", "case"]),
        ("construcción segura", ["construcción", "segura"]),
    ],
)
def test_tokenize(text: str, expected: list[str]) -> None:
    assert tokenize(text) == expected


def test_a_word_in_one_document_is_worth_more_than_a_word_in_most() -> None:
    assert idf(10, 1) > idf(10, 5) > idf(10, 9)


def test_idf_has_the_expected_value() -> None:
    assert idf(10, 1) == pytest.approx(1.9924, abs=1e-4)
    assert idf(3, 3) == pytest.approx(0.1335, abs=1e-4)


def test_a_word_in_every_document_is_still_worth_something() -> None:
    assert idf(5, 5) > 0
    assert idf(1, 1) > 0


def test_a_word_that_is_not_there_scores_nothing() -> None:
    assert term_score(0, 10, 10) == 0


def test_a_word_once_in_an_average_document() -> None:
    assert term_score(1, 10, 10) == pytest.approx(1.0)


def test_more_occurrences_score_more_but_less_than_double() -> None:
    once = term_score(1, 10, 10)
    twice = term_score(2, 10, 10)
    assert twice > once
    assert twice < 2 * once


def test_a_score_never_goes_above_k1_plus_one() -> None:
    assert term_score(1000, 10, 10) < K1 + 1
    assert term_score(1000, 10, 10) == pytest.approx(K1 + 1, abs=0.01)


def test_a_longer_document_scores_less() -> None:
    assert term_score(1, 20, 10) < term_score(1, 10, 10) < term_score(1, 5, 10)


def test_the_length_value_is_known() -> None:
    assert term_score(1, 20, 10) == pytest.approx(0.68966, abs=1e-5)


def test_without_the_length_penalty_all_lengths_score_the_same() -> None:
    assert term_score(2, 50, 10, b=0) == term_score(2, 5, 10, b=0)


def test_with_k1_zero_a_word_counts_once_however_often_it_appears() -> None:
    assert term_score(1, 10, 10, k1=0) == term_score(7, 10, 10, k1=0) == 1


def test_the_defaults_are_the_usual_ones() -> None:
    assert (K1, B) == (1.5, 0.75)


def test_an_index_cuts_the_chunks_and_the_questions_with_the_tokenizer_it_was_given() -> None:
    from construction_safety_rag.japanese import tokenize as japanese

    chunks = [
        Chunk(path="第518条第1項", section_id="第518条", heading="作業床の設置等", subpart="墜落等",
              text="高さが二メートル以上の箇所で作業を行う場合"),
        Chunk(path="第552条第1項", section_id="第552条", heading="架設通路", subpart="通路等",
              text="勾配は、三十度以下とすること。"),
    ]  # fmt: skip

    english = search(Index(chunks), "架設通路の勾配", 2)
    bigrams = search(Index(chunks, tokenizer=japanese), "架設通路の勾配", 2)

    assert english == []  # the whole question is one "word" that no chunk has
    assert [hit.chunk.path for hit in bigrams] == ["第552条第1項"]
    assert search(Index(chunks, tokenizer=japanese), "2メートル", 1)[0].chunk.path == "第518条第1項"
