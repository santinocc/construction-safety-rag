import pytest

from construction_safety_rag.bm25 import Hit
from construction_safety_rag.fusion import RRF_K, rrf
from construction_safety_rag.models import Chunk


def hit(path: str, score: float = 0.0, text: str = "text") -> Hit:
    return Hit(Chunk(path, "1926.502", "Guardrails", "M", text), score)


def paths(hits: list[Hit]) -> list[str]:
    return [h.chunk.path for h in hits]


def test_no_lists_give_no_hits() -> None:
    assert rrf([]) == []
    assert rrf([[], []]) == []


def test_one_list_keeps_its_order_with_scores_from_the_place() -> None:
    result = rrf([[hit("a"), hit("b"), hit("c")]])

    assert paths(result) == ["a", "b", "c"]
    assert [h.score for h in result] == [
        pytest.approx(1 / (RRF_K + 1)),
        pytest.approx(1 / (RRF_K + 2)),
        pytest.approx(1 / (RRF_K + 3)),
    ]


def test_the_default_constant_is_sixty() -> None:
    assert RRF_K == 60


def test_a_chunk_in_two_lists_gets_the_sum_of_its_two_scores() -> None:
    result = rrf([[hit("a"), hit("b")], [hit("c"), hit("a")]])

    scores = {h.chunk.path: h.score for h in result}
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["b"] == pytest.approx(1 / 62)
    assert scores["c"] == pytest.approx(1 / 61)


def test_a_chunk_that_both_lists_rank_well_beats_one_that_only_one_list_ranks_first() -> None:
    result = rrf([[hit("x"), hit("y")], [hit("z"), hit("y")]])

    assert paths(result)[0] == "y"


def test_the_scores_of_the_input_are_ignored() -> None:
    result = rrf([[hit("a", 0.001), hit("b", 9999.0)], [hit("c", 0.5)]])

    assert paths(result) == ["a", "c", "b"]


def test_equal_scores_keep_the_order_of_first_appearance() -> None:
    assert paths(rrf([[hit("x")], [hit("z")]])) == ["x", "z"]
    assert paths(rrf([[hit("z")], [hit("x")]])) == ["z", "x"]


def test_the_constant_can_be_changed() -> None:
    result = rrf([[hit("a"), hit("b")]], k=10)

    assert [h.score for h in result] == [pytest.approx(1 / 11), pytest.approx(1 / 12)]


def test_a_constant_of_zero_gives_one_over_the_place() -> None:
    result = rrf([[hit("a"), hit("b")]], k=0)

    assert [h.score for h in result] == [pytest.approx(1.0), pytest.approx(0.5)]


def test_three_lists_are_combined() -> None:
    result = rrf([[hit("a"), hit("b")], [hit("b"), hit("a")], [hit("b"), hit("c")]])

    assert paths(result) == ["b", "a", "c"]
    assert result[0].score == pytest.approx(1 / 62 + 1 / 61 + 1 / 61)


def test_the_chunk_comes_from_the_first_list_that_has_it() -> None:
    result = rrf([[hit("a", text="from the first")], [hit("a", text="from the second")]])

    assert [h.chunk.text for h in result] == ["from the first"]


def test_the_inputs_are_not_changed() -> None:
    first, second = [hit("a", 5.0), hit("b", 4.0)], [hit("b", 0.9)]

    rrf([first, second])

    assert first == [hit("a", 5.0), hit("b", 4.0)]
    assert second == [hit("b", 0.9)]


def test_an_empty_list_among_others_changes_nothing() -> None:
    assert rrf([[hit("a"), hit("b")], []]) == rrf([[hit("a"), hit("b")]])
