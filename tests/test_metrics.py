import pytest

from construction_safety_rag.metrics import first_rank, hits_at, mrr, wilson_interval

# first_rank


def test_first_rank_is_counted_from_one() -> None:
    assert first_rank(["a(1)"], ["a(1)", "b(1)"]) == 1
    assert first_rank(["b(1)"], ["a(1)", "b(1)", "c(1)"]) == 2


def test_first_rank_is_the_first_match_when_there_are_several() -> None:
    assert first_rank(["c(1)"], ["a(1)", "c(1)", "c(1)"]) == 2


def test_first_rank_takes_the_best_of_several_expected_sections() -> None:
    assert first_rank(["c(1)", "b(1)"], ["a(1)", "b(1)", "c(1)"]) == 2


def test_first_rank_counts_a_part_of_a_section_as_the_section() -> None:
    assert first_rank(["1926.650(b)"], ["x(1)", "1926.650(b) (part 5)"]) == 2


def test_first_rank_does_not_count_a_longer_path_that_is_not_a_part() -> None:
    assert first_rank(["1926.502(b)(1)"], ["1926.502(b)(10)", "1926.502(b)(1)(i)"]) is None


def test_first_rank_is_none_when_nothing_matches() -> None:
    assert first_rank(["a(1)"], ["b(1)", "c(1)"]) is None


def test_first_rank_is_none_without_expected_sections_or_without_paths() -> None:
    assert first_rank([], ["a(1)"]) is None
    assert first_rank(["a(1)"], []) is None


# hits_at


def test_hits_at_counts_the_ranks_up_to_k_included() -> None:
    assert hits_at([1, 2, 4, 5, 20], 4) == 3
    assert hits_at([1, 2, 4, 5, 20], 5) == 4


def test_hits_at_does_not_count_missing_ranks() -> None:
    assert hits_at([None, 1, None], 20) == 1


def test_hits_at_zero_and_nothing() -> None:
    assert hits_at([1, 2], 0) == 0
    assert hits_at([], 4) == 0


# mrr


def test_mrr_is_the_average_of_one_over_the_rank() -> None:
    assert mrr([1, 2, 4]) == pytest.approx((1 + 1 / 2 + 1 / 4) / 3)


def test_mrr_counts_a_missing_rank_as_zero_but_in_the_average() -> None:
    assert mrr([1, None]) == pytest.approx(0.5)
    assert mrr([None, None]) == 0.0


def test_mrr_of_nothing_is_zero() -> None:
    assert mrr([]) == 0.0


def test_mrr_of_all_firsts_is_one() -> None:
    assert mrr([1, 1, 1]) == 1.0


# wilson_interval


def test_wilson_interval_of_nothing_is_everything() -> None:
    assert wilson_interval(0, 0) == (0.0, 1.0)


@pytest.mark.parametrize(
    ("successes", "total", "low", "high"),
    [
        (8, 10, 0.4902, 0.9433),
        (5, 10, 0.2366, 0.7634),
        (0, 10, 0.0, 0.2775),
        (10, 10, 0.7225, 1.0),
        (27, 32, 0.6825, 0.9314),
    ],
)
def test_wilson_interval_known_values(successes: int, total: int, low: float, high: float) -> None:
    result = wilson_interval(successes, total)

    assert result[0] == pytest.approx(low, abs=1e-4)
    assert result[1] == pytest.approx(high, abs=1e-4)


def test_wilson_interval_stays_between_zero_and_one() -> None:
    for total in range(1, 30):
        for successes in range(total + 1):
            low, high = wilson_interval(successes, total)
            assert 0.0 <= low <= successes / total <= high <= 1.0


def test_wilson_interval_gets_narrower_with_more_questions() -> None:
    small = wilson_interval(8, 10)
    large = wilson_interval(80, 100)

    assert large[1] - large[0] < small[1] - small[0]


def test_wilson_interval_gets_wider_with_a_larger_z() -> None:
    narrow = wilson_interval(8, 10, z=1.0)
    wide = wilson_interval(8, 10, z=2.58)

    assert wide[0] < narrow[0]
    assert wide[1] > narrow[1]
