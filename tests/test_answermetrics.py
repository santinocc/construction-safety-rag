import pytest

from construction_safety_rag.answermetrics import expected_cited, facts_found, refusal_correct

# facts_found


def test_the_facts_that_appear_are_counted() -> None:
    assert facts_found("The top rail is 42 inches high.", ["42 inches", "midrail"]) == 1
    assert facts_found("A top rail at 42 inches and a midrail.", ["42 inches", "midrail"]) == 2


def test_upper_and_lower_case_do_not_matter() -> None:
    assert facts_found("A TOP RAIL AT 42 INCHES", ["42 inches", "Top Rail"]) == 2


def test_each_fact_counts_once_however_often_it_appears() -> None:
    assert facts_found("42 inches, yes 42 inches", ["42 inches"]) == 1


def test_spaces_and_hyphens_do_not_matter() -> None:
    assert facts_found("42  inches", ["42 inches"]) == 1
    assert facts_found("a guard-rail and personal fall-arrest", ["guardrail", "fall arrest"]) == 2
    assert facts_found("a guardrail and a fall\narrest", ["guard-rail", "fall-arrest"]) == 2


def test_another_form_of_the_word_does_not_match() -> None:
    assert facts_found("a 42-inch rail", ["42 inches"]) == 0


def test_a_fact_inside_a_longer_word_counts() -> None:
    assert facts_found("the stairrails", ["stairrail"]) == 1


def test_no_facts_or_no_text_give_zero() -> None:
    assert facts_found("42 inches", []) == 0
    assert facts_found("", ["42 inches"]) == 0


def test_a_number_that_is_only_part_of_another_still_matches() -> None:
    # the check is on text, not on meaning: "142 inches" contains "42 inches"
    assert facts_found("142 inches", ["42 inches"]) == 1


# expected_cited


def test_a_cited_section_counts() -> None:
    assert expected_cited(["1926.502(b)(1)"], ["1926.502(b)(1)"]) == 1


def test_a_part_of_a_section_counts_as_the_section() -> None:
    assert expected_cited(["1926.650(b) (part 5)"], ["1926.650(b)"]) == 1


def test_a_longer_path_that_is_not_a_part_does_not_count() -> None:
    assert expected_cited(["1926.502(b)(10)"], ["1926.502(b)(1)"]) == 0
    assert expected_cited(["1926.502(b)(1)(i)"], ["1926.502(b)(1)"]) == 0


def test_each_expected_section_counts_once_however_many_citations_match() -> None:
    citations = ["1926.650(b) (part 1)", "1926.650(b) (part 2)", "1926.650(b)"]

    assert expected_cited(citations, ["1926.650(b)"]) == 1


def test_it_counts_the_expected_sections_that_are_cited_not_the_citations() -> None:
    expected = ["1926.502(b)(1)", "1926.502(b)(2)"]

    assert expected_cited(["1926.502(b)(1)"], expected) == 1
    assert expected_cited(["1926.502(b)(2)", "1926.502(b)(1)"], expected) == 2
    assert expected_cited(["1926.502(b)(1)", "1926.999(z)"], expected) == 1


def test_no_citations_or_no_expected_sections_give_zero() -> None:
    assert expected_cited([], ["1926.502(b)(1)"]) == 0
    assert expected_cited(["1926.502(b)(1)"], []) == 0


# refusal_correct


@pytest.mark.parametrize(
    ("kind", "answered", "correct"),
    [
        ("answerable", True, True),
        ("answerable", False, False),
        ("ambiguous", True, True),
        ("ambiguous", False, False),
        ("not_covered", False, True),
        ("not_covered", True, False),
    ],
)
def test_answering_is_right_for_a_covered_question_and_refusing_for_the_others(
    kind: str, answered: bool, correct: bool
) -> None:
    assert refusal_correct(kind, answered) is correct


def test_an_unknown_kind_is_an_error() -> None:
    with pytest.raises(ValueError, match="unknown kind 'magic'"):
        refusal_correct("magic", True)


def test_facts_found_ignores_no_break_spaces_and_hyphens() -> None:
    assert facts_found("a drop of 6\u202ffeet or a cave\u2011in", ["6 feet", "cave-in"]) == 2
