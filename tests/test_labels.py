import pytest

from construction_safety_rag.labels import leading_labels


@pytest.mark.parametrize(
    ("text", "labels", "rest"),
    [
        # Taken from the real text of the regulations (section 1926.501 and others).
        ("(a) General. (1) This section sets forth", ["a"], "General. (1) This section sets forth"),
        (
            "(b)(1) Unprotected sides and edges. Each",
            ["b", "1"],
            "Unprotected sides and edges. Each",
        ),
        ("(ii) Each employee on a walking", ["ii"], "Each employee on a walking"),
        ("(10) Roofing work on Low-slope roofs.", ["10"], "Roofing work on Low-slope roofs."),
        ("(A) A guardrail system", ["A"], "A guardrail system"),
        ("(1)(i)(A) The anchorage", ["1", "i", "A"], "The anchorage"),
        # Spaces before the label do not matter, and a label can be all there is.
        ("  (c) Protection from falling objects.", ["c"], "Protection from falling objects."),
        ("(a)", ["a"], ""),
    ],
)
def test_the_labels_at_the_start_are_split_from_the_rest(
    text: str, labels: list[str], rest: str
) -> None:
    assert leading_labels(text) == (labels, rest)


@pytest.mark.parametrize(
    "text",
    [
        "There is a presumption that it is feasible",
        # In brackets, but not labels: sample forms in the regulations start like this.
        "(Company Name) Fall Protection Plan",
        "(Your company name here)",
        # A label is at most four letters or digits: a longer word in brackets is not one.
        "(Employer) The following applies",
        # A label inside the text is not at the start.
        "Employers shall comply with paragraph (a) of this section",
        "(see paragraph (a)) for details",
        "",
    ],
)
def test_a_text_without_a_label_at_the_start_comes_back_unchanged(text: str) -> None:
    assert leading_labels(text) == ([], text)
