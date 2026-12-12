import pytest

from construction_safety_rag.labels import all_labels, leading_labels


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


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("(b)(1) Unprotected sides and edges. Each employee", ["b", "1"]),
        ("(2) Leading edges. (i) Each employee who is constructing", ["2", "i"]),
        ("(5) Ramps and walkways. (i) Ramps and walkways 6 feet or more", ["5", "i"]),
        ("(a) General. (1) This section sets forth", ["a", "1"]),
        ("(c) Access and egress—(1) Structural ramps. (i) Structural ramps that", ["c", "1", "i"]),
        ("(1) Option (1)—Allowable slopes. (i) Excavations shall be sloped", ["1", "i"]),
        ("(c) Fabricated frame scaffolds (tubular welded). (1) When moving", ["c", "1"]),
    ],
)
def test_a_label_can_follow_a_title_inside_the_paragraph(text: str, expected: list[str]) -> None:
    assert all_labels(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("(b) Guardrail systems. Guardrail systems and their use shall", ["b"]),
        (
            "(ii) The height to base width ratio of the scaffold during movement is two to one or "
            "less, unless it is designed to meet the stability tests listed in paragraph 2.(w) of "
            "appendix A to this subpart;",
            ["ii"],
        ),
        ("(a) General requirements apply to employers who work at heights of 6 feet. (b)", ["a"]),
        ("(4) Other. (see paragraph (a)) for details", ["4"]),
        # Two sentences are not a title: the next label is too far away to belong to it.
        ("(a) Employers shall do this thing. Employers shall also do that thing. (b) Later", ["a"]),
        ("Employers shall comply. (a) Not a label at the start", []),
        ("", []),
    ],
)
def test_a_bracket_that_is_not_right_after_a_title_is_not_counted(
    text: str, expected: list[str]
) -> None:
    assert all_labels(text) == expected


def test_a_long_heading_in_italics_can_be_measured_by_the_caller() -> None:
    heading = "Multi-point adjustable suspension scaffolds, stonesetters' and masons' scaffolds."
    text = f"(q) {heading} (1) Platforms shall"

    assert all_labels(text) == ["q"]
    assert all_labels(text, heading_length=len(heading)) == ["q", "1"]
