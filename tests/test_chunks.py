import pytest

from construction_safety_rag.chunks import (
    MAX_CHARS,
    build_chunks,
    chunk_key,
    matches,
    split_by_size,
)
from construction_safety_rag.models import Paragraph, Section
from construction_safety_rag.parser import load_sections


@pytest.mark.parametrize(
    ("section_id", "path", "expected"),
    [
        ("1926.501", "1926.501(b)(2)(i)", "1926.501(b)(2)"),
        ("1926.501", "1926.501(a)(1)", "1926.501(a)(1)"),
        ("1926.501", "1926.501(b)", "1926.501(b)"),
        ("1926.501", "1926.501", "1926.501"),
        ("1926.502", "1926.502(d)(16)(iii)(A)", "1926.502(d)(16)"),
        # An appendix path is its title, and the title can have brackets.
        (
            "(Non-mandatory) Appendix A to Subpart L of Part 1926",
            "(Non-mandatory) Appendix A to Subpart L of Part 1926",
            "(Non-mandatory) Appendix A to Subpart L of Part 1926",
        ),
    ],
)
def test_the_chunk_key_keeps_the_section_and_two_labels(
    section_id: str, path: str, expected: str
) -> None:
    assert chunk_key(section_id, path) == expected


def test_no_texts_make_no_parts() -> None:
    assert split_by_size([], 10) == []


def test_texts_that_fit_stay_in_one_part() -> None:
    assert split_by_size(["aa", "bb", "cc"], 10) == [["aa", "bb", "cc"]]


def test_a_part_may_be_exactly_as_long_as_the_limit() -> None:
    assert split_by_size(["aaaa", "bbbb"], 8) == [["aaaa", "bbbb"]]


def test_a_new_part_starts_when_the_next_text_would_not_fit() -> None:
    assert split_by_size(["aaaa", "bbbb", "cccc"], 9) == [["aaaa", "bbbb"], ["cccc"]]


def test_the_size_is_counted_again_in_each_part() -> None:
    assert split_by_size(["aaaa", "bbbb", "cccc", "dddd", "eeee"], 9) == [
        ["aaaa", "bbbb"],
        ["cccc", "dddd"],
        ["eeee"],
    ]


def test_a_text_longer_than_the_limit_gets_a_part_of_its_own() -> None:
    assert split_by_size(["a", "bbbbbbbbbb", "c"], 5) == [["a"], ["bbbbbbbbbb"], ["c"]]


def paragraph(path: str, text: str) -> Paragraph:
    return Paragraph(label=None, path=path, text=text)


def section(section_id: str, *paragraphs: Paragraph, heading: str = "Heading.") -> Section:
    return Section(section_id, heading, "M", tuple(paragraphs))


def test_the_paragraphs_under_the_same_two_labels_make_one_chunk() -> None:
    fall = section(
        "1926.501",
        paragraph("1926.501(b)(2)(i)", "(2) Leading edges. (i) First."),
        paragraph("1926.501(b)(2)(ii)", "(ii) Second."),
        paragraph("1926.501(b)(3)", "(3) Hoist areas."),
        heading="Duty to have fall protection.",
    )

    chunks = build_chunks([fall])

    assert [chunk.path for chunk in chunks] == ["1926.501(b)(2)", "1926.501(b)(3)"]
    assert chunks[0].text == "(2) Leading edges. (i) First.\n(ii) Second."
    assert (chunks[0].section_id, chunks[0].subpart) == ("1926.501", "M")
    assert chunks[0].heading == "Duty to have fall protection."


def test_a_paragraph_without_a_label_stays_with_the_one_above() -> None:
    rule = section(
        "1926.500",
        paragraph("1926.500(b)", "(b) Definitions."),
        paragraph("1926.500(b)", "Anchorage means a secure point."),
        paragraph("1926.500(c)", "(c) Next."),
    )

    chunks = build_chunks([rule])

    assert [chunk.path for chunk in chunks] == ["1926.500(b)", "1926.500(c)"]
    assert chunks[0].text == "(b) Definitions.\nAnchorage means a secure point."


def test_a_long_group_is_split_into_numbered_parts() -> None:
    # Each paragraph is a bit under 45% of the cap, so two fit in a chunk and three do not.
    words = [f"{'x' * (MAX_CHARS * 9 // 20)} {n}" for n in range(5)]
    long = section("1926.450", *[paragraph("1926.450(b)", text) for text in words])

    chunks = build_chunks([long])

    assert [chunk.path for chunk in chunks] == [
        "1926.450(b) (part 1)",
        "1926.450(b) (part 2)",
        "1926.450(b) (part 3)",
    ]
    assert "\n".join(chunk.text for chunk in chunks) == "\n".join(
        words[:2] + words[2:4] + words[4:]
    )


def test_two_sections_never_share_a_chunk() -> None:
    chunks = build_chunks(
        [
            section("1926.501", paragraph("1926.501(a)(1)", "One.")),
            section("1926.502", paragraph("1926.502(a)(1)", "Two.")),
        ]
    )

    assert [(c.path, c.text) for c in chunks] == [
        ("1926.501(a)(1)", "One."),
        ("1926.502(a)(1)", "Two."),
    ]


def test_no_sections_make_no_chunks() -> None:
    assert build_chunks([]) == []


# The real text.


def test_every_real_chunk_has_text_and_its_own_path() -> None:
    chunks = build_chunks(load_sections())

    assert len({chunk.path for chunk in chunks}) == len(chunks)
    assert all(chunk.text.strip() for chunk in chunks)


def test_a_real_chunk_is_short_unless_one_paragraph_is_long() -> None:
    sections = load_sections()
    longest_paragraph = max(len(p.text) for s in sections for p in s.paragraphs)
    chunks = build_chunks(sections)

    assert max(len(chunk.text) for chunk in chunks) <= max(MAX_CHARS * 2, longest_paragraph)


def test_the_unprotected_sides_rule_is_one_chunk_that_says_six_feet() -> None:
    chunks = {chunk.path: chunk for chunk in build_chunks(load_sections())}

    chunk = chunks["1926.501(b)(1)"]

    assert "6 feet (1.8 m) or more" in chunk.text
    assert chunk.heading == "Duty to have fall protection."


# matches


def test_a_section_matches_itself_and_its_parts() -> None:
    assert matches("1926.502(b)(1)", "1926.502(b)(1)")
    assert matches("1926.450(b)", "1926.450(b) (part 2)")


def test_a_section_does_not_match_another_one() -> None:
    assert not matches("1926.502(b)(1)", "1926.502(b)(2)")
    assert not matches("1926.502(b)(1)", "1926.502(b)(10)")
    assert not matches("1926.502(b)", "1926.502(b)(1)")
    assert not matches("1926.502(b)(1) (part 2)", "1926.502(b)(1)")
