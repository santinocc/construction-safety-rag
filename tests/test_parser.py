import xml.etree.ElementTree as ET

import pytest

from construction_safety_rag import cli
from construction_safety_rag.parser import (
    IMAGE_PLACEHOLDER,
    element_text,
    load_sections,
    parse_subpart,
    table_rows,
)

# A subpart cut down to the shapes the real XML has: titles in italics, a note, a definition,
# a reserved section, an appendix with its own kinds of lines.
SUBPART = """<?xml version="1.0"?>
<DIV6 N="M" TYPE="SUBPART"><HEAD>Subpart M</HEAD>
<DIV8 N="1926.501" TYPE="SECTION"><HEAD>§ 1926.501 Duty to have fall protection.</HEAD>
<P>(a) <I>General.</I> (1) This section sets forth requirements.</P>
<P>(2) The employer shall determine <FR>1/4</FR> inch.</P>
<P>(b) <I>Unprotected sides.</I> Each employee is protected.</P>
<P>(1) First thing, with a<br/>line break.</P>
<P>(2) <I>Leading edges.</I> (i) Each employee who is constructing.</P>
<P>(ii) Each employee on a surface.</P>
<NOTE><HED>Note:</HED><P>There is a presumption of feasibility.</P></NOTE>
<P>(c) Definitions.</P>
<P>Anchorage means a secure point of attachment.</P>
<CITA TYPE="N">[59 FR 40729, Aug. 9, 1994]</CITA>
</DIV8>
<DIV8 N="1926.502-1926.509" TYPE="SECTION"><HEAD>§§ 1926.502-1926.509 [Reserved]</HEAD></DIV8>
<DIV9 N="Appendix A to Subpart M of Part 1926" TYPE="APPENDIX">
<HEAD>Appendix A to Subpart M of Part 1926—Determining Roof Widths</HEAD>
<HD2>Determining the roof width</HD2>
<P>(a) Roof width is measured at the eave.</P>
<FP-1>1. A list line.</FP-1>
<img src="ER01.gif"/>
</DIV9>
</DIV6>"""


def test_a_section_has_its_id_heading_and_subpart() -> None:
    section = parse_subpart(SUBPART)[0]

    assert (section.id, section.heading, section.subpart) == (
        "1926.501",
        "Duty to have fall protection.",
        "M",
    )


def test_each_paragraph_gets_its_labels_and_path() -> None:
    section = parse_subpart(SUBPART)[0]

    found = [(p.label, p.path) for p in section.paragraphs[:6]]

    assert found == [
        ("(a)", "1926.501(a)(1)"),
        ("(2)", "1926.501(a)(2)"),
        ("(b)", "1926.501(b)"),
        ("(1)", "1926.501(b)(1)"),
        ("(2)", "1926.501(b)(2)(i)"),
        ("(ii)", "1926.501(b)(2)(ii)"),
    ]


def test_the_text_is_plain_with_its_spaces_tidied() -> None:
    texts = [p.text for p in parse_subpart(SUBPART)[0].paragraphs]

    assert texts[0] == "(a) General. (1) This section sets forth requirements."
    assert texts[1] == "(2) The employer shall determine 1/4 inch."
    assert texts[3] == "(1) First thing, with a line break."


def test_a_note_and_a_definition_have_no_label_and_keep_the_path_above() -> None:
    paragraphs = parse_subpart(SUBPART)[0].paragraphs

    note = [p for p in paragraphs if p.text.startswith(("Note:", "There is"))]
    definition = paragraphs[-1]

    assert [(p.label, p.path) for p in note] == [
        (None, "1926.501(b)(2)(ii)"),
        (None, "1926.501(b)(2)(ii)"),
    ]
    assert (definition.label, definition.path) == (None, "1926.501(c)")
    assert definition.text.startswith("Anchorage means")


def test_a_label_inside_a_note_is_not_read() -> None:
    xml = SUBPART.replace("There is a presumption", "(a) There is a presumption")

    paragraphs = parse_subpart(xml)[0].paragraphs

    assert paragraphs[7].text == "(a) There is a presumption of feasibility."
    assert (paragraphs[7].label, paragraphs[7].path) == (None, "1926.501(b)(2)(ii)")


def test_a_long_italic_heading_can_be_followed_by_a_label() -> None:
    heading = "Multi-point adjustable suspension scaffolds, stonesetters' and masons' scaffolds."
    xml = (
        '<DIV6 N="L"><DIV8 N="1926.452" TYPE="SECTION"><HEAD>§ 1926.452 Scaffolds.</HEAD>'
        f"<P>(q) <I>{heading}</I> (1) Platforms shall be wide.</P>"
        "<P>(2) Bridges shall be used.</P></DIV8></DIV6>"
    )

    paragraphs = parse_subpart(xml)[0].paragraphs

    assert [p.path for p in paragraphs] == ["1926.452(q)(1)", "1926.452(q)(2)"]


def test_two_long_italic_headings_in_a_row_can_each_be_followed_by_a_label() -> None:
    second = "Very long second heading about the structure of ramps and runways for employees."
    xml = (
        '<DIV6 N="P"><DIV8 N="1926.651" TYPE="SECTION"><HEAD>§ 1926.651 Excavations.</HEAD>'
        f"<P>(c) <I>Access</I>—(1) <I>{second}</I> (i) Structural ramps shall be used.</P>"
        "</DIV8></DIV6>"
    )

    paragraphs = parse_subpart(xml)[0].paragraphs

    assert [p.path for p in paragraphs] == ["1926.651(c)(1)(i)"]


def test_a_table_row_that_looks_like_a_label_is_not_read_as_one() -> None:
    xml = SUBPART.replace(
        "<NOTE>",
        "<DIV><TABLE><TBODY><TR><TD>(c)</TD><TD>3 feet</TD></TR></TBODY></TABLE></DIV><NOTE>",
    )

    paragraphs = parse_subpart(xml)[0].paragraphs

    row = next(p for p in paragraphs if p.text == "(c) | 3 feet")
    assert (row.label, row.path) == (None, "1926.501(b)(2)(ii)")


def test_an_appendix_is_named_by_its_heading_not_by_its_n_attribute() -> None:
    xml = (
        '<DIV6 N="L"><DIV9 N="Non-mandatory Appendix A to Subpart L of Part 1926" TYPE="APPENDIX">'
        "<HEAD>(Non-mandatory) Appendix A to Subpart L of Part 1926—Scaffold Specifications</HEAD>"
        "<P>Text.</P></DIV9></DIV6>"
    )

    appendix = parse_subpart(xml)[0]

    assert appendix.id == "(Non-mandatory) Appendix A to Subpart L of Part 1926"
    assert appendix.heading == "Scaffold Specifications"


def test_the_history_of_a_section_is_left_out() -> None:
    texts = [p.text for p in parse_subpart(SUBPART)[0].paragraphs]

    assert not any("59 FR" in text for text in texts)


def test_a_section_without_text_is_left_out() -> None:
    assert [section.id for section in parse_subpart(SUBPART)][0] == "1926.501"
    assert all("Reserved" not in section.heading for section in parse_subpart(SUBPART))


def test_an_appendix_keeps_its_text_under_its_own_title() -> None:
    appendix = parse_subpart(SUBPART)[1]

    assert (appendix.id, appendix.heading) == (
        "Appendix A to Subpart M of Part 1926",
        "Determining Roof Widths",
    )
    assert [(p.label, p.path, p.text) for p in appendix.paragraphs] == [
        (None, appendix.id, "Determining the roof width"),
        (None, appendix.id, "(a) Roof width is measured at the eave."),
        (None, appendix.id, "1. A list line."),
        (None, appendix.id, IMAGE_PLACEHOLDER),
    ]


def table(xml: str) -> ET.Element:
    return ET.fromstring(xml)


def test_a_table_gives_one_text_per_row_with_the_cells_side_by_side() -> None:
    rows = table(
        "<TABLE><THEAD><TR><TH>Insulated lines voltage</TH><TH>Minimum distance</TH></TR></THEAD>"
        "<TBODY><TR><TD>Less than 300 volts</TD><TD>3 feet (0.9 m)</TD></TR>"
        "<TR><TD>300 volts to 50 kv</TD><TD>10 feet</TD></TR></TBODY></TABLE>"
    )

    assert table_rows(rows) == [
        "Insulated lines voltage | Minimum distance",
        "Less than 300 volts | 3 feet (0.9 m)",
        "300 volts to 50 kv | 10 feet",
    ]


def test_a_table_caption_comes_first() -> None:
    rows = table(
        "<TABLE><CAPTION>Table 1</CAPTION><TBODY><TR><TD>A</TD><TD>B</TD></TR></TBODY></TABLE>"
    )

    assert table_rows(rows) == ["Table 1", "A | B"]


def test_empty_cells_and_empty_rows_are_left_out_and_markup_is_dropped() -> None:
    rows = table(
        "<TABLE><TBODY><TR><TD>Slope</TD><TD> </TD><TD>1<SU>1</SU>/<SU>2</SU>H:1V</TD></TR>"
        "<TR><TD> </TD><TD/></TR></TBODY></TABLE>"
    )

    assert table_rows(rows) == ["Slope | 11/2H:1V"]


def test_a_table_inside_a_section_becomes_unlabelled_paragraphs() -> None:
    xml = SUBPART.replace(
        "<NOTE>",
        "<DIV><TABLE><TBODY><TR><TD>A</TD><TD>B</TD></TR></TBODY></TABLE></DIV><NOTE>",
    )

    paragraphs = parse_subpart(xml)[0].paragraphs

    row = next(p for p in paragraphs if p.text == "A | B")
    assert (row.label, row.path) == (None, "1926.501(b)(2)(ii)")


def test_element_text_drops_markup_and_tidies_spaces() -> None:
    element = ET.fromstring("<P>  6 feet<E T='03'>  (1.8 m)</E>\n or more </P>")

    assert element_text(element) == "6 feet (1.8 m) or more"


# The real text, saved in data/ecfr.


def test_all_the_chosen_subparts_are_read() -> None:
    found = load_sections()
    ids = {section.id for section in found}

    assert {"1926.451", "1926.501", "1926.651", "1926.1053"} <= ids
    assert {section.subpart for section in found} == {"L", "M", "P", "X"}
    assert all(section.paragraphs for section in found)


def test_the_fall_protection_rule_is_found_at_its_path() -> None:
    section = next(s for s in load_sections() if s.id == "1926.501")

    unprotected = [p for p in section.paragraphs if p.path == "1926.501(b)(1)"]

    assert len(unprotected) == 1
    assert "6 feet (1.8 m) or more" in unprotected[0].text
    assert unprotected[0].label == "(b)(1)"


def test_every_paragraph_has_text_and_a_path_inside_its_section() -> None:
    for section in load_sections():
        for paragraph in section.paragraphs:
            assert paragraph.text.strip()
            assert paragraph.path.startswith(section.id)


def test_the_sections_command_lists_and_prints(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["sections"]) == 0
    listing = capsys.readouterr().out
    assert "1926.501  Duty to have fall protection." in listing

    assert cli.main(["sections", "1926.501"]) == 0
    printed = capsys.readouterr().out
    assert "1926.501(b)(1)  (b)(1) Unprotected sides and edges." in printed


def test_an_unknown_section_is_reported(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["sections", "1926.999"]) == 1
    assert "no section '1926.999'" in capsys.readouterr().err
