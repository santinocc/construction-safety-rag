"""Turning the eCFR XML into sections made of paragraphs.

A section (such as 1926.501) has paragraphs with labels like (b)(1), and each paragraph gets a
path. An appendix is kept as a section too, but its paragraphs have no labels of their own that we
read: they all get the appendix as their path. Notes, table rows and images become paragraphs
without a label. Everything is plain text; the markup of the XML is dropped.
"""

import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from construction_safety_rag import ecfr
from construction_safety_rag.labels import all_labels, leading_labels
from construction_safety_rag.models import Paragraph, Section
from construction_safety_rag.paths import assign_paths

IMAGE_PLACEHOLDER = "[image omitted]"
# Elements that hold one block of text: a paragraph, or a heading or list line of an appendix.
TEXT_TAGS = {
    "P",
    "FP",
    "FP-1",
    "FP-2",
    "FP-DASH",
    "FP1-2",
    "HD1",
    "HD2",
    "HD3",
    "FTNT",
    "BCAP",
    "HED",
}


@dataclass(frozen=True)
class Block:
    """A piece of text found in a section, before it gets a path."""

    text: str
    labelled: bool  # True for a paragraph that may start with labels such as (b)(1)
    heading_length: int  # characters of its italic headings, for reading labels after them


def element_text(element: ET.Element) -> str:
    """The text of an element with its markup dropped and its spaces tidied."""
    return " ".join(_raw_text(element).split())


def _raw_text(element: ET.Element) -> str:
    """The text of an element and everything in it, spaces as they are, a line break as a space."""
    parts = [element.text or ""]
    for child in element:
        parts.append(" " if child.tag == "br" else _raw_text(child))
        parts.append(child.tail or "")
    return "".join(parts)


def table_rows(table: ET.Element) -> list[str]:
    """One text per row of a table: the cells side by side, separated by " | ".

    A caption, if there is one, comes first. Cells and rows with no text are left out.
    """
    rows = []
    caption = table.find("CAPTION")
    if caption is not None:
        rows.append(element_text(caption))
    for row in table.iter("TR"):
        cells = [element_text(cell) for cell in row if cell.tag in ("TH", "TD")]
        rows.append(" | ".join(cell for cell in cells if cell))
    return [row for row in rows if row]


def blocks(element: ET.Element, labelled: bool = True) -> Iterator[Block]:
    """The blocks of text inside a section or appendix, in the order they are printed."""
    for child in element:
        if child.tag == "img":
            yield Block(IMAGE_PLACEHOLDER, False, 0)
        elif child.tag == "TABLE":
            for row in table_rows(child):
                yield Block(row, False, 0)
        elif child.tag in TEXT_TAGS:
            text = element_text(child)
            if text:
                italics = sum(len(element_text(i)) for i in list(child.iter("I"))[:2])
                yield Block(text, labelled, italics)
        else:  # a container, such as a note or a DIV: its parts are read one by one.
            # Elements that hold only text and are not listed above, such as CITA, give nothing.
            yield from blocks(child, labelled and child.tag == "DIV")


def read_section(element: ET.Element, subpart: str) -> Section:
    """Reads a section, such as 1926.501, with the path of every paragraph."""
    section_id = element.get("N", "")
    heading = _heading(element).removeprefix(f"§ {section_id}").strip()
    found = list(blocks(element))
    labels = [all_labels(b.text, b.heading_length) if b.labelled else [] for b in found]
    paths = assign_paths(section_id, labels)
    paragraphs = tuple(
        Paragraph(_start_label(b), path, b.text) for b, path in zip(found, paths, strict=True)
    )
    return Section(section_id, heading, subpart, paragraphs)


def read_appendix(element: ET.Element, subpart: str) -> Section:
    """Reads an appendix. Its title is the part of its heading before the dash."""
    heading = _heading(element)
    title, _, rest = heading.partition("—")
    section_id = title.strip() if rest else element.get("N", "")
    paragraphs = tuple(Paragraph(None, section_id, b.text) for b in blocks(element, False))
    return Section(section_id, rest.strip() or heading, subpart, paragraphs)


def _heading(element: ET.Element) -> str:
    head = element.find("HEAD")
    return "" if head is None else element_text(head)


def _start_label(block: Block) -> str | None:
    """The labels a paragraph starts with, written as in the text, such as "(b)(1)"."""
    if not block.labelled:
        return None
    labels, _ = leading_labels(block.text)
    return "".join(f"({label})" for label in labels) or None


def parse_subpart(xml_text: str) -> list[Section]:
    """Reads the XML of one subpart: its sections and appendices that have any text."""
    root = ET.fromstring(xml_text)
    subpart = root.get("N", "")
    sections = []
    for element in root:
        if element.tag == "DIV8":
            sections.append(read_section(element, subpart))
        elif element.tag == "DIV9":
            sections.append(read_appendix(element, subpart))
    return [section for section in sections if section.paragraphs]


def load_sections(directory: Path = Path("data/ecfr"), date: str = ecfr.ECFR_DATE) -> list[Section]:
    """Reads every saved subpart, in the order of ecfr.SUBPARTS."""
    sections: list[Section] = []
    for subpart in ecfr.SUBPARTS:
        path = ecfr.subpart_path(directory, subpart, date)
        sections += parse_subpart(path.read_text(encoding="utf-8"))
    return sections
