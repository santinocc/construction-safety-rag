"""What the rest of the program works with: sections of the regulations made of paragraphs."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Paragraph:
    """One paragraph of a section.

    `label` is how the text starts, for example "(b)" or "(1)", or None when the paragraph has
    none (a definition, a note, a row of a table). `path` is where the paragraph sits in its
    section, for example "1926.501(b)(1)". For a paragraph with no label it is the path of the
    paragraph above it, or just the section number.
    """

    label: str | None
    path: str
    text: str


@dataclass(frozen=True)
class Section:
    """A section of the regulations, such as 1926.501, or an appendix of a subpart."""

    id: str  # "1926.501", or the name of the appendix
    heading: str
    subpart: str  # "M"
    paragraphs: tuple[Paragraph, ...]


@dataclass(frozen=True)
class Chunk:
    """A piece of a section that is searched and quoted as one: the unit of retrieval.

    `path` is what an answer cites, for example "1926.501(b)(2)", or "1926.450(b) (part 2)" when
    a long group of paragraphs was split.
    """

    path: str
    section_id: str
    heading: str
    subpart: str
    text: str
