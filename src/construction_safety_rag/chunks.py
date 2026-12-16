"""Cutting the sections into chunks: the pieces that are searched and quoted.

A chunk is the paragraphs under one of the first two levels of a section, for example (b)(2)
with its (i) and (ii). Alone, "(ii) Each employee on a walking/working surface..." means nothing,
and a whole section is too much text to send with a question. A chunk that is too long, such as an
appendix, is cut at paragraph boundaries into numbered parts.
"""

import re
from collections.abc import Sequence
from itertools import groupby

from construction_safety_rag.models import Chunk, Section

# 1200 characters is about 300 tokens. The embedding model reads at most 512 tokens, so with 2000
# (17 chunks too long) the end of a chunk would be cut off before it was embedded; with 1200 only
# one chunk, a single huge paragraph that is never cut in the middle, is over the limit.
MAX_CHARS = 1200
_LABEL = re.compile(r"\([^()]+\)")


def chunk_key(section_id: str, path: str) -> str:
    """The path cut to the section and its first two labels.

    "1926.501(b)(2)(i)" with the section "1926.501" gives "1926.501(b)(2)". A path with fewer
    labels is returned as it is.
    """
    labels = _LABEL.findall(path.removeprefix(section_id))
    return section_id + "".join(labels[:2])


def split_by_size(texts: Sequence[str], max_chars: int = MAX_CHARS) -> list[list[str]]:
    """Cuts a list of texts, in order, into parts of at most `max_chars` characters each.

    A text that is longer than `max_chars` by itself still goes in, alone in its part.
    """
    size = 0
    parts: list[list[str]] = []

    for text in texts:
        if not parts or size + len(text) > max_chars:
            size = 0
            parts.append([])
        parts[-1].append(text)
        size += len(text)
    return parts


def build_chunks(sections: Sequence[Section]) -> list[Chunk]:
    """Cuts every section into chunks, in the order of the text.

    The paragraphs of a section that share a chunk key, one after the other, make a chunk. Their
    texts are joined with a new line. A group that is too long is split by `split_by_size`, and
    the parts are named "<key> (part 1)", "<key> (part 2)" and so on.
    """
    chunks = []
    for section in sections:
        for key, group in groupby(section.paragraphs, key=lambda p: chunk_key(section.id, p.path)):
            parts = split_by_size([paragraph.text for paragraph in group])
            for number, part in enumerate(parts, start=1):
                path = key if len(parts) == 1 else f"{key} (part {number})"
                chunks.append(
                    Chunk(path, section.id, section.heading, section.subpart, "\n".join(part))
                )
    return chunks


def passage_text(chunk: Chunk) -> str:
    """What is embedded for a chunk: its heading, a new line, its text.

    The heading says what the text is about ("Criteria and practices"), which the paragraphs alone
    often do not.
    """
    return f"{chunk.heading}\n{chunk.text}"


def matches(expected: str, chunk_path: str) -> bool:
    """Whether a chunk answers for a section: the same path, or one of its parts.

    The parts of a long section are named "<section> (part 1)", "<section> (part 2)" and so on.
    """
    return chunk_path == expected or chunk_path.startswith(f"{expected} (part ")
