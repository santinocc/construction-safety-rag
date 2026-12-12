"""Reading the labels, such as (b) or (1), that start the paragraphs of the regulations."""

import re

# Everything at the start made of labels: optional spaces, then one or more "(b)" with optional
# spaces after each. A label is 1 to 4 letters or digits: (b), (10), (iv). "(Company Name)" is not.
_LABELS_AT_START = re.compile(r"^\s*((?:\([A-Za-z0-9]{1,4}\)\s*)+)")
# One label inside that run; the group keeps only what is between the brackets.
_ONE_LABEL = re.compile(r"\(([A-Za-z0-9]{1,4})\)")


def leading_labels(text: str) -> tuple[list[str], str]:
    """Splits the labels a text starts with from the rest of it.

    "(b)(1) Unprotected sides" gives (["b", "1"], "Unprotected sides"). A text that does not
    start with a label gives ([], text) unchanged.
    """
    match = _LABELS_AT_START.match(text)
    if match is None:
        return [], text
    return _ONE_LABEL.findall(match.group(1)), text[match.end() :]


# How far from the labels a title can reach, in characters, before the next label comes.
TITLE_WINDOW = 60


def all_labels(text: str, heading_length: int = 0) -> list[str]:
    """Every label a paragraph starts with, also those that come after a title.

    "(2) Leading edges. (i) Each employee" has two labels, (2) and (i): the second follows the
    title "Leading edges." The title can be at most TITLE_WINDOW characters long, plus
    `heading_length` for a heading in italics that the caller measured. A label after a longer
    stretch of text is not counted: "listed in paragraph 2.(w) of appendix A" has no label (w).
    Only a period or a dash can end a title.
    """
    labels, rest = leading_labels(text)
    window = TITLE_WINDOW + heading_length
    title = re.compile(rf".{{1,{window}}}?[.—]\s*(?=\([A-Za-z0-9]{{1,4}}\))")
    while labels:
        match = title.match(rest)
        if match is None:
            break
        more, rest = leading_labels(rest[match.end() :])
        labels += more
    return labels
