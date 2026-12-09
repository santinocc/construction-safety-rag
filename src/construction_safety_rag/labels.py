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
