"""Working out where each paragraph sits in its section, such as 1926.501(b)(2)(i).

A paragraph label only says "(i)". Whether that is a letter or a Roman numeral, and so how deep
the paragraph is, depends on what came before it and what comes after it.
"""

from collections.abc import Sequence

# The Roman numerals the regulations use as labels.
ROMAN = (
    "i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x",
    "xi", "xii", "xiii", "xiv", "xv", "xvi", "xvii", "xviii", "xix", "xx",
)  # fmt: skip
# Labels that can be a letter or a Roman numeral, each with the Roman numeral that comes before it.
AMBIGUOUS = {"i": None, "v": "iv", "x": "ix"}


def level_of(label: str, stack: Sequence[str | None], following: Sequence[str]) -> int:
    """How deep a label sits: 0 for (a), 1 for (1), 2 for (i), 3 for (A).

    `stack` holds the labels open so far, one per level (None for a level that was skipped), and
    `following` the labels that come after this one in the section.
    """
    if label.isdigit():
        return 1
    if label.isupper():
        return 3
    if label not in AMBIGUOUS:
        return 2 if label in ROMAN else 0
    return 0 if _is_letter(label, stack, following) else 2


def _is_letter(label: str, stack: Sequence[str | None], following: Sequence[str]) -> bool:
    """Decides whether i, v or x is a letter, using the strongest evidence first."""
    if not stack:
        return True
    if stack[0] != chr(ord(label) - 1):  # a letter i would follow (h), v follow (u), x follow (w)
        return False
    if len(stack) > 2 and stack[2] == AMBIGUOUS[label]:  # (iv) is open, so (v) comes after it
        return False
    next_letter = chr(ord(label) + 1)
    next_roman = ROMAN[ROMAN.index(label) + 1]
    for other in following:
        if other.isdigit():
            return other == "1"  # a new numbered list starts below this label, so it is a letter
        if other == next_roman:
            return False
        if other == next_letter:
            return True
        if other == label:
            return False
    return not (stack[-1] or "").isdigit()


def assign_paths(section_id: str, labels_per_paragraph: Sequence[Sequence[str]]) -> list[str]:
    """Gives every paragraph its path, from the labels each paragraph starts with.

    A paragraph without labels gets the path of the one above it.
    """
    following = [label for labels in labels_per_paragraph for label in labels]
    stack: list[str | None] = []
    paths = []
    position = 0
    for labels in labels_per_paragraph:
        for label in labels:
            position += 1
            level = level_of(label, stack, following[position:])
            stack = [*stack, *[None] * level][:level] + [label]
        paths.append(section_id + "".join(f"({label})" for label in stack if label))
    return paths
