"""Judging an answer against what the question says it should have: facts, citations, refusal."""

import unicodedata
from collections.abc import Mapping, Sequence

from construction_safety_rag.chunks import matches
from construction_safety_rag.evalset import COVERED, KINDS


def _plain(text: str) -> str:
    """The text in lower case, without spaces or hyphens, and with look-alike characters made plain.

    "fall arrest", "fall-arrest" and "fallarrest" all give "fallarrest", so the way the model
    spaces or hyphenates a word does not change a score. NFKC turns a no-break space (U+00A0 or
    U+202F) into a space, and a non-breaking hyphen (U+2011) into U+2010, which goes too.
    """
    text = unicodedata.normalize("NFKC", text).lower()
    return "".join(char for char in text if not char.isspace() and char not in "-\u2010")


def facts_found(text: str, key_facts: Sequence[str]) -> int:
    """How many of the key facts appear in the text, ignoring upper and lower case.

    A key fact is a piece of text, such as "42 inches": it appears when the text contains it,
    whatever the spaces and hyphens ("42  inches" and "fall-arrest" match "42 inches" and "fall
    arrest"), but not another form of the word ("42-inch" does not match "42 inches"). Each fact
    counts once, however many times it appears. No key facts give 0.
    """
    plain = _plain(text)
    return sum(_plain(fact) in plain for fact in key_facts)


def expected_cited(citations: Sequence[str], expected_sections: Sequence[str]) -> int:
    """How many of the expected sections the answer cites.

    A section is cited when one of the citations `matches` it: the section itself, or one of its
    parts such as "1926.650(b) (part 5)". Each section counts once, however many citations match
    it, and a citation that matches no expected section counts for nothing.
    """
    return sum(
        any(matches(section, citation) for citation in citations) for section in expected_sections
    )


def refusal_correct(kind: str, answered: bool) -> bool:
    """Whether the assistant did the right thing about answering or refusing.

    A question the text covers (answerable or ambiguous) should be answered, and a not_covered
    one should be refused. Raises ValueError for a kind that does not exist.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}: choose from {', '.join(KINDS)}")
    return answered == (kind in COVERED)


def decisions_that_differ(answered: Mapping[str, bool], reference: Mapping[str, bool]) -> list[str]:
    """The ids of the questions where one run answered and the other refused.

    Both mappings give, for each question id, whether the run answered (True) or refused (False).
    Only the questions that both runs asked count, and the ids come in the order of `answered`.
    """
    return [
        question_id
        for question_id, did_answer in answered.items()
        if question_id in reference and did_answer != reference[question_id]
    ]
