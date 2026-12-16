"""Judging an answer against what the question says it should have: facts, citations, refusal."""

from collections.abc import Sequence

from construction_safety_rag.evalset import COVERED, KINDS, matches


def facts_found(text: str, key_facts: Sequence[str]) -> int:
    """How many of the key facts appear in the text, ignoring upper and lower case.

    A key fact is a piece of text, such as "42 inches": it appears when the text contains it as it
    is written (so "42  inches" or "42-inch" do not count). Each fact counts once, however many
    times it appears. No key facts give 0.
    """
    lowered = text.lower()
    return sum(fact.lower() in lowered for fact in key_facts)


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
