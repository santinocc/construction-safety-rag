"""Judging an answer against what the question says it should have: facts, citations, refusal."""

import re
from collections.abc import Mapping, Sequence

from construction_safety_rag.chunks import matches
from construction_safety_rag.evalset import COVERED, KINDS, VERDICTS
from construction_safety_rag.japanese import normalize


def _plain(text: str) -> str:
    """The text in lower case, without spaces or hyphens, and with look-alike characters made plain.

    "fall arrest", "fall-arrest" and "fallarrest" all give "fallarrest", so the way the model
    spaces or hyphenates a word does not change a score. NFKC turns a no-break space (U+00A0 or
    U+202F) into a space, and a non-breaking hyphen (U+2011) into U+2010, which goes too. Kanji
    numbers become digits (二メートル gives 2メートル, see `japanese.normalize`); an English text
    has none, so for it this changes nothing.
    """
    text = normalize(text).lower()
    return "".join(char for char in text if not char.isspace() and char not in "-\u2010")


def facts_found(text: str, key_facts: Sequence[str]) -> int:
    """How many of the key facts appear in the text, ignoring upper and lower case.

    A key fact is a piece of text, such as "42 inches": it appears when the text contains it,
    whatever the spaces and hyphens ("42  inches" and "fall-arrest" match "42 inches" and "fall
    arrest"), but not another form of the word ("42-inch" does not match "42 inches"). A key fact
    may give alternatives, separated by "|": "6 feet|6 ft" appears when either does, and an empty
    alternative ("6 feet|") never matches. Each fact counts once, however many times it appears.
    No key facts give 0.
    """
    plain = _plain(text)
    return sum(
        any(part and part in plain for part in map(_plain, fact.split("|"))) for fact in key_facts
    )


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


def first_verdict(text: str) -> str | None:
    """ "yes" or "no" when the answer starts with that word, otherwise None.

    Upper and lower case and the signs before the word do not matter: "No, a net..." and
    "\"NO.\" ..." give "no". Only the first word counts, and it must be the whole word: "Nobody
    ..." and "Not allowed" give None, and so does a text that starts with a number or is empty.
    """
    match = re.match(r"\W*([a-z]+)", text.lower())
    if match is None:
        return None
    word = match.group(1)
    return word if word in VERDICTS else None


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
