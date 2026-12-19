"""Answering a question from the regulations, with citations that are checked.

The flow: find the chunks that best match the question (BM25), send them to the model with the
question, read the model's JSON answer, and check that every section it cites is one we sent.
A question that clearly has nothing to do with the text is answered without calling the model.
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from construction_safety_rag.bm25 import Hit, Index, search
from construction_safety_rag.chunks import matches
from construction_safety_rag.llm import LLM

# Finds the chunks for a question: gets the question and how many to return, best first.
Retriever = Callable[[str, int], list[Hit]]

TOP_K = 4  # how many chunks go to the model: about 3-4K tokens, as the free tier needs
# A cheap filter, not a detector: on the text of 2026-12-01, questions about other topics scored
# up to 8.7 on common words and real questions scored from 8.4. Measure again if the chunks change.
MIN_SCORE = 7.0
# The second gate, for the "rerank" search only: its best score says how well the question and
# the chunk fit, and 6 of the 7 dev questions the text does not cover score under -2.0 while
# 18 of 20 covered ones score over it (tuned on dev, so read it as optimistic; any value between
# -3.3 and -1.0 gives the same result there). A question it stops is answered without the model.
RERANK_MIN_SCORE = -2.0

NOT_COVERED = (
    "The text I have (OSHA 29 CFR Part 1926, subparts L, M, P and X) does not seem to cover "
    "this question."
)

# How the answer is written, by level. Only the style changes: the excerpts, the refusals and
# the citations are the same at every level, so a level that is not the standard one starts by
# saying that the style applies when the excerpts answer the question. The numbers and
# conditions must stay exact. Measured on dev: a style text without that first sentence made
# "plain" answer a question the text does not cover. An "expert" level was tried twice and
# removed: its decisions differed from the standard level's both times (see the README).
LEVELS = {
    "plain": (
        "If the excerpts answer the question, write the answer in plain, simple English for a "
        "worker on site: short sentences and everyday words, and explain a technical term if you "
        "must use it. Keep every number, unit and condition exactly as the rule gives it, with "
        "the case it applies to. If they do not answer it, follow the rules above."
    ),
    "standard": (
        "Answer in plain English, in a few sentences. Say what the rule requires, with its numbers."
    ),
}
DEFAULT_LEVEL = "standard"

PROMPT_TEMPLATE = """\
You explain US construction safety rules (OSHA 29 CFR Part 1926: subparts L scaffolds, M fall \
protection, P excavations, X stairways and ladders). You are given numbered excerpts of the \
rules, each starting with its label in square brackets, and a question.

Rules:
- Use only the excerpts. If they do not contain the answer, set "answered" to false and say in \
"answer" that the excerpts do not cover the question. Never answer from memory.
- Answer only the question that was asked. If the excerpts answer a related question (another \
case, another kind of thing, another number) but not this one, set "answered" to false and say \
what is missing, instead of answering the related question.
- Put in "citations" the label of every excerpt your answer uses, copied exactly as written \
between the square brackets, and no other label.
- {style}
- You explain what the text says. You do not give legal or safety advice."""

SYSTEM_PROMPT = PROMPT_TEMPLATE.format(style=LEVELS[DEFAULT_LEVEL])  # the standard level

# The prompt for Japan's rules: the same rules in English (the model follows them as well), with
# the excerpts and the question in Japanese and the answer asked for in Japanese.
JAPANESE_PROMPT = """\
You explain Japanese construction safety rules: 労働安全衛生規則 (the Industrial Safety and Health \
Regulations), the articles on excavation (明り掘削), falls (墜落等), passages, stairs and ladders \
(通路等) and scaffolds (足場). You are given numbered excerpts of the rules, in Japanese, each \
starting with its label in square brackets, and a question in Japanese.

Rules:
- Use only the excerpts. If they do not contain the answer, set "answered" to false and say in \
"answer" that the excerpts do not cover the question. Never answer from memory.
- Answer only the question that was asked. If the excerpts answer a related question (another \
case, another kind of thing, another number) but not this one, set "answered" to false and say \
what is missing, instead of answering the related question.
- Put in "citations" the label of every excerpt your answer uses, copied exactly as written \
between the square brackets, and no other label.
- Write "answer" in Japanese, in a few sentences. Say what the rule requires, with its numbers.
- You explain what the text says. You do not give legal or safety advice."""
NOT_COVERED_JA = (
    "手元の条文（労働安全衛生規則のうち、明り掘削、墜落等、通路等、足場の条文）には、"
    "この質問の答えが見当たりません。"
)


def system_prompt(level: str = DEFAULT_LEVEL) -> str:
    """The system prompt for an explanation level: the template with the style of that level.

    An unknown level is a ValueError that names the levels there are.
    """
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}; choose one of: {', '.join(LEVELS)}")
    return PROMPT_TEMPLATE.format(style=LEVELS[level])


USER_TEMPLATE = "Excerpts:\n\n{context}\n\nQuestion: {question}"

# The shape of the answer; strict mode needs every field in "required" and no extra fields.
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answered": {"type": "boolean"},
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["answered", "answer", "citations"],
    "additionalProperties": False,
}


class BadAnswer(ValueError):
    """The model's answer is not the JSON we asked for."""


@dataclass(frozen=True)
class Answer:
    """What the user gets: whether the text answers the question, the answer and its sources.

    `problems` lists what could not be checked, such as a citation that was not among the
    sections we sent. An answer with problems should not be trusted.
    """

    answered: bool
    text: str
    citations: tuple[str, ...]
    problems: tuple[str, ...] = ()


def format_context(hits: Sequence[Hit]) -> str:
    """The excerpts as the model reads them: "[path] heading", a new line, the text.

    The excerpts are separated by a blank line, in the order of the hits. No hits give "".
    """
    blocks = [f"[{hit.chunk.path}] {hit.chunk.heading}\n{hit.chunk.text}" for hit in hits]
    return "\n\n".join(blocks)


def clean_citation(citation: str) -> str:
    """A citation without the spaces, the square brackets and the heading the model may add.

    "[1926.502(b)(1)]" and " [1926.502(b)(1)] " both give "1926.502(b)(1)", and so does
    "[1926.502(b)(1)] Guardrail systems": the excerpts are shown to the model as "[path] heading",
    and it sometimes copies the heading too. Only the first pair of brackets that opens the
    citation is taken off, with what follows it; a bracket that has no partner, or one inside the
    text, stays.
    """
    citation = citation.strip()
    if citation.startswith("["):
        depth = 0
        for position, char in enumerate(citation):
            if char == "[":
                depth += 1
            elif char == "]":
                depth -= 1
                if depth == 0:
                    citation = citation[1:position]
                    break
    return citation.strip()


def parse_answer(raw: str) -> Answer:
    """Reads the model's JSON into an Answer (without problems).

    Raises BadAnswer, with a short message, if the text is not JSON, is not an object, or lacks
    "answered" (a boolean), "answer" (a string) or "citations" (a list of strings).
    """
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as error:
        raise BadAnswer("the model's answer is not JSON") from error
    if not isinstance(data, dict):
        raise BadAnswer("the model's answer is not a JSON object")
    answered, text, citations = data.get("answered"), data.get("answer"), data.get("citations")
    if (
        not isinstance(answered, bool)
        or not isinstance(text, str)
        or not isinstance(citations, list)
        or not all(isinstance(citation, str) for citation in citations)
    ):
        raise BadAnswer("the model's answer does not have the fields we asked for")
    return Answer(answered, text, tuple(clean_citation(citation) for citation in citations))


def check_citations(citations: Sequence[str], hits: Sequence[Hit]) -> list[str]:
    """The citations that no hit answers for, in the order they were cited.

    A hit answers for a citation when its path is the citation or one of its parts: "1926.450(b)"
    is found among the hits "1926.450(b) (part 2)", because a part is only how a long section was
    cut. A citation longer than a path ("1926.450(b)(1)" when "1926.450(b)" was sent) is not found.
    """
    paths = [hit.chunk.path for hit in hits]
    return [c for c in citations if not any(matches(c, path) for path in paths)]


def below_gate(hits: Sequence[Hit], threshold: float) -> bool:
    """Whether the hits are too weak to answer from: the best score is under the threshold.

    The hits may come in any order, and no hits at all are too weak.
    """
    if not hits:
        return True
    return max(hit.score for hit in hits) < threshold


def hit_gate(retrieval: str) -> float | None:
    """The limit for the scores of the retrieved hits: only the "rerank" search has one."""
    return RERANK_MIN_SCORE if retrieval == "rerank" else None


def answer_question(
    question: str,
    index: Index,
    llm: LLM,
    top_k: int = TOP_K,
    min_score: float = MIN_SCORE,
    retrieve: Retriever | None = None,
    level: str = DEFAULT_LEVEL,
    min_hit_score: float | None = None,
    system: str | None = None,
    not_covered: str = NOT_COVERED,
    search_question: str | None = None,
) -> Answer:
    """Answers a question from the regulations.

    `retrieve` finds the chunks to send (default: BM25 on `index`). Whatever it is, a question
    is "not covered" when no chunk of `index` matches its words, or the best BM25 score is below
    `min_score`: that gate stays on BM25 because its scores mean something on their own, while the
    scores of a combined search only say how the chunks rank. Then the answer is NOT_COVERED and
    the model is not called. The same happens when `min_hit_score` is given and the retrieved
    chunks are `below_gate` of it (their scores only mean something for the search that made them,
    so the caller gives the limit that fits its search, see `hit_gate`). Otherwise the chunks go
    to the model, which writes in the style of `level`, and the answer gets `problems` when it is
    an answer without citations, or cites a path that was not among the chunks. `system` replaces
    the whole system prompt (the Japanese rules use JAPANESE_PROMPT), and `not_covered` is the
    text of a refusal that the checks make without the model. `search_question`, when given, is
    what the checks and the search use instead of the question (the English translation of a
    Spanish question); the model still reads the question itself.
    """
    system = system or system_prompt(level)
    searched = search_question or question
    keyword_hits = search(index, searched, 1)
    if not keyword_hits or keyword_hits[0].score < min_score:
        return Answer(False, not_covered, ())
    hits = retrieve(searched, top_k) if retrieve else search(index, searched, top_k)
    if not hits or (min_hit_score is not None and below_gate(hits, min_hit_score)):
        return Answer(False, not_covered, ())
    user = USER_TEMPLATE.format(context=format_context(hits), question=question)
    answer = parse_answer(llm.complete(system, user, ANSWER_SCHEMA))
    problems = []
    if answer.answered and not answer.citations:
        problems.append("the answer has no citations")
    unknown = check_citations(answer.citations, hits)
    if unknown:
        problems.append("it cites sections that were not in the text sent: " + ", ".join(unknown))
    return replace(answer, problems=tuple(problems))
