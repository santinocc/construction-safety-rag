"""What the agent remembers between questions: the last few questions and their answers.

Only the questions and the final answers are kept, never the tool results (they are long and
cost tokens in every later call). A follow-up such as "and on a scaffold?" is understood from
these, and the agent searches again for the rules it needs.
"""

from collections.abc import Mapping, Sequence

from construction_safety_rag.answer import Answer


def reply_text(answer: Answer) -> str:
    """The answer as it is remembered: its text, and its sources when it has some."""
    if not answer.citations:
        return answer.text
    return f"{answer.text}\n(Sources: {', '.join(answer.citations)})"


def remember(
    history: Sequence[Mapping[str, str]], question: str, answer: Answer, limit: int
) -> list[dict[str, str]]:
    """The history with this question and its answer added, keeping only the last `limit` turns.

    A turn is a question and its answer, so `limit` turns are the last 2 * `limit` messages.
    The history that was given is not changed. A `limit` of 0 (or less) remembers nothing.
    """
    if limit <= 0:
        return []
    turns = [
        *(dict(message) for message in history),
        {"role": "user", "content": question},
        {"role": "assistant", "content": reply_text(answer)},
    ]
    return turns[-2 * limit :]
