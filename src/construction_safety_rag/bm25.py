"""Keyword search with BM25: the first way we find the chunks that answer a question.

BM25 gives a score to a document for each word of the question. A word counts more when it is
rare in all the documents (idf), and each extra time it appears counts less (saturation); a
long document is held back a little, because it has more chances to contain the word by luck.
"""

import math
import re

_TOKEN = re.compile(r"\d+(?:\.\d+)+|[^\W_]+")

K1 = 1.5  # how fast repeating a word stops helping: 0 means a word counts once
B = 0.75  # how much a long document is held back: 0 ignores the length, 1 is full


def tokenize(text: str) -> list[str]:
    """Cuts a text into lowercase words.

    "Each employee on (b)(1) at 1926.501." gives ["each", "employee", "on", "b", "1", "at",
    "1926.501"]. A number with dots stays in one piece; hyphens, slashes, brackets and
    punctuation separate words and disappear.
    """
    return _TOKEN.findall(text.lower())


def idf(total: int, containing: int) -> float:
    """How much a word is worth, from how many of `total` documents contain it.

    The formula is ln(1 + (total - containing + 0.5) / (containing + 0.5)): high for a word in
    one document, near zero (but never negative) for a word in all of them.
    """
    rare = (total - containing + 0.5) / (containing + 0.5)
    return math.log(1 + rare)


def term_score(
    frequency: int, length: int, average_length: float, k1: float = K1, b: float = B
) -> float:
    """What a word is worth in one document, without idf.

    frequency * (k1 + 1) / (frequency + k1 * (1 - b + b * length / average_length)), where
    `frequency` is how many times the word is in the document and `length` its number of words.
    """
    norm = 1 - b + b * length / average_length
    return frequency * (k1 + 1) / (frequency + k1 * norm)
