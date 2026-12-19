"""Keyword search with BM25: the first way we find the chunks that answer a question.

BM25 gives a score to a document for each word of the question. A word counts more when it is
rare in all the documents (idf), and each extra time it appears counts less (saturation); a
long document is held back a little, because it has more chances to contain the word by luck.
"""

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from construction_safety_rag.models import Chunk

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


@dataclass(frozen=True)
class Hit:
    """A chunk found by a search, with its score."""

    chunk: Chunk
    score: float


class Index:
    """The words of every chunk, counted once, so that many questions can be scored quickly.

    A chunk is indexed by its section heading and its text: the heading brings the topic that the
    cutting into chunks took away from short chunks.
    """

    def __init__(
        self,
        chunks: Sequence[Chunk],
        k1: float = K1,
        b: float = B,
        tokenizer: Callable[[str], list[str]] = tokenize,
    ) -> None:
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self.tokenize = tokenizer  # the chunks and the questions are cut the same way
        # For each chunk, how many times each word appears in it.
        self.counts = [Counter(tokenizer(f"{chunk.heading}\n{chunk.text}")) for chunk in chunks]
        self.lengths = [sum(counts.values()) for counts in self.counts]
        self.average_length = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0
        # For each word, in how many chunks it appears.
        self.document_frequency = Counter(word for counts in self.counts for word in counts)

    def scores(self, query: str) -> list[float]:
        """The BM25 score of every chunk for the question, in the order of the chunks.

        Each different word of the question counts once; a chunk's score is the sum, over those
        words, of idf(word) * term_score(word in that chunk). A word the chunk does not contain
        adds nothing.
        """
        words = dict.fromkeys(self.tokenize(query))
        total = len(self.chunks)
        result = []
        for counts, length in zip(self.counts, self.lengths, strict=True):
            score = 0.0
            for word in words:
                frequency = counts[word]
                if frequency == 0:
                    continue
                weight = idf(total, self.document_frequency[word])
                score += weight * term_score(
                    frequency, length, self.average_length, self.k1, self.b
                )
            result.append(score)
        return result


def search(index: Index, query: str, top_k: int = 5) -> list[Hit]:
    """The `top_k` chunks that best answer the question, best first.

    A chunk with score 0 shares no word with the question and is never returned, so there can be
    fewer than `top_k` hits, or none. Chunks with the same score keep the order of the text.
    """
    pairs = zip(index.chunks, index.scores(query), strict=True)
    ranked = sorted(pairs, key=lambda pair: pair[1], reverse=True)
    return [Hit(chunk, score) for chunk, score in ranked[:top_k] if score > 0]
