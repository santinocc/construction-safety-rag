"""The two bodies of rules the assistant can read, and what differs between them.

The US rules (OSHA 29 CFR Part 1926) are English; Japan's 労働安全衛生規則 is Japanese. They differ
in where the text is saved, its date, how it is read, how big a chunk may be and how a text is
cut into search tokens. The rest of the program (BM25, vectors, the answer) is the same for both.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from construction_safety_rag import bm25, chunks, ecfr, elaws, japanese, parser
from construction_safety_rag.answer import (
    JAPANESE_PROMPT,
    MIN_SCORE,
    NOT_COVERED,
    NOT_COVERED_JA,
)
from construction_safety_rag.bm25 import Index
from construction_safety_rag.models import Chunk, Section


@dataclass(frozen=True)
class Jurisdiction:
    name: str  # the value of --jurisdiction
    code: str  # what the database stores in its `jurisdiction` column
    date: str  # the date of the saved text
    directory: Path  # where the text is saved
    max_chars: int  # the longest chunk, in characters
    tokenizer: Callable[[str], list[str]]  # how BM25 cuts a text into tokens
    loader: Callable[[Path, str], list[Section]]  # reads the saved text
    questions: Path  # the evaluation questions
    modes: tuple[str, ...]  # the ways of searching that work for it
    system: str | None  # the system prompt of an answer (None: the one of the level)
    not_covered: str  # the refusal that the checks give without the model
    min_score: float  # the BM25 score under which a question is "not covered"

    def sections(self, directory: Path | None = None, date: str | None = None) -> list[Section]:
        """The sections (articles) of the saved text; the defaults are this jurisdiction's."""
        return self.loader(directory or self.directory, date or self.date)

    def chunks(self, directory: Path | None = None, date: str | None = None) -> list[Chunk]:
        """The chunks of the saved text, cut with this jurisdiction's size limit."""
        return chunks.build_chunks(self.sections(directory, date), self.max_chars)

    def index(self, found: list[Chunk]) -> Index:
        """A BM25 index of the chunks that cuts texts with this jurisdiction's tokenizer."""
        return Index(found, tokenizer=self.tokenizer)


US = Jurisdiction(
    "us", "US", ecfr.ECFR_DATE, Path("data/ecfr"), chunks.MAX_CHARS, bm25.tokenize,
    parser.load_sections, Path("eval/questions.toml"), ("bm25", "vector", "hybrid", "rerank"),
    None, NOT_COVERED, MIN_SCORE,
)  # fmt: skip
# Bigram scores are higher than word scores, so the gate needs its own limit. On the 12 dev
# questions the two off-topic ones scored 5.2 and 10.1, the 8 answerable ones 20.3 and more, and
# the two near misses 21.8 and 24.7 (no limit can stop those): 15.0 is between 10.1 and 20.3.
# Tuned on dev, so read it as optimistic. Measure again if the chunks or the questions change.
JAPANESE_MIN_SCORE = 15.0
# No reranker: the one we use (ms-marco-MiniLM) was trained on English only.
JP = Jurisdiction(
    "jp", elaws.JURISDICTION, elaws.ELAWS_DATE, Path("data/elaws"), elaws.MAX_CHARS,
    japanese.tokenize, elaws.load_sections, Path("eval/questions_ja.toml"),
    ("bm25", "vector", "hybrid"), JAPANESE_PROMPT, NOT_COVERED_JA, JAPANESE_MIN_SCORE,
)  # fmt: skip
JURISDICTIONS = {jurisdiction.name: jurisdiction for jurisdiction in (US, JP)}
