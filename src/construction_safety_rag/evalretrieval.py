"""Measuring the retrieval on the evaluation questions: the ranks, a summary and the gate.

No language model is involved, so this costs nothing and gives the same numbers every time.
"""

from collections.abc import Mapping, Sequence

from construction_safety_rag import db
from construction_safety_rag.answer import MIN_SCORE, TOP_K, Retriever
from construction_safety_rag.bm25 import Index, search
from construction_safety_rag.embeddings import DEFAULT_TABLE, Embedder
from construction_safety_rag.evalset import COVERED, Question
from construction_safety_rag.metrics import first_rank, hits_at, mrr, wilson_interval
from construction_safety_rag.rerank import Reranker, rerank_search
from construction_safety_rag.retrieval import hybrid_search, vector_search

MODES = ("bm25", "vector", "hybrid", "rerank")
WIDER_K = 8  # a second cut-off to look at: what sending twice as many chunks would give
DEPTH = 20  # how many chunks each search returns: the "hit@20" of the summary


def make_retrievers(
    modes: Sequence[str],
    index: Index,
    connection: db.Connection | None,
    embedder: Embedder | None,
    table: str = DEFAULT_TABLE,
    reranker: Reranker | None = None,
    jurisdiction: str = db.JURISDICTION,
) -> dict[str, Retriever]:
    """The search of each mode, by name.

    `vector` and `hybrid` need the connection and embedder; `rerank` needs the reranker too.
    """
    retrievers: dict[str, Retriever] = {}
    for mode in modes:
        if mode == "bm25":
            retrievers[mode] = lambda question, top_k: search(index, question, top_k)
        elif connection is None or embedder is None:
            raise ValueError(f"the mode {mode!r} needs a database connection and an embedder")
        elif mode == "vector":
            retrievers[mode] = lambda question, top_k: vector_search(
                question, connection, embedder, top_k, table, jurisdiction
            )
        elif mode == "hybrid":
            retrievers[mode] = lambda question, top_k: hybrid_search(
                question, index, connection, embedder, top_k, table=table, jurisdiction=jurisdiction
            )
        elif mode == "rerank":
            if reranker is None:
                raise ValueError("the mode 'rerank' needs a reranker")
            retrievers[mode] = lambda question, top_k: rerank_search(
                question, index, connection, embedder, reranker, top_k, table=table
            )
        else:
            raise ValueError(f"unknown mode {mode!r}: choose from {', '.join(MODES)}")
    return retrievers


def rank_questions(
    questions: Sequence[Question], retriever: Retriever, depth: int = DEPTH
) -> list[int | None]:
    """The rank of the expected section for each question, in order (None: not in the first
    `depth` chunks). Only answerable and ambiguous questions have expected sections, so only they
    are ranked; for an ambiguous question the rank is that of the first case found.
    """
    return [
        first_rank(
            question.expected_sections, [hit.chunk.path for hit in retriever(question.text, depth)]
        )
        for question in questions
        if question.kind in COVERED
    ]


def best_scores(questions: Sequence[Question], index: Index) -> list[float]:
    """The best BM25 score of each question, in order: what the "not covered" gate looks at."""
    scores = []
    for question in questions:
        hits = search(index, question.text, 1)
        scores.append(hits[0].score if hits else 0.0)
    return scores


def format_ranks(
    questions: Sequence[Question], ranks_by_mode: Mapping[str, Sequence[int | None]], depth: int
) -> str:
    """A table: one row per answerable question, one column per mode, with `>depth` when missing."""
    answerable = [question for question in questions if question.kind in COVERED]
    width = max([len("question"), *(len(question.id) for question in answerable)])
    lines = ["question".ljust(width) + "".join(f"  {mode:>8}" for mode in ranks_by_mode)]
    for number, question in enumerate(answerable):
        cells = []
        for ranks in ranks_by_mode.values():
            rank = ranks[number]
            cells.append(f"{(f'>{depth}' if rank is None else str(rank)):>8}")
        lines.append(question.id.ljust(width) + "".join(f"  {cell}" for cell in cells))
    return "\n".join(lines)


def format_count(successes: int, total: int) -> str:
    low, high = wilson_interval(successes, total)
    return f"{successes}/{total} ({low:.0%}-{high:.0%})"


def format_summary(ranks_by_mode: Mapping[str, Sequence[int | None]], depth: int) -> str:
    """For each mode: hits in the first place, the first TOP_K (what goes to the model), the first
    WIDER_K (when it is between them) and the first `depth`, each as a count with its 95%
    interval, and the mean reciprocal rank.
    """
    lines = []
    for mode, ranks in ranks_by_mode.items():
        total = len(ranks)
        cuts = [1, TOP_K] + ([WIDER_K] if TOP_K < WIDER_K < depth else []) + [depth]
        hits = "  ".join(f"hit@{k} {format_count(hits_at(ranks, k), total)}" for k in cuts)
        lines.append(f"{mode:>8}  {hits}  MRR {mrr(ranks):.2f}")
    return "\n".join(lines)


def format_gate(
    answerable: Sequence[float], not_covered: Sequence[float], min_score: float = MIN_SCORE
) -> str:
    """What the gate does with these questions, from their best BM25 scores.

    The gate refuses a question when its best score is under `min_score`. The text gives the
    range of the scores of each kind, how many of each kind the gate gets right, and whether any
    limit would separate the two kinds on these questions.
    """
    lines = [f"the gate refuses a question whose best BM25 score is under {min_score:.1f}:"]
    for label, scores in (("answerable", answerable), ("not covered", not_covered)):
        if scores:
            lines.append(
                f"  {label} ({len(scores)}): scores from {min(scores):.1f} to {max(scores):.1f}"
            )
    passed = sum(score >= min_score for score in answerable)
    stopped = sum(score < min_score for score in not_covered)
    lines.append(
        f"  gate lets through {passed} of {len(answerable)} answerable"
        f" and stops {stopped} of {len(not_covered)} not covered"
    )
    if answerable and not_covered:
        if min(answerable) > max(not_covered):
            lines.append(
                f"  a limit between {max(not_covered):.1f} and {min(answerable):.1f} would "
                "separate them on these questions"
            )
        else:
            lines.append(
                f"  the scores overlap (a not covered question reaches {max(not_covered):.1f}, "
                f"an answerable one is as low as {min(answerable):.1f}): "
                "no limit separates them"
            )
    return "\n".join(lines)
