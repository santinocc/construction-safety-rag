"""Finding the chunks that answer a question: by meaning (vectors), or by meaning and words."""

from construction_safety_rag import db
from construction_safety_rag.answer import TOP_K
from construction_safety_rag.bm25 import Hit, Index, search
from construction_safety_rag.embeddings import DEFAULT_TABLE, Embedder
from construction_safety_rag.fusion import rrf

# How many chunks each search returns before they are combined. If each returned only `top_k`,
# a chunk that both rank 5th would never be seen, although together they make it a good one.
POOL = 20


def vector_search(
    question: str,
    connection: db.Connection,
    embedder: Embedder,
    top_k: int = TOP_K,
    table: str = DEFAULT_TABLE,
    jurisdiction: str = db.JURISDICTION,
) -> list[Hit]:
    """The chunks of a jurisdiction closest in meaning to the question, by the `table` vectors."""
    query = embedder.embed_query(question)
    return db.nearest(connection, query, top_k, jurisdiction=jurisdiction, table=table)


def hybrid_search(
    question: str,
    index: Index,
    connection: db.Connection,
    embedder: Embedder,
    top_k: int = TOP_K,
    pool: int = POOL,
    table: str = DEFAULT_TABLE,
    jurisdiction: str = db.JURISDICTION,
) -> list[Hit]:
    """The best `top_k` chunks by the words (BM25) and the meaning (vectors) together.

    Each search returns its best `pool` chunks, and the two lists are combined with rrf: a chunk
    that both lists like comes first, and one that only a list likes can still make it.
    """
    keyword_hits = search(index, question, pool)
    query = embedder.embed_query(question)
    vector_hits = db.nearest(connection, query, pool, jurisdiction=jurisdiction, table=table)
    return rrf([keyword_hits, vector_hits])[:top_k]
