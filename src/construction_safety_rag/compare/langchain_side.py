"""The retrieval with LangChain: its documents, its embeddings interface and its pgvector store.

LangChain cannot read our `chunks` table: its store makes tables of its own. So the same chunks
are loaded into those tables, with the same embedding model, and found again from there.
"""

from collections.abc import Sequence

from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_postgres import PGVector
from pydantic import ConfigDict
from sqlalchemy.exc import SQLAlchemyError

from construction_safety_rag.bm25 import Hit, Index, search
from construction_safety_rag.chunks import passage_text
from construction_safety_rag.db import DatabaseError
from construction_safety_rag.embeddings import Embedder, Vector
from construction_safety_rag.models import Chunk

COLLECTION = "osha_1926"  # the name LangChain gives to our chunks inside its tables
DEFAULT_NAME = COLLECTION  # what `csrag compare-index` uses when no name is given


class ChunkEmbeddings(Embeddings):
    """Our embedder, in the shape LangChain asks for.

    LangChain calls `embed_documents` for the texts it stores and `embed_query` for a question.
    The "passage: " and "query: " prefixes the e5 model needs are added by our embedder, so they
    are not forgotten: a library's own wrapper for the same model would not add them, and the
    search would get worse without any error.
    """

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder

    def embed_documents(self, texts: list[str]) -> list[Vector]:
        return self._embedder.embed_passages(texts)

    def embed_query(self, text: str) -> Vector:
        return self._embedder.embed_query(text)


def connection_string(url: str) -> str:
    """The database URL as LangChain's store wants it: with the psycopg 3 driver named.

    "postgresql://csrag:pw@host:5436/csrag" gives "postgresql+psycopg://csrag:pw@host:5436/csrag".
    A URL that already names the driver is returned as it is.
    """
    return url.replace("postgresql://", "postgresql+psycopg://", 1)


def to_document(chunk: Chunk) -> Document:
    """A LangChain Document for a chunk.

    Its `page_content` is what we embed for a chunk (`passage_text`: the heading, a new line, the
    text), so that the vector is the same as the one in our own table. Its `metadata` is a dict
    with the keys "path", "section_id", "heading" and "subpart", which are what is needed to
    rebuild the chunk later and, for "path", to tell chunks apart.
    """
    return Document(
        page_content=passage_text(chunk),
        metadata={
            "path": chunk.path,
            "section_id": chunk.section_id,
            "heading": chunk.heading,
            "subpart": chunk.subpart,
        },
    )


def hit_from_document(document: Document, score: float) -> Hit:
    """The Hit for a Document that was found, with its score. The reverse of `to_document`.

    The text of the chunk is the `page_content` without the heading and the new line that
    `to_document` put in front of it. Only that first heading is removed, even if the text itself
    starts with the same words.
    """
    metadata = document.metadata
    text = document.page_content.removeprefix(f"{metadata['heading']}\n")
    chunk = Chunk(
        metadata["path"], metadata["section_id"], metadata["heading"], metadata["subpart"], text
    )
    return Hit(chunk, float(score))


def make_store(
    embedder: Embedder, url: str, collection: str = COLLECTION, reset: bool = False
) -> PGVector:
    """LangChain's pgvector store, in the database `url`, for one named collection of chunks.

    The store makes its own tables (`langchain_pg_collection` and `langchain_pg_embedding`) the
    first time. `reset` empties the collection first. Raises DatabaseError if the database cannot
    be used.
    """
    try:
        return PGVector(
            embeddings=ChunkEmbeddings(embedder),
            collection_name=collection,
            connection=connection_string(url),
            use_jsonb=True,
            pre_delete_collection=reset,
        )
    except Exception as error:
        # The store raises a bare `Exception` ("Failed to create vector extension: ...") when the
        # database cannot be reached, so there is no narrower type to catch here.
        raise DatabaseError(_first_line(error)) from error


def index_chunks(store: PGVector, chunks: Sequence[Chunk]) -> None:
    """Stores the chunks, with their vectors, in the store.

    The id of a row is the name of the collection and the path of the chunk, so storing a chunk
    again replaces it instead of adding a second copy. The name is part of it because the store
    keeps one id for the whole table: with the path alone, a second collection holding the same
    chunks would find the ids taken, and its rows would stay in the first collection.
    """
    ids = [f"{store.collection_name}/{chunk.path}" for chunk in chunks]
    try:
        store.add_documents([to_document(chunk) for chunk in chunks], ids=ids)
    except SQLAlchemyError as error:
        raise DatabaseError(_first_line(error)) from error


def load_into(embedder: Embedder, url: str, name: str, chunks: Sequence[Chunk]) -> None:
    """Empties the collection `name` (or makes it) and stores the chunks in it."""
    index_chunks(make_store(embedder, url, name, reset=True), chunks)


def vector_hits(store: PGVector, question: str, top_k: int) -> list[Hit]:
    """The `top_k` chunks closest in meaning to the question, best first, as our Hits.

    LangChain's store gives the cosine distance (0 is identical); the score of a Hit is the
    similarity, 1 minus the distance, as in `csrag ask --retrieval vector`.
    """
    results = store.similarity_search_with_score(question, k=top_k)
    return [hit_from_document(document, 1 - distance) for document, distance in results]


class Bm25Retriever(BaseRetriever):
    """Our BM25 search, in the shape LangChain asks for, so that its ensemble can use it.

    A LangChain retriever is anything with `invoke(question)` that returns Documents. LangChain's
    own BM25 packages are not used: `rank-bm25` has had no release since 2022, and ours is the one
    the rest of the project (and its tests) already rely on.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)  # `Index` is not a pydantic type

    index: Index
    k: int = 20

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return [to_document(hit.chunk) for hit in search(self.index, query, self.k)]


def langchain_hybrid(
    vector_retriever: BaseRetriever, keyword_retriever: BaseRetriever
) -> EnsembleRetriever:
    """LangChain's hybrid search: the two retrievers joined by reciprocal rank fusion.

    The vector retriever goes first. The two count the same (weights 0.5 and 0.5), the fusion
    constant is 60 as in our own `rrf`, and two results are the same chunk when they have the same
    "path" (by default the library compares the whole text).
    """
    return EnsembleRetriever(
        retrievers=[vector_retriever, keyword_retriever],
        weights=[0.5, 0.5],
        c=60,
        id_key="path",
    )


def hybrid_hits(retriever: BaseRetriever, question: str, top_k: int) -> list[Hit]:
    """The best `top_k` chunks of a retriever, as our Hits, best first.

    A retriever returns Documents in order but without scores, so every Hit gets the score 0.0:
    only its place in the list means something.
    """
    return [hit_from_document(document, 0.0) for document in retriever.invoke(question)[:top_k]]


def _first_line(error: Exception) -> str:
    """The first line of an error: what went wrong, without the library's long explanation."""
    return f"LangChain's store could not use the database: {str(error).splitlines()[0]}"
