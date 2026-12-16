"""The retrieval with LangChain: its documents, its embeddings interface and its pgvector store.

LangChain cannot read our `chunks` table: its store makes tables of its own. So the same chunks
are loaded into those tables, with the same embedding model, and found again from there.
"""

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from construction_safety_rag.bm25 import Hit
from construction_safety_rag.chunks import passage_text
from construction_safety_rag.embeddings import Embedder, Vector
from construction_safety_rag.models import Chunk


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
