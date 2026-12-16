"""The retrieval with LlamaIndex: its nodes, its embedding interface and its pgvector store.

Like LangChain, LlamaIndex cannot read our `chunks` table: its store makes a table of its own
(`data_<name>`). So the same chunks are loaded into it, with the same embedding model, and found
again from there.
"""

from collections.abc import Sequence

from llama_index.core import VectorStoreIndex
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.llms import MockLLM
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from llama_index.vector_stores.postgres import PGVectorStore
from pydantic import PrivateAttr
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError

from construction_safety_rag.bm25 import Hit, Index, search
from construction_safety_rag.chunks import passage_text
from construction_safety_rag.db import DatabaseError
from construction_safety_rag.embeddings import DIMENSIONS, Embedder, Vector
from construction_safety_rag.models import Chunk

TABLE = "osha_1926"  # LlamaIndex keeps our chunks in the table "data_osha_1926"
DEFAULT_NAME = TABLE  # what `csrag compare-index` uses when no name is given


class ChunkEmbedding(BaseEmbedding):
    """Our embedder, in the shape LlamaIndex asks for.

    LlamaIndex calls `_get_text_embedding(s)` for the nodes it stores and `_get_query_embedding`
    for a question. The "passage: " and "query: " prefixes the e5 model needs are added by our
    embedder, so they are not forgotten.
    """

    _embedder: Embedder = PrivateAttr()

    def __init__(self, embedder: Embedder) -> None:
        super().__init__(model_name="multilingual-e5-small")
        self._embedder = embedder

    def _get_text_embedding(self, text: str) -> Vector:
        return self._embedder.embed_passages([text])[0]

    def _get_text_embeddings(self, texts: list[str]) -> list[Vector]:
        return self._embedder.embed_passages(texts)

    def _get_query_embedding(self, query: str) -> Vector:
        return self._embedder.embed_query(query)

    async def _aget_query_embedding(self, query: str) -> Vector:
        return self._embedder.embed_query(query)


def to_node(chunk: Chunk) -> TextNode:
    """A LlamaIndex node for a chunk.

    Its text is what we embed for a chunk (`passage_text`: the heading, a new line, the text), and
    its metadata is a dict with the keys "path", "section_id", "heading" and "subpart", which are
    what is needed to rebuild the chunk later. Its id is the path of the chunk.

    LlamaIndex adds a node's metadata to its text before embedding it ("path: ...", "heading: ...")
    unless the keys are listed in `excluded_embed_metadata_keys`. Here every key is listed, so the
    vector is made from `passage_text` alone, the same as in our own table. The same keys are kept
    out of what a language model would read (`excluded_llm_metadata_keys`).
    """
    metadata = {
        "path": chunk.path,
        "section_id": chunk.section_id,
        "heading": chunk.heading,
        "subpart": chunk.subpart,
    }
    return TextNode(
        id_=chunk.path,
        text=passage_text(chunk),
        metadata=metadata,
        excluded_embed_metadata_keys=list(metadata),
        excluded_llm_metadata_keys=list(metadata),
    )


def hit_from_node(result: NodeWithScore) -> Hit:
    """The Hit for a node that was found, with its score. The reverse of `to_node`.

    The text of the chunk is the text of the node without the heading and the new line that
    `to_node` put in front of it. A result without a score (LlamaIndex allows it) gets 0.0.
    """
    node = result.node
    metadata = node.metadata
    text = node.get_content().removeprefix(f"{metadata['heading']}\n")
    chunk = Chunk(
        metadata["path"], metadata["section_id"], metadata["heading"], metadata["subpart"], text
    )
    return Hit(chunk, result.score or 0.0)


def llamaindex_hybrid(
    vector_retriever: BaseRetriever, keyword_retriever: BaseRetriever
) -> QueryFusionRetriever:
    """LlamaIndex's hybrid search: the two retrievers joined by reciprocal rank fusion.

    The settings that matter, and what the library does if they are left out:
    - `mode`: reciprocal rank fusion (the default only puts the results in order of their own
      scores, which cannot be compared: a BM25 score and a similarity are not the same scale).
    - `similarity_top_k`: how many results come back. The default is 2, so it would cut the result
      to two chunks without a word. 40 keeps everything two lists of 20 can give.
    - `num_queries=1`: the library can ask a language model for more versions of the question. 1
      means only ours. A model is still needed by the constructor, so a mock that is never called
      is given (without it, the library looks for OpenAI's package and raises ImportError).
    - `use_async=False`: the two searches run one after the other; no event loop.
    - There are no weights: in this mode the library fuses with a constant of 60 and ignores
      `retriever_weights`, so both sides count the same. Two results are the same chunk when
      their hash (text and metadata) is the same.
    """
    return QueryFusionRetriever(
        [vector_retriever, keyword_retriever],
        llm=MockLLM(),
        mode=FUSION_MODES.RECIPROCAL_RANK,
        similarity_top_k=40,
        num_queries=1,
        use_async=False,
    )


class Bm25Retriever(BaseRetriever):
    """Our BM25 search, in the shape LlamaIndex asks for, so that its fusion can use it.

    A LlamaIndex retriever has `retrieve(question)`, which calls `_retrieve` and gives nodes with
    scores. LlamaIndex's own BM25 retriever needs the `bm25s` package and its own text splitting.
    """

    def __init__(self, index: Index, k: int = 20) -> None:
        super().__init__()
        self._index = index
        self._k = k

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        hits = search(self._index, query_bundle.query_str, self._k)
        return [NodeWithScore(node=to_node(hit.chunk), score=hit.score) for hit in hits]


def make_index(
    embedder: Embedder, url: str, table: str = TABLE, reset: bool = False
) -> VectorStoreIndex:
    """LlamaIndex's index over its pgvector store, in the database `url`, for one named table.

    The store makes the table `data_<table>` the first time. `reset` empties it first. Raises
    DatabaseError if the database cannot be used.
    """
    parts = make_url(url)
    try:
        store = PGVectorStore.from_params(
            host=parts.host,
            port=str(parts.port),
            database=parts.database,
            user=parts.username,
            password=parts.password,
            table_name=table,
            embed_dim=DIMENSIONS,
            use_jsonb=True,
        )
        if reset:
            store.clear()
    except Exception as error:
        raise DatabaseError(_first_line(error)) from error
    return VectorStoreIndex.from_vector_store(store, embed_model=ChunkEmbedding(embedder))


def index_chunks(index: VectorStoreIndex, chunks: Sequence[Chunk]) -> None:
    """Stores the chunks, with their vectors, in the index.

    LlamaIndex adds rows even when a node with that id is already there, so the rows of these
    chunks are deleted first: storing a chunk again replaces it instead of adding a second copy.
    """
    try:
        index.vector_store.delete_nodes(node_ids=[chunk.path for chunk in chunks])
        index.insert_nodes([to_node(chunk) for chunk in chunks])
    except SQLAlchemyError as error:
        raise DatabaseError(_first_line(error)) from error


def load_into(embedder: Embedder, url: str, name: str, chunks: Sequence[Chunk]) -> None:
    """Empties the table `name` (or makes it) and stores the chunks in it."""
    index_chunks(make_index(embedder, url, name, reset=True), chunks)


def vector_retriever(index: VectorStoreIndex, top_k: int) -> BaseRetriever:
    """LlamaIndex's search by meaning over the index: the `top_k` closest nodes."""
    return index.as_retriever(similarity_top_k=top_k)


def vector_hits(index: VectorStoreIndex, question: str, top_k: int) -> list[Hit]:
    """The `top_k` chunks closest in meaning to the question, best first, as our Hits."""
    return hybrid_hits(vector_retriever(index, top_k), question, top_k)


def hybrid_hits(retriever: BaseRetriever, question: str, top_k: int) -> list[Hit]:
    """The best `top_k` chunks of a retriever, as our Hits, best first.

    A database that cannot be used shows up here, not when the index is made: LlamaIndex logs the
    problem when it makes its table, goes on, and fails at the first search.
    """
    try:
        results = retriever.retrieve(question)
    except SQLAlchemyError as error:
        raise DatabaseError(_first_line(error)) from error
    return [hit_from_node(result) for result in results[:top_k]]


def _first_line(error: Exception) -> str:
    """The first line of an error: what went wrong, without the library's long explanation."""
    return f"LlamaIndex's store could not use the database: {str(error).splitlines()[0]}"
