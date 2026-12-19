from collections.abc import Sequence

from construction_safety_rag import db
from construction_safety_rag.bm25 import Hit, Index
from construction_safety_rag.embeddings import DIMENSIONS, Vector
from construction_safety_rag.models import Chunk
from construction_safety_rag.retrieval import hybrid_search, vector_search


def chunk(path: str, text: str) -> Chunk:
    return Chunk(path=path, section_id="1926.502", heading="Rules", subpart="M", text=text)


def padded(*numbers: float) -> Vector:
    return [*numbers] + [0.0] * (DIMENSIONS - len(numbers))


class StubEmbedder:
    """Gives every question the same vector, so each test decides what is close to it."""

    def __init__(self, question: Vector) -> None:
        self.question = question
        self.asked: list[str] = []

    def embed_passages(self, texts: Sequence[str]) -> list[Vector]:
        raise AssertionError("searching must not embed the passages")

    def embed_query(self, text: str) -> Vector:
        self.asked.append(text)
        return self.question


# The question is "alpha", and its vector points along the first axis.
#   B: has the word twice and a vector close to the question  -> found by both searches
#   K: has the word once among filler and a vector far away    -> found by the words only
#   V: has no "alpha" at all but a vector right on the question -> found by the vectors only
B = chunk("B", "alpha alpha")
K = chunk("K", "alpha filler filler filler filler filler filler")
V = chunk("V", "beta gamma")
STORED = [(B, padded(0.9, 0.436)), (K, padded(0.1, 0.995)), (V, padded(1, 0))]


def load(connection: db.Connection) -> Index:
    db.create_schema(connection)
    chunks = [stored for stored, _ in STORED]
    db.replace_chunks(connection, chunks, [vector for _, vector in STORED])
    return Index(chunks)


def paths(hits: list[Hit]) -> list[str]:
    return [hit.chunk.path for hit in hits]


# vector_search


def test_vector_search_ranks_by_meaning(connection: db.Connection) -> None:
    load(connection)

    hits = vector_search("alpha", connection, StubEmbedder(padded(1, 0)), top_k=3)

    assert paths(hits) == ["V", "B", "K"]


def test_vector_search_returns_at_most_top_k_and_embeds_the_question(
    connection: db.Connection,
) -> None:
    load(connection)
    embedder = StubEmbedder(padded(1, 0))

    hits = vector_search("alpha", connection, embedder, top_k=2)

    assert paths(hits) == ["V", "B"]
    assert embedder.asked == ["alpha"]


# hybrid_search


def test_a_chunk_found_by_both_searches_comes_first(connection: db.Connection) -> None:
    index = load(connection)

    hits = hybrid_search("alpha", index, connection, StubEmbedder(padded(1, 0)), top_k=3)

    # words: B, K. meaning: V, B, K. B is high in both lists; K comes before V by agreement.
    assert paths(hits) == ["B", "K", "V"]


def test_a_chunk_found_by_one_search_can_still_make_it(connection: db.Connection) -> None:
    index = load(connection)

    hits = hybrid_search("alpha", index, connection, StubEmbedder(padded(1, 0)), top_k=3)

    assert "V" in paths(hits)  # no word of the question, but right on its meaning
    assert "K" in paths(hits)  # the word, but far in meaning


def test_the_result_is_cut_to_top_k(connection: db.Connection) -> None:
    index = load(connection)

    hits = hybrid_search("alpha", index, connection, StubEmbedder(padded(1, 0)), top_k=2)

    assert paths(hits) == ["B", "K"]


def test_the_pool_limits_what_each_search_contributes(connection: db.Connection) -> None:
    index = load(connection)

    hits = hybrid_search("alpha", index, connection, StubEmbedder(padded(1, 0)), top_k=3, pool=1)

    assert paths(hits) == ["B", "V"]  # B from the words, V from the meaning, nothing else


def test_the_scores_are_the_fused_scores(connection: db.Connection) -> None:
    index = load(connection)

    hits = hybrid_search("alpha", index, connection, StubEmbedder(padded(1, 0)), top_k=3)

    assert hits[0].score == (1 / 61 + 1 / 62)


def test_the_question_is_embedded_once(connection: db.Connection) -> None:
    index = load(connection)
    embedder = StubEmbedder(padded(1, 0))

    hybrid_search("alpha", index, connection, embedder)

    assert embedder.asked == ["alpha"]


def test_with_nothing_stored_the_words_alone_decide(connection: db.Connection) -> None:
    db.create_schema(connection)
    index = Index([B, K])

    hits = hybrid_search("alpha", index, connection, StubEmbedder(padded(1, 0)), top_k=3)

    assert paths(hits) == ["B", "K"]


# jurisdictions


def test_a_search_reads_only_the_chunks_of_its_jurisdiction(connection: db.Connection) -> None:
    load(connection)
    japanese = chunk("第518条第1項", "高さ二メートル以上の箇所")
    db.replace_chunks(connection, [japanese], [padded(1, 0)], jurisdiction="JP")
    embedder = StubEmbedder(padded(1, 0))

    us_hits = vector_search("alpha", connection, embedder, top_k=10)
    jp_hits = vector_search("高さ", connection, embedder, top_k=10, jurisdiction="JP")
    hybrid = hybrid_search(
        "高さ", Index([japanese]), connection, embedder, top_k=10, jurisdiction="JP"
    )

    assert paths(us_hits) == ["V", "B", "K"]
    assert paths(jp_hits) == ["第518条第1項"]
    assert paths(hybrid) == ["第518条第1項"]
