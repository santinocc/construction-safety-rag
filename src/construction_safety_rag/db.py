"""The PostgreSQL database (with the pgvector extension) where the chunks and their vectors live.

One table, `chunks`, one row per chunk: the text, where it comes from and its vector. The rows
have a `jurisdiction` ("US" now) so that a search can be limited to one country's rules.
"""

import os
from collections.abc import Mapping, Sequence
from typing import Any

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector

from construction_safety_rag.bm25 import Hit
from construction_safety_rag.embeddings import DIMENSIONS
from construction_safety_rag.models import Chunk

JURISDICTION = "US"
Connection = psycopg.Connection[Any]

# `position` is the place of the chunk in the document, so the chunks come back in the same order
# as when they were cut. The vector column must have the size of the embedding model's vectors.
SCHEMA = f"""
CREATE TABLE IF NOT EXISTS chunks (
    path         text PRIMARY KEY,
    jurisdiction text NOT NULL,
    position     integer NOT NULL,
    section_id   text NOT NULL,
    heading      text NOT NULL,
    subpart      text NOT NULL,
    text         text NOT NULL,
    embedding    vector({DIMENSIONS}) NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_jurisdiction ON chunks (jurisdiction);
"""

# No vector index on purpose: with a few hundred rows PostgreSQL compares the question with every
# row in milliseconds and gives the exact nearest ones. An index (HNSW) is for far larger tables.
INSERT = """
INSERT INTO chunks (path, jurisdiction, position, section_id, heading, subpart, text, embedding)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
"""


class DatabaseError(Exception):
    """The database could not be used. The message says what to do."""


def database_url(environ: Mapping[str, str] = os.environ) -> str:
    """The address of the database, from DATABASE_URL."""
    url = environ.get("DATABASE_URL")
    if not url:
        raise DatabaseError("DATABASE_URL is not set: copy .env.example to .env")
    return url


def connect(url: str) -> Connection:
    """Opens a connection and makes sure the vector extension exists and is known to psycopg."""
    try:
        connection = psycopg.connect(url)
    except psycopg.OperationalError as error:
        raise DatabaseError(
            "could not reach the database: start it with `docker compose up -d --wait`"
        ) from error
    # The extension must exist before psycopg can be taught the vector type.
    connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
    connection.commit()
    register_vector(connection)
    return connection


def create_schema(connection: Connection) -> None:
    connection.execute(SCHEMA)
    connection.commit()


def replace_chunks(
    connection: Connection,
    chunks: Sequence[Chunk],
    vectors: Sequence[Sequence[float]],
    jurisdiction: str = JURISDICTION,
) -> None:
    """Replaces all the chunks of a jurisdiction by these, in one transaction.

    Either everything is replaced or, if something fails, nothing is. Needs one vector per chunk,
    each with DIMENSIONS numbers. Raises ValueError otherwise.
    """
    if len(chunks) != len(vectors):
        raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
    for vector in vectors:
        if len(vector) != DIMENSIONS:
            raise ValueError(f"a vector has {len(vector)} numbers, the table needs {DIMENSIONS}")
    rows = [
        (
            chunk.path,
            jurisdiction,
            position,
            chunk.section_id,
            chunk.heading,
            chunk.subpart,
            chunk.text,
            Vector(list(vector)),
        )
        for position, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
    ]
    with connection.transaction():
        connection.execute("DELETE FROM chunks WHERE jurisdiction = %s", (jurisdiction,))
        with connection.cursor() as cursor:
            cursor.executemany(INSERT, rows)


def load_chunks(connection: Connection, jurisdiction: str = JURISDICTION) -> list[Chunk]:
    """The chunks of a jurisdiction, in document order, without their vectors."""
    rows = connection.execute(
        "SELECT path, section_id, heading, subpart, text FROM chunks"
        " WHERE jurisdiction = %s ORDER BY position",
        (jurisdiction,),
    ).fetchall()
    return [
        Chunk(path=path, section_id=section_id, heading=heading, subpart=subpart, text=text)
        for path, section_id, heading, subpart, text in rows
    ]


def nearest(
    connection: Connection,
    query: Sequence[float],
    k: int = 5,
    jurisdiction: str = JURISDICTION,
) -> list[Hit]:
    """The `k` chunks of a jurisdiction whose vectors are closest to the question's vector.

    The best come first, and each hit's score is the cosine similarity (1 for the same direction).
    The database does the work: `<=>` is pgvector's cosine distance, and 1 minus it is the
    similarity. Fewer than `k` chunks give fewer hits; none give [].
    """
    rows = connection.execute(
        "SELECT path, section_id, heading, subpart, text, 1 - (embedding <=> %s) FROM chunks"
        " WHERE jurisdiction = %s ORDER BY embedding <=> %s LIMIT %s",
        (Vector(list(query)), jurisdiction, Vector(list(query)), k),
    ).fetchall()
    return [
        Hit(Chunk(path, section_id, heading, subpart, text), float(similarity))
        for path, section_id, heading, subpart, text, similarity in rows
    ]
