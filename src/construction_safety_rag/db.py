"""The PostgreSQL database (with the pgvector extension) where the chunks and their vectors live.

One table for each embedding model (`chunks` for the default one), one row per chunk: the text,
where it comes from and its vector. The rows have a `jurisdiction` ("US" now) so that a search
can be limited to one country's rules. Every function takes the `table` to work on, and the
size of its vectors where that matters; they default to the default model.
"""

import os
from collections.abc import Mapping, Sequence
from typing import Any

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg import sql

from construction_safety_rag.bm25 import Hit
from construction_safety_rag.embeddings import DEFAULT_TABLE, DIMENSIONS
from construction_safety_rag.models import Chunk

JURISDICTION = "US"
Connection = psycopg.Connection[Any]

# `position` is the place of the chunk in the document, so the chunks come back in the same order
# as when they were cut. The vector column must have the size of the embedding model's vectors.
# The names of the table and of its index are put in with `sql.Identifier`, which quotes them.
SCHEMA = """
CREATE TABLE IF NOT EXISTS {table} (
    path         text PRIMARY KEY,
    jurisdiction text NOT NULL,
    position     integer NOT NULL,
    section_id   text NOT NULL,
    heading      text NOT NULL,
    subpart      text NOT NULL,
    text         text NOT NULL,
    embedding    vector({dimensions}) NOT NULL
);
CREATE INDEX IF NOT EXISTS {index} ON {table} (jurisdiction);
"""

# No vector index on purpose: with a few hundred rows PostgreSQL compares the question with every
# row in milliseconds and gives the exact nearest ones. An index (HNSW) is for far larger tables.
INSERT = """
INSERT INTO {table} (path, jurisdiction, position, section_id, heading, subpart, text, embedding)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
"""

DELETE = "DELETE FROM {table} WHERE jurisdiction = %s"

LOAD = """
SELECT path, section_id, heading, subpart, text FROM {table}
WHERE jurisdiction = %s ORDER BY position
"""

NEAREST = """
SELECT path, section_id, heading, subpart, text, 1 - (embedding <=> %s) FROM {table}
WHERE jurisdiction = %s ORDER BY embedding <=> %s LIMIT %s
"""


def _query(template: str, table: str) -> sql.Composed:
    """The statement with the name of the table put in as an identifier."""
    return sql.SQL(template).format(table=sql.Identifier(table))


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


def create_schema(
    connection: Connection, table: str = DEFAULT_TABLE, dimensions: int = DIMENSIONS
) -> None:
    """Makes the table of a model, with a vector column of that model's size, if it is missing."""
    statement = sql.SQL(SCHEMA).format(
        table=sql.Identifier(table),
        index=sql.Identifier(f"{table}_jurisdiction"),
        dimensions=sql.SQL(str(int(dimensions))),
    )
    connection.execute(statement)
    connection.commit()


def replace_chunks(
    connection: Connection,
    chunks: Sequence[Chunk],
    vectors: Sequence[Sequence[float]],
    jurisdiction: str = JURISDICTION,
    table: str = DEFAULT_TABLE,
    dimensions: int = DIMENSIONS,
) -> None:
    """Replaces all the chunks of a jurisdiction by these, in one transaction.

    Either everything is replaced or, if something fails, nothing is. Needs one vector per chunk,
    each with `dimensions` numbers. Raises ValueError otherwise.
    """
    if len(chunks) != len(vectors):
        raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
    for vector in vectors:
        if len(vector) != dimensions:
            raise ValueError(f"a vector has {len(vector)} numbers, the table needs {dimensions}")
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
        connection.execute(_query(DELETE, table), (jurisdiction,))
        with connection.cursor() as cursor:
            cursor.executemany(_query(INSERT, table), rows)


def load_chunks(
    connection: Connection, jurisdiction: str = JURISDICTION, table: str = DEFAULT_TABLE
) -> list[Chunk]:
    """The chunks of a jurisdiction, in document order, without their vectors."""
    rows = connection.execute(_query(LOAD, table), (jurisdiction,)).fetchall()
    return [
        Chunk(path=path, section_id=section_id, heading=heading, subpart=subpart, text=text)
        for path, section_id, heading, subpart, text in rows
    ]


def nearest(
    connection: Connection,
    query: Sequence[float],
    k: int = 5,
    jurisdiction: str = JURISDICTION,
    table: str = DEFAULT_TABLE,
) -> list[Hit]:
    """The `k` chunks of a jurisdiction whose vectors are closest to the question's vector.

    The best come first, and each hit's score is the cosine similarity (1 for the same direction).
    The database does the work: `<=>` is pgvector's cosine distance, and 1 minus it is the
    similarity. Fewer than `k` chunks give fewer hits; none give [].
    """
    rows = connection.execute(
        _query(NEAREST, table),
        (Vector(list(query)), jurisdiction, Vector(list(query)), k),
    ).fetchall()
    return [
        Hit(Chunk(path, section_id, heading, subpart, text), float(similarity))
        for path, section_id, heading, subpart, text, similarity in rows
    ]
