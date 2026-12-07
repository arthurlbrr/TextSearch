"""Store document embeddings in PostgreSQL (pgvector) and search them."""

import os
from pathlib import Path

from psycopg import Connection, sql

from .embeddings import Embedder, check_texts
from .search_engine import SearchResult

DIMENSIONS = 384
DEFAULT_TABLE = "documents"


def database_url(env_file: str | Path = ".env") -> str:
    """DATABASE_URL from the environment, or else from the .env file."""
    url = os.environ.get("DATABASE_URL")
    if url:
        return url
    path = Path(env_file)
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "DATABASE_URL" and value.strip():
                return value.strip()
    raise RuntimeError("DATABASE_URL is not set (environment or .env)")


class VectorStore:
    """A table of (id, text, embedding) searched by cosine distance."""

    def __init__(
        self, connection: Connection, embedder: Embedder, table: str = DEFAULT_TABLE
    ) -> None:
        if not isinstance(table, str) or not table:
            raise TypeError("table must be a non-empty str")
        self._connection = connection
        self._embedder = embedder
        self._table = sql.Identifier(table)

    def create_table(self) -> None:
        """Create the pgvector extension and the table if they do not exist."""
        with self._connection.cursor() as cursor:
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cursor.execute(
                sql.SQL(
                    "CREATE TABLE IF NOT EXISTS {} ("
                    " id integer PRIMARY KEY,"
                    " text text NOT NULL,"
                    " embedding vector({}) NOT NULL)"
                ).format(self._table, sql.Literal(DIMENSIONS))
            )
        self._connection.commit()

    def add(self, documents: list[str]) -> None:
        """Embed the documents and insert them in one batch.

        Ids follow on from the ones already in the table, so a store filled
        from an empty table uses the same numbers as SearchEngine (0, 1, 2...).
        """
        check_texts(documents)
        if not documents:
            return
        vectors = self._embedder.encode(documents)
        if len(vectors) != len(documents):
            raise ValueError("the embedder must return one vector per document")
        for vector in vectors:
            if len(vector) != DIMENSIONS:
                raise ValueError(f"every vector must have {DIMENSIONS} numbers")

        with self._connection.cursor() as cursor:
            cursor.execute(
                sql.SQL("SELECT COALESCE(MAX(id) + 1, 0) FROM {}").format(self._table)
            )
            first_id = cursor.fetchone()[0]
            cursor.executemany(
                sql.SQL(
                    "INSERT INTO {} (id, text, embedding) VALUES (%s, %s, %s::vector)"
                ).format(self._table),
                [
                    (first_id + offset, text, _to_pgvector(vector))
                    for offset, (text, vector) in enumerate(zip(documents, vectors))
                ],
            )
        self._connection.commit()

    def search(self, query: str, k: int = 3) -> list[SearchResult]:
        """Return the k closest documents, best first, score = 1 - distance."""
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("k must be an integer")
        if k < 1:
            raise ValueError("k must be at least 1")
        if not isinstance(query, str):
            raise TypeError("query must be a str")
        if not query.strip():
            return []

        query_vector = _to_pgvector(self._embedder.encode([query])[0])
        with self._connection.cursor() as cursor:
            cursor.execute(
                sql.SQL(
                    "SELECT id, text, embedding <=> %s::vector AS distance"
                    " FROM {} ORDER BY distance, id LIMIT %s"
                ).format(self._table),
                (query_vector, k),
            )
            rows = cursor.fetchall()
        return [SearchResult(text, 1 - distance, id_) for id_, text, distance in rows]

    def count(self) -> int:
        """Number of stored documents."""
        with self._connection.cursor() as cursor:
            cursor.execute(sql.SQL("SELECT COUNT(*) FROM {}").format(self._table))
            return cursor.fetchone()[0]

    def clear(self) -> None:
        """Remove every document."""
        with self._connection.cursor() as cursor:
            cursor.execute(sql.SQL("TRUNCATE {}").format(self._table))
        self._connection.commit()

    def drop_table(self) -> None:
        """Delete the table itself (used by the tests)."""
        with self._connection.cursor() as cursor:
            cursor.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(self._table))
        self._connection.commit()


def _to_pgvector(vector: list[float]) -> str:
    """pgvector's text format, '[0.1,0.2,...]', sent as a %s parameter."""
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"
