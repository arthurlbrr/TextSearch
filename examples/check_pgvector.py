"""Check that pgvector computes the same cosine as my own cosine_similarity.

Needs the database (docker compose up -d) and the embedding model.
Run: python examples/check_pgvector.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import psycopg

from examples.evaluation_data import DOCUMENTS, QUERIES
from src.embeddings import SentenceTransformerEmbedder
from src.similarity import cosine_similarity
from src.vector_store import VectorStore, database_url

TABLE = "documents_check"
TOLERANCE = 1e-5


class CachingEmbedder:
    """Encode each text once, so pgvector and Python use the very same vectors."""

    def __init__(self, embedder: SentenceTransformerEmbedder) -> None:
        self._embedder = embedder
        self._cache: dict[str, list[float]] = {}

    def encode(self, texts: list[str]) -> list[list[float]]:
        missing = [text for text in dict.fromkeys(texts) if text not in self._cache]
        if missing:
            self._cache.update(zip(missing, self._embedder.encode(missing)))
        return [self._cache[text] for text in texts]


def main() -> None:
    """Compare every (question, document) score and report the largest gap."""
    print("Loading the model...")
    embedder = CachingEmbedder(SentenceTransformerEmbedder())
    document_vectors = embedder.encode(DOCUMENTS)
    queries = list(QUERIES)[:20]

    with psycopg.connect(database_url(), connect_timeout=3) as connection:
        store = VectorStore(connection, embedder, table=TABLE)
        store.drop_table()
        store.create_table()
        store.add(DOCUMENTS)
        try:
            largest_gap = 0.0
            count = 0
            for query in queries:
                query_vector = embedder.encode([query])[0]
                results = store.search(query, k=len(DOCUMENTS))
                if len(results) != len(DOCUMENTS):
                    sys.exit(f"MISSING results for {query!r}")
                for result in results:
                    expected = cosine_similarity(
                        query_vector, document_vectors[result.index]
                    )
                    gap = abs(result.score - expected)
                    if gap > TOLERANCE:
                        sys.exit(
                            f"MISMATCH for {query!r} / document {result.index}: "
                            f"{result.score} != {expected}"
                        )
                    largest_gap = max(largest_gap, gap)
                    count += 1
        finally:
            store.drop_table()

    print(f"OK: {count} scores match my cosine_similarity "
          f"({len(queries)} questions x {len(DOCUMENTS)} documents).")
    print(f"Largest gap: {largest_gap:.2e} (tolerance {TOLERANCE:.0e}).")


if __name__ == "__main__":
    main()
