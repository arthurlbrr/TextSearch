"""Reciprocal Rank Fusion (RRF) and a search that merges BM25 and embeddings."""

from .search_engine import SearchEngine, SearchResult
from .vector_store import VectorStore

DEFAULT_C = 60


def reciprocal_rank_fusion(
    rankings: list[list[int]], c: int = DEFAULT_C
) -> list[tuple[int, float]]:
    """Return (document, score) pairs, best first, smallest document on ties.

    Each ranking lists document numbers from best to worst. A document earns
    1 / (c + rank) in every ranking where it appears (rank starts at 1) and
    nothing in the others. Only ranks matter, never the original scores.
    """
    if isinstance(c, bool) or not isinstance(c, int):
        raise TypeError("c must be an integer")
    if c < 0:
        raise ValueError("c must be at least 0")

    scores: dict[int, float] = {}
    for ranking in rankings:
        seen: set[int] = set()
        for rank, document in enumerate(ranking, start=1):
            if document in seen:
                continue
            seen.add(document)
            scores[document] = scores.get(document, 0.0) + 1 / (c + rank)

    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


MODES = ("bm25", "vector", "hybrid")
CANDIDATES = 20


class HybridSearch:
    """Search with BM25, with embeddings, or with both merged by RRF.

    The engine and the store must hold the same documents under the same
    numbers: document i of the engine is row id i of the table.
    """

    def __init__(self, engine: SearchEngine, store: VectorStore) -> None:
        if engine.document_count != store.count():
            raise ValueError(
                f"the engine has {engine.document_count} documents "
                f"but the store has {store.count()}"
            )
        self._engine = engine
        self._store = store

    def search(
        self, query: str, k: int = 3, mode: str = "hybrid"
    ) -> list[SearchResult]:
        """Return at most k documents, best first.

        In hybrid mode, each method gives its CANDIDATES best documents and
        the score of a result is its RRF score.
        """
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("k must be an integer")
        if k < 1:
            raise ValueError("k must be at least 1")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not isinstance(query, str):
            raise TypeError("query must be a str")
        if not query.strip():
            return []

        if mode == "bm25":
            return self._engine.search(query, k=k, scoring="bm25")
        if mode == "vector":
            return self._store.search(query, k=k)

        candidates = max(CANDIDATES, k)
        bm25 = self._engine.search(query, k=candidates, scoring="bm25")
        vector = self._store.search(query, k=candidates)

        texts = {result.index: result.text for result in bm25 + vector}
        fused = reciprocal_rank_fusion(
            [[result.index for result in bm25], [result.index for result in vector]]
        )
        return [
            SearchResult(texts[index], score, index) for index, score in fused[:k]
        ]
