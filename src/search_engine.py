"""Search the documents closest to a question."""

from dataclasses import dataclass

from .similarity import cosine_similarity
from .tfidf import build_vocabulary, inverse_document_frequency, vectorize
from .tokenizer import tokenize


@dataclass(frozen=True)
class SearchResult:
    """A document and its score."""

    text: str
    score: float


class SearchEngine:
    """TF-IDF search over a fixed list of documents."""

    def __init__(self, documents: list[str]) -> None:
        """Compute everything about the documents once."""
        if not isinstance(documents, list):
            raise TypeError("documents must be a list")
        if not documents:
            raise ValueError("documents is empty")

        tokenized = []
        for index, document in enumerate(documents):
            tokens = tokenize(document)
            if not tokens:
                raise ValueError(f"document {index} has no usable word")
            tokenized.append(tokens)

        self._documents = list(documents)
        self._vocabulary = build_vocabulary(tokenized)
        self._idf = inverse_document_frequency(tokenized)
        self._vectors = [
            vectorize(tokens, self._vocabulary, self._idf) for tokens in tokenized
        ]

    @property
    def document_count(self) -> int:
        """Number of documents."""
        return len(self._documents)

    @property
    def vocabulary_size(self) -> int:
        """Number of different words."""
        return len(self._vocabulary)

    def search(self, query: str, k: int = 3) -> list[SearchResult]:
        """Return at most k documents with a score above 0, best first."""
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("k must be an integer")
        if k < 1:
            raise ValueError("k must be at least 1")

        query_vector = vectorize(tokenize(query), self._vocabulary, self._idf)
        if not any(query_vector):
            return []

        results = []
        for text, vector in zip(self._documents, self._vectors):
            score = cosine_similarity(query_vector, vector)
            if score > 0:
                results.append(SearchResult(text, score))

        results.sort(key=lambda result: result.score, reverse=True)
        return results[:k]
