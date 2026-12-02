"""Search the documents closest to a question."""

from dataclasses import dataclass

from .bm25 import bm25_idf, bm25_term_score
from .index import build_index
from .similarity import sparse_norm
from .stemmer import stem
from .tfidf import inverse_document_frequency, vectorize_sparse
from .tokenizer import tokenize

SCORINGS = ("tfidf", "bm25")


@dataclass(frozen=True)
class SearchResult:
    """A document, its score and its position in the original list."""

    text: str
    score: float
    index: int


class SearchEngine:
    """TF-IDF or BM25 search over a fixed list of documents.

    An inverted index is used, so a search only looks at the documents that
    share at least one word with the question.
    """

    def __init__(self, documents: list[str], stemming: bool = False) -> None:
        """Compute everything about the documents once."""
        if not isinstance(documents, list):
            raise TypeError("documents must be a list")
        if not isinstance(stemming, bool):
            raise TypeError("stemming must be True or False")
        if not documents:
            raise ValueError("documents is empty")
        self._stemming = stemming

        tokenized = []
        for number, document in enumerate(documents):
            tokens = self._tokens(document)
            if not tokens:
                raise ValueError(f"document {number} has no usable word")
            tokenized.append(tokens)

        self._documents = list(documents)
        self._index = build_index(tokenized)
        self._lengths = [len(tokens) for tokens in tokenized]

        self._idf = inverse_document_frequency(tokenized)
        self._norms = [sparse_norm(vectorize_sparse(t, self._idf)) for t in tokenized]

        self._average_length = sum(self._lengths) / len(self._lengths)
        self._bm25_idf = {
            word: bm25_idf(len(documents), len(postings))
            for word, postings in self._index.items()
        }

    @property
    def document_count(self) -> int:
        """Number of documents."""
        return len(self._documents)

    @property
    def vocabulary_size(self) -> int:
        """Number of different words."""
        return len(self._index)

    def search(
        self, query: str, k: int = 3, scoring: str = "tfidf"
    ) -> list[SearchResult]:
        """Return at most k documents with a score above 0, best first."""
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("k must be an integer")
        if k < 1:
            raise ValueError("k must be at least 1")
        if scoring not in SCORINGS:
            raise ValueError(f"scoring must be one of {SCORINGS}")

        tokens = self._tokens(query)
        if scoring == "tfidf":
            scores = self._tfidf_scores(tokens)
        else:
            scores = self._bm25_scores(tokens)

        results = [
            SearchResult(self._documents[number], score, number)
            for number, score in scores.items()
            if score > 0
        ]
        # Best score first, then original order on a tie.
        results.sort(key=lambda result: (-result.score, result.index))
        return results[:k]

    def _tokens(self, text: str) -> list[str]:
        """Words of a text, stemmed if the engine was asked to."""
        tokens = tokenize(text)
        if self._stemming:
            tokens = [stem(token) for token in tokens]
        return tokens

    def _tfidf_scores(self, tokens: list[str]) -> dict[int, float]:
        """Cosine between the question and every document that shares a word."""
        query_vector = vectorize_sparse(tokens, self._idf)
        if not query_vector: 
            return {}

        dots: dict[int, float] = {}
        for word, query_weight in query_vector.items():
            idf = self._idf[word]
            for number, count in self._index[word].items():
                weight = count / self._lengths[number] * idf
                dots[number] = dots.get(number, 0.0) + query_weight * weight

        query_norm = sparse_norm(query_vector)
        return {
            number: min(1.0, dot / (query_norm * self._norms[number]))
            for number, dot in dots.items()
        }

    def _bm25_scores(self, tokens: list[str]) -> dict[int, float]:
        """BM25 score of every document that shares a word with the question."""
        scores: dict[int, float] = {}
        for word in dict.fromkeys(tokens): 
            if word not in self._index:
                continue
            idf = self._bm25_idf[word]
            for number, count in self._index[word].items():
                score = bm25_term_score(
                    count, self._lengths[number], self._average_length, idf
                )
                scores[number] = scores.get(number, 0.0) + score
        return scores
