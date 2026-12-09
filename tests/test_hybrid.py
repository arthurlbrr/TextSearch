"""Tests for Reciprocal Rank Fusion."""

import pytest

from src.hybrid import CANDIDATES, HybridSearch, reciprocal_rank_fusion
from src.search_engine import SearchEngine, SearchResult

A, B, C, D = 0, 1, 2, 3


def test_example_from_the_spec():
    result = reciprocal_rank_fusion([[A, B, C], [C, A, D]])

    assert [document for document, _ in result] == [A, C, B, D]
    scores = dict(result)
    assert scores[A] == pytest.approx(1 / 61 + 1 / 62)
    assert scores[C] == pytest.approx(1 / 63 + 1 / 61)
    assert scores[B] == pytest.approx(1 / 62)
    assert scores[D] == pytest.approx(1 / 63)


def test_missing_document_earns_nothing_from_that_ranking():
    scores = dict(reciprocal_rank_fusion([[A, B], [A]]))
    assert scores[B] == pytest.approx(1 / 62)


def test_single_ranking_keeps_its_order():
    result = reciprocal_rank_fusion([[D, B, A]])
    assert [document for document, _ in result] == [D, B, A]


@pytest.mark.parametrize("rankings", [[], [[]], [[], []]])
def test_empty_rankings(rankings):
    assert reciprocal_rank_fusion(rankings) == []


def test_ties_put_the_smallest_document_first():
    result = reciprocal_rank_fusion([[B, A], [A, B]])
    assert [document for document, _ in result] == [A, B]
    assert result[0][1] == pytest.approx(result[1][1])


def test_repeated_document_counts_once_per_ranking():
    scores = dict(reciprocal_rank_fusion([[A, A, B]]))
    assert scores[A] == pytest.approx(1 / 61)
    assert scores[B] == pytest.approx(1 / 63)


def test_custom_c():
    scores = dict(reciprocal_rank_fusion([[A, B]], c=0))
    assert scores[A] == pytest.approx(1)
    assert scores[B] == pytest.approx(1 / 2)


@pytest.mark.parametrize("c, error", [(-1, ValueError), (1.5, TypeError), (True, TypeError), ("60", TypeError)])
def test_invalid_c(c, error):
    with pytest.raises(error):
        reciprocal_rank_fusion([[A]], c=c)



HYBRID_DOCUMENTS = [
    "le chat dort sur le canapé",
    "le chien aboie dans le jardin",
    "la voiture roule sur la route",
    "le chaton joue avec une pelote",
]


class FakeStore:
    """Returns a fixed ranking instead of asking pgvector."""

    def __init__(self, ranking, documents=HYBRID_DOCUMENTS):
        self.ranking = ranking
        self.documents = documents
        self.calls = []

    def count(self):
        return len(self.documents)

    def search(self, query, k=3):
        self.calls.append((query, k))
        return [
            SearchResult(self.documents[i], 1 - rank / 10, i)
            for rank, i in enumerate(self.ranking[:k])
        ]


@pytest.fixture
def engine():
    return SearchEngine(HYBRID_DOCUMENTS)


def test_bm25_mode_is_the_engine(engine):
    hybrid = HybridSearch(engine, FakeStore([2, 1, 0, 3]))
    assert hybrid.search("chat", k=2, mode="bm25") == engine.search(
        "chat", k=2, scoring="bm25"
    )


def test_vector_mode_is_the_store(engine):
    store = FakeStore([3, 0, 1, 2])
    hybrid = HybridSearch(engine, store)
    assert [r.index for r in hybrid.search("chat", k=2, mode="vector")] == [3, 0]
    assert store.calls == [("chat", 2)]


def test_hybrid_merges_both_rankings(engine):
    hybrid = HybridSearch(engine, FakeStore([3, 0, 1, 2]))
    results = hybrid.search("chat", k=3)
    assert [r.index for r in results] == [0, 3, 1]
    assert results[0].score == pytest.approx(1 / 61 + 1 / 62)
    assert results[1].score == pytest.approx(1 / 61)
    assert results[0].text == HYBRID_DOCUMENTS[0]
    assert results[2].text == HYBRID_DOCUMENTS[1]


def test_hybrid_asks_each_method_for_candidates(engine):
    store = FakeStore([0, 1, 2, 3])
    HybridSearch(engine, store).search("chat", k=3)
    assert store.calls == [("chat", CANDIDATES)]


def test_hybrid_with_k_above_candidates(engine):
    store = FakeStore([0, 1, 2, 3])
    HybridSearch(engine, store).search("chat", k=CANDIDATES + 5)
    assert store.calls == [("chat", CANDIDATES + 5)]


def test_hybrid_when_bm25_finds_nothing(engine):
    hybrid = HybridSearch(engine, FakeStore([1, 2]))
    assert [r.index for r in hybrid.search("toutou", k=3)] == [1, 2]


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_query_returns_nothing(engine, query):
    store = FakeStore([0, 1])
    assert HybridSearch(engine, store).search(query) == []
    assert store.calls == []


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"k": 0}, ValueError),
        ({"k": 1.5}, TypeError),
        ({"k": True}, TypeError),
        ({"mode": "tfidf"}, ValueError),
    ],
)
def test_invalid_arguments(engine, kwargs, error):
    with pytest.raises(error):
        HybridSearch(engine, FakeStore([0])).search("chat", **kwargs)


def test_query_must_be_str(engine):
    with pytest.raises(TypeError):
        HybridSearch(engine, FakeStore([0])).search(None)


def test_engine_and_store_must_hold_the_same_number_of_documents(engine):
    with pytest.raises(ValueError):
        HybridSearch(engine, FakeStore([0], documents=HYBRID_DOCUMENTS[:3]))
