"""Tests for the search engine."""

import pytest

from src.search_engine import SearchEngine, SearchResult

DOCUMENTS = ["Le chat dort", "Le chien court", "La voiture roule vite"]


@pytest.fixture
def engine() -> SearchEngine:
    return SearchEngine(DOCUMENTS)


def texts(results: list[SearchResult]) -> list[str]:
    return [result.text for result in results]


def test_example_of_specification(engine):
    results = engine.search("chat")
    assert texts(results) == ["Le chat dort"]
    assert results[0].score == pytest.approx(0.707, abs=1e-3)


def test_counts(engine):
    assert engine.document_count == 3
    assert engine.vocabulary_size == 7


def test_best_score_comes_first():
    engine = SearchEngine(["chat chien rat", "chat", "chat chien"])
    results = engine.search("chat")
    assert texts(results) == ["chat", "chat chien", "chat chien rat"]
    scores = [result.score for result in results]
    assert scores == sorted(scores, reverse=True)


def test_ties_keep_the_original_order():
    engine = SearchEngine(["chat noir", "chien", "chat blanc", "chat gris"])
    results = engine.search("chat")
    assert texts(results) == ["chat noir", "chat blanc", "chat gris"]
    assert len({result.score for result in results}) == 1


@pytest.mark.parametrize("k, expected", [(1, 1), (2, 2), (3, 3), (100, 4)])
def test_k(k, expected):
    engine = SearchEngine(["chat a1", "chat a2", "chat a3", "chat a4"])
    assert len(engine.search("chat", k=k)) == expected


def test_default_k_is_three():
    engine = SearchEngine(["chat a1", "chat a2", "chat a3", "chat a4"])
    assert len(engine.search("chat")) == 3


@pytest.mark.parametrize("query", ["", "   ", "le la les", "licorne", "?!"])
def test_query_without_known_word(engine, query):
    assert engine.search(query) == []


def test_unknown_words_do_not_change_the_score(engine):
    alone = engine.search("chat")[0].score
    assert engine.search("chat licorne")[0].score == pytest.approx(alone)


def test_documents_are_copied():
    documents = ["chat", "chien"]
    engine = SearchEngine(documents)
    documents[0] = "voiture"
    assert texts(engine.search("chat")) == ["chat"]


@pytest.mark.parametrize(
    "documents, error",
    [
        ("chat", TypeError),
        (("chat",), TypeError),
        (None, TypeError),
        (["chat", 42], TypeError),
        ([None], TypeError),
        ([], ValueError),
        (["chat", ""], ValueError),
        (["le la les"], ValueError),
        (["?!"], ValueError),
    ],
)
def test_invalid_documents(documents, error):
    with pytest.raises(error):
        SearchEngine(documents)


@pytest.mark.parametrize(
    "query, k, error",
    [
        (None, 3, TypeError),
        (42, 3, TypeError),
        ("chat", 1.5, TypeError),
        ("chat", "3", TypeError),
        ("chat", True, TypeError),
        ("chat", None, TypeError),
        ("chat", 0, ValueError),
        ("chat", -1, ValueError),
    ],
)
def test_invalid_search(engine, query, k, error):
    with pytest.raises(error):
        engine.search(query, k=k)
