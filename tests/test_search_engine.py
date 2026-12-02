"""Tests for the search engine."""

import pytest

from examples.demo import DOCUMENTS as DEMO_DOCUMENTS
from src.search_engine import SearchEngine, SearchResult
from src.similarity import cosine_similarity
from src.tfidf import build_vocabulary, inverse_document_frequency, vectorize
from src.tokenizer import tokenize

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


def test_result_gives_the_document_position(engine):
    assert engine.search("voiture")[0].index == 2


@pytest.mark.parametrize(
    "query", ["chat", "le chien court dans le jardin", "four four pain", "gare train"]
)
def test_index_gives_the_same_scores_as_comparing_every_document(query):
    """The v2 engine must match the v1 method: dense vectors, every document."""
    tokenized = [tokenize(document) for document in DEMO_DOCUMENTS]
    vocabulary = build_vocabulary(tokenized)
    idf = inverse_document_frequency(tokenized)
    query_vector = vectorize(tokenize(query), vocabulary, idf)
    expected = {
        number: cosine_similarity(query_vector, vectorize(tokens, vocabulary, idf))
        for number, tokens in enumerate(tokenized)
    }

    results = SearchEngine(DEMO_DOCUMENTS).search(query, k=len(DEMO_DOCUMENTS))
    assert results
    assert {r.index: r.score for r in results} == pytest.approx(
        {number: score for number, score in expected.items() if score > 0}
    )


def test_bm25_example(engine):
    results = engine.search("chat", scoring="bm25")
    assert texts(results) == ["Le chat dort"]
    assert results[0].score == pytest.approx(1.042, abs=1e-3)


def test_bm25_prefers_the_shorter_document():
    engine = SearchEngine(["chat noir blanc gris roux", "chat noir"])
    assert texts(engine.search("chat", scoring="bm25")) == ["chat noir", "chat noir blanc gris roux"]


def test_bm25_ties_keep_the_original_order():
    engine = SearchEngine(["chat noir", "chien", "chat blanc"])
    assert texts(engine.search("chat", scoring="bm25")) == ["chat noir", "chat blanc"]


def test_bm25_counts_a_repeated_query_word_once(engine):
    once = engine.search("chat", scoring="bm25")[0].score
    assert engine.search("chat chat", scoring="bm25")[0].score == pytest.approx(once)


@pytest.mark.parametrize("scoring", ["tfidf", "bm25"])
@pytest.mark.parametrize("query", ["", "licorne", "le la"])
def test_unknown_query_gives_nothing_with_both_scorings(engine, query, scoring):
    assert engine.search(query, scoring=scoring) == []


@pytest.mark.parametrize("scoring", ["TFIDF", "cosine", None])
def test_invalid_scoring(engine, scoring):
    with pytest.raises(ValueError):
        engine.search("chat", scoring=scoring)


def test_stemming_matches_singular_and_plural():
    documents = ["Les chiens courent", "Les chevaux galopent"]
    assert SearchEngine(documents).search("chien") == []
    stemmed = SearchEngine(documents, stemming=True)
    assert texts(stemmed.search("chien")) == ["Les chiens courent"]
    assert texts(stemmed.search("cheval")) == ["Les chevaux galopent"]


def test_stemming_reduces_the_vocabulary():
    documents = ["chien", "chiens", "chat"]
    assert SearchEngine(documents).vocabulary_size == 3
    assert SearchEngine(documents, stemming=True).vocabulary_size == 2


@pytest.mark.parametrize("stemming", [1, "yes", None])
def test_invalid_stemming(stemming):
    with pytest.raises(TypeError):
        SearchEngine(["chat"], stemming=stemming)
