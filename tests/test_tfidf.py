"""Tests for TF-IDF, with values computed by hand."""

import math

import pytest

from src.tfidf import (
    build_vocabulary,
    inverse_document_frequency,
    term_frequency,
    vectorize,
    vectorize_sparse,
)

DOCUMENTS = [["chat", "dort"], ["chien", "court"], ["voiture", "roule", "vite"]]
VOCABULARY = ["chat", "chien", "court", "dort", "roule", "vite", "voiture"]
RARE_IDF = math.log(4 / 2) + 1 


def test_term_frequency():
    tf = term_frequency(["chat", "chat", "chien", "dort"])
    assert tf == pytest.approx({"chat": 0.5, "chien": 0.25, "dort": 0.25})


def test_term_frequency_of_nothing():
    assert term_frequency([]) == {}


def test_vocabulary_is_sorted_without_duplicates():
    assert build_vocabulary([["b", "a", "b"], ["c", "a"]]) == ["a", "b", "c"]


def test_vocabulary_of_example():
    assert build_vocabulary(DOCUMENTS) == VOCABULARY


def test_idf_of_example():
    idf = inverse_document_frequency(DOCUMENTS)
    assert idf == pytest.approx({word: RARE_IDF for word in VOCABULARY})
    assert RARE_IDF == pytest.approx(1.693, abs=1e-3)


def test_idf_gives_more_weight_to_rare_words():
    idf = inverse_document_frequency([["a", "b"], ["a"], ["a"]])
    assert idf["a"] == pytest.approx(1) 
    assert idf["b"] == pytest.approx(RARE_IDF)


def test_idf_counts_a_word_once_per_document():
    idf = inverse_document_frequency([["a", "a", "a"], ["b"], ["b"]])
    assert idf["a"] == pytest.approx(RARE_IDF)


def test_vector_of_first_document():
    idf = inverse_document_frequency(DOCUMENTS)
    vector = vectorize(DOCUMENTS[0], VOCABULARY, idf)
    weight = 0.5 * RARE_IDF
    assert vector == pytest.approx([weight, 0, 0, weight, 0, 0, 0])
    assert weight == pytest.approx(0.847, abs=1e-3)


def test_unknown_words_are_ignored_but_count_in_the_length():
    idf = inverse_document_frequency(DOCUMENTS)
    vector = vectorize(["chat", "licorne"], VOCABULARY, idf)
    assert vector == pytest.approx([0.5 * RARE_IDF, 0, 0, 0, 0, 0, 0])


def test_no_words_gives_a_zero_vector():
    idf = inverse_document_frequency(DOCUMENTS)
    assert vectorize([], VOCABULARY, idf) == [0.0] * len(VOCABULARY)


def test_sparse_vector_keeps_only_non_zero_weights():
    idf = inverse_document_frequency(DOCUMENTS)
    assert vectorize_sparse(DOCUMENTS[0], idf) == pytest.approx(
        {"chat": 0.5 * RARE_IDF, "dort": 0.5 * RARE_IDF}
    )


def test_sparse_vector_ignores_unknown_words():
    idf = inverse_document_frequency(DOCUMENTS)
    assert vectorize_sparse(["chat", "licorne"], idf) == pytest.approx({"chat": 0.5 * RARE_IDF})
    assert vectorize_sparse(["licorne"], idf) == {}
    assert vectorize_sparse([], idf) == {}
