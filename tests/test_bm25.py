"""Tests for BM25, with values computed by hand."""

import math

import pytest

from src.bm25 import bm25_idf, bm25_term_score


def test_idf_of_a_word_in_one_document_out_of_three():
    assert bm25_idf(3, 1) == pytest.approx(math.log(8 / 3))


def test_idf_is_positive_even_for_a_word_everywhere():
    assert bm25_idf(3, 3) > 0


def test_rare_word_weighs_more():
    assert bm25_idf(100, 1) > bm25_idf(100, 50)


def test_term_score_of_specification_example():
    length_factor = 1 - 0.75 + 0.75 * 2 / (7 / 3)
    expected = math.log(8 / 3) * 1 * 2.2 / (1 + 1.2 * length_factor)
    score = bm25_term_score(1, 2, 7 / 3, math.log(8 / 3))
    assert score == pytest.approx(expected)
    assert score == pytest.approx(1.042, abs=1e-3)


def test_repeating_a_word_helps_less_and_less():
    scores = [bm25_term_score(count, 10, 10, 1.0) for count in (1, 2, 3)]
    assert scores[1] - scores[0] > scores[2] - scores[1] > 0
    assert bm25_term_score(1000, 10, 10, 1.0) < 1.0 * (1.2 + 1)  


def test_long_documents_are_penalized():
    assert bm25_term_score(1, 5, 10, 1.0) > bm25_term_score(1, 20, 10, 1.0)


def test_b_zero_ignores_length():
    short = bm25_term_score(1, 5, 10, 1.0, b=0)
    long = bm25_term_score(1, 20, 10, 1.0, b=0)
    assert short == pytest.approx(long)
