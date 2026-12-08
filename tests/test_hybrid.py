"""Tests for Reciprocal Rank Fusion."""

import pytest

from src.hybrid import reciprocal_rank_fusion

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
