"""Tests for precision@k and reciprocal rank."""

import pytest

from src.evaluation import precision_at_k, reciprocal_rank


@pytest.mark.parametrize(
    "ranked, relevant, k, expected",
    [
        ([1, 2, 3], {1, 2, 3}, 3, 1),
        ([1, 9, 3], {1, 3}, 3, 2 / 3),
        ([9, 8, 7], {1}, 3, 0),
        ([1, 9, 3], {1, 3}, 1, 1),
        ([1], {1, 2}, 3, 1 / 3),  
        ([], {1}, 3, 0),
    ],
)
def test_precision_at_k(ranked, relevant, k, expected):
    assert precision_at_k(ranked, relevant, k) == pytest.approx(expected)


@pytest.mark.parametrize(
    "ranked, relevant, expected",
    [
        ([1, 2, 3], {1}, 1),
        ([9, 1, 3], {1, 3}, 1 / 2),
        ([9, 8, 1], {1}, 1 / 3),
        ([9, 8], {1}, 0),
        ([], {1}, 0),
    ],
)
def test_reciprocal_rank(ranked, relevant, expected):
    assert reciprocal_rank(ranked, relevant) == pytest.approx(expected)


@pytest.mark.parametrize("k, error", [(0, ValueError), (1.5, TypeError), (True, TypeError)])
def test_invalid_k(k, error):
    with pytest.raises(error):
        precision_at_k([1], {1}, k)
