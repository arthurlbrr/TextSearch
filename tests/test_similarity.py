"""Tests for the cosine similarity."""

import math

import pytest

from src.similarity import cosine_similarity


@pytest.mark.parametrize(
    "a, b, expected",
    [
        ([1, 2, 3], [1, 2, 3], 1),  
        ([1, 0], [0, 1], 0),  
        ([1, 0], [-1, 0], -1),  
        ([1, 2], [10, 20], 1),  
        ([1, 0], [1, 1], 1 / math.sqrt(2)),
    ],
)
def test_cosine_similarity(a, b, expected):
    assert cosine_similarity(a, b) == pytest.approx(expected, abs=1e-12)


def test_result_stays_in_range():
    assert cosine_similarity([0.1, 0.2, 0.3], [0.1, 0.2, 0.3]) <= 1


@pytest.mark.parametrize(
    "a, b, message",
    [
        ([1, 2], [1, 2, 3], "dimension mismatch"),
        ([], [], "empty"),
        ([0, 0], [1, 2], "zero vector"),
        ([1, 2], [0, 0], "zero vector"),
    ],
)
def test_invalid_vectors(a, b, message):
    with pytest.raises(ValueError, match=message):
        cosine_similarity(a, b)
