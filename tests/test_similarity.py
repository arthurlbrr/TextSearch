"""Tests for the cosine similarity."""

import math

import pytest

from src.similarity import cosine_similarity, sparse_cosine_similarity, sparse_norm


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


def test_sparse_norm():
    assert sparse_norm({"a": 3, "b": 4}) == pytest.approx(5)
    assert sparse_norm({}) == 0


@pytest.mark.parametrize(
    "a, b, expected",
    [
        ({"chat": 1, "dort": 1}, {"chat": 1, "dort": 1}, 1),
        ({"chat": 1}, {"chien": 1}, 0),  
        ({"chat": 1}, {"chat": 1, "dort": 1}, 1 / math.sqrt(2)),
        ({"chat": 2, "noir": 1}, {"chat": 1, "noir": 0.5, "x": 0}, 1),
    ],
)
def test_sparse_cosine_similarity(a, b, expected):
    assert sparse_cosine_similarity(a, b) == pytest.approx(expected)
    assert sparse_cosine_similarity(b, a) == pytest.approx(expected)


def test_sparse_and_dense_give_the_same_cosine():
    dense_a, dense_b = [0.5, 0, 2, 0], [1, 3, 0.5, 0]
    sparse_a, sparse_b = {"w0": 0.5, "w2": 2}, {"w0": 1, "w1": 3, "w2": 0.5}
    assert sparse_cosine_similarity(sparse_a, sparse_b) == pytest.approx(
        cosine_similarity(dense_a, dense_b)
    )


@pytest.mark.parametrize("a, b", [({}, {"a": 1}), ({"a": 1}, {}), ({"a": 0}, {"a": 1})])
def test_sparse_zero_vector(a, b):
    with pytest.raises(ValueError, match="zero vector"):
        sparse_cosine_similarity(a, b)
