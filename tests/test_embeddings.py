"""Tests for the embeddings module."""

import math

import pytest

from src.embeddings import SentenceTransformerEmbedder, check_texts


@pytest.mark.parametrize("texts", ["chien", ("chien",), None, ["chien", 3], [None]])
def test_check_texts_rejects_invalid_input(texts):
    with pytest.raises(TypeError):
        check_texts(texts)


@pytest.mark.parametrize("texts", [[], ["chien"], ["chien", ""]])
def test_check_texts_accepts_list_of_strings(texts):
    check_texts(texts)


@pytest.fixture(scope="module")
def embedder():
    """Load the real model once for all slow tests."""
    return SentenceTransformerEmbedder()


@pytest.mark.slow
def test_real_model_returns_normalized_384_vectors(embedder):
    vectors = embedder.encode(["chien", "voiture"])
    assert len(vectors) == 2
    for vector in vectors:
        assert len(vector) == 384
        assert all(isinstance(x, float) for x in vector)
        assert math.sqrt(sum(x * x for x in vector)) == pytest.approx(1, abs=1e-5)


@pytest.mark.slow
def test_real_model_empty_list(embedder):
    assert embedder.encode([]) == []


@pytest.mark.slow
def test_real_model_rejects_invalid_input(embedder):
    with pytest.raises(TypeError):
        embedder.encode(["chien", 3])
