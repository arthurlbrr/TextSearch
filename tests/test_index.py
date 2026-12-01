"""Tests for the inverted index."""

from src.index import build_index


def test_build_index():
    index = build_index([["chat", "dort"], ["chat", "chat", "court"], ["vite"]])
    assert index == {
        "chat": {0: 1, 1: 2},
        "dort": {0: 1},
        "court": {1: 1},
        "vite": {2: 1},
    }


def test_document_frequency_is_the_number_of_postings():
    index = build_index([["a", "a", "a"], ["a", "b"], ["b"]])
    assert len(index["a"]) == 2
    assert len(index["b"]) == 2


def test_empty_collection():
    assert build_index([]) == {}
