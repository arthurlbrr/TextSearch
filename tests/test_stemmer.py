"""Tests for the stemmer."""

import pytest

from src.stemmer import stem


@pytest.mark.parametrize(
    "word, expected",
    [
        ("chiens", "chien"),
        ("chien", "chien"),
        ("prix", "pri"),
        ("bateaux", "bateau"),
        ("chevaux", "cheval"),
        ("cheval", "cheval"),
        ("bus", "bus"),  # too short
        ("2026", "2026"),
    ],
)
def test_stem(word, expected):
    assert stem(word) == expected


@pytest.mark.parametrize(
    "singular, plural",
    [("chien", "chiens"), ("bateau", "bateaux"), ("cheval", "chevaux"), ("tapis", "tapis")],
)
def test_singular_and_plural_give_the_same_stem(singular, plural):
    assert stem(singular) == stem(plural)
