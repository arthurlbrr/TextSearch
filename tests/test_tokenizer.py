"""Tests for the tokenizer."""

import pytest

from src.tokenizer import STOP_WORDS, tokenize


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Le chat, l'été !", ["chat", "ete"]),
        ("Ma sœur a 2 chiens.", ["soeur", "2", "chiens"]),
        ("", []),
        ("le la les", []),
    ],
)
def test_examples_from_specification(text, expected):
    assert tokenize(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("CHAT Chien", ["chat", "chien"]), 
        ("élève à Noël, ça", ["eleve", "noel", "ca"]),  
        ("ŒUF et CÆCUM", ["oeuf", "caecum"]), 
        ("chat...chien?!(rat)", ["chat", "chien", "rat"]), 
        ("mon_fichier", ["fichier"]),  
        ("a380 en 2026", ["a380", "2026"]), 
        ("chat chat", ["chat", "chat"]), 
        ("À côté DES Élèves", ["cote", "eleves"]), 
    ],
)
def test_cleanup(text, expected):
    assert tokenize(text) == expected


def test_stop_words_have_no_accents_and_are_removed():
    assert all(word.isascii() for word in STOP_WORDS)
    assert tokenize(" ".join(STOP_WORDS)) == []


@pytest.mark.parametrize("value", [None, 42, ["chat"], b"chat"])
def test_not_a_string(value):
    with pytest.raises(TypeError):
        tokenize(value)
