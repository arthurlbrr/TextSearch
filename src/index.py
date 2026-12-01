"""Inverted index: for each word, the documents that contain it."""

from collections import Counter

Index = dict[str, dict[int, int]]


def build_index(documents: list[list[str]]) -> Index:
    """Map each word to {document number: occurrences in that document}."""
    index: Index = {}
    for number, tokens in enumerate(documents):
        for word, count in Counter(tokens).items():
            index.setdefault(word, {})[number] = count
    return index
