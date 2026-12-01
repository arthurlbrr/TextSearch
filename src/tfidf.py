"""Turn lists of words into TF-IDF vectors."""

import math
from collections import Counter


def term_frequency(tokens: list[str]) -> dict[str, float]:
    """Share of the text taken by each word."""
    total = len(tokens)
    return {word: count / total for word, count in Counter(tokens).items()}


def build_vocabulary(documents: list[list[str]]) -> list[str]:
    """Sorted list of all words, without duplicates."""
    return sorted({word for document in documents for word in document})


def inverse_document_frequency(documents: list[list[str]]) -> dict[str, float]:
    """Weight of each word: the rarer the word, the higher the value."""
    total = len(documents)
    document_frequency = Counter(word for document in documents for word in set(document))
    return {
        word: math.log((1 + total) / (1 + count)) + 1
        for word, count in document_frequency.items()
    }


def vectorize(
    tokens: list[str], vocabulary: list[str], idf: dict[str, float]
) -> list[float]:
    """TF-IDF vector with one value per word of the vocabulary.

    Words outside the vocabulary are ignored.
    """
    tf = term_frequency(tokens)
    return [tf.get(word, 0.0) * idf[word] for word in vocabulary]


def vectorize_sparse(tokens: list[str], idf: dict[str, float]) -> dict[str, float]:
    """Sparse TF-IDF vector: only the non-zero weights, as word -> weight.

    Words without an idf (outside the vocabulary) are ignored.
    """
    tf = term_frequency(tokens)
    return {word: value * idf[word] for word, value in tf.items() if word in idf}
