"""BM25 scoring, the ranking function used by Lucene and Elasticsearch."""

import math

K1 = 1.2 
B = 0.75  


def bm25_idf(document_count: int, document_frequency: int) -> float:
    """Weight of a word: ln(1 + (N - df + 0.5) / (df + 0.5)). Always above 0."""
    return math.log(
        1 + (document_count - document_frequency + 0.5) / (document_frequency + 0.5)
    )


def bm25_term_score(
    count: int,
    length: int,
    average_length: float,
    idf: float,
    k1: float = K1,
    b: float = B,
) -> float:
    """Score of one query word in one document."""
    length_factor = 1 - b + b * length / average_length
    return idf * count * (k1 + 1) / (count + k1 * length_factor)
