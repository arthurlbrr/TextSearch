"""Cosine similarity between two vectors."""

import math
from collections.abc import Mapping, Sequence


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine of the angle between a and b."""
    if len(a) != len(b):
        raise ValueError(f"dimension mismatch: {len(a)} != {len(b)}")
    if len(a) == 0:
        raise ValueError("vectors are empty")

    norm_a = math.sqrt(math.fsum(x * x for x in a))
    norm_b = math.sqrt(math.fsum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        raise ValueError("cosine similarity is undefined for a zero vector")

    dot = math.fsum(x * y for x, y in zip(a, b))
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def sparse_norm(a: Mapping[str, float]) -> float:
    """Euclidean norm of a sparse vector."""
    return math.sqrt(math.fsum(x * x for x in a.values()))


def sparse_cosine_similarity(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    """Cosine between two sparse vectors (word -> weight).

    A missing word counts as 0, so only shared words add to the dot product.
    """
    norm_a, norm_b = sparse_norm(a), sparse_norm(b)
    if norm_a == 0 or norm_b == 0:
        raise ValueError("cosine similarity is undefined for a zero vector")
    if len(a) > len(b):
        a, b = b, a 
    dot = math.fsum(x * b.get(word, 0.0) for word, x in a.items())
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))
