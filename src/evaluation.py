"""Measure the quality of a ranking against known good answers."""


def _check_k(k: int) -> None:
    """k must be an integer of at least 1."""
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer")
    if k < 1:
        raise ValueError("k must be at least 1")


def precision_at_k(ranked: list[int], relevant: set[int], k: int) -> float:
    """Share of the first k results that are relevant.

    Missing results count as wrong: 1 good answer out of 2 results gives 1/3
    for k = 3.
    """
    _check_k(k)
    return sum(1 for item in ranked[:k] if item in relevant) / k


def reciprocal_rank(ranked: list[int], relevant: set[int]) -> float:
    """1 / rank of the first relevant result, or 0 if there is none."""
    for rank, item in enumerate(ranked, start=1):
        if item in relevant:
            return 1 / rank
    return 0.0
