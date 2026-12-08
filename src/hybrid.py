"""Merge several rankings into one with Reciprocal Rank Fusion (RRF)."""

DEFAULT_C = 60


def reciprocal_rank_fusion(
    rankings: list[list[int]], c: int = DEFAULT_C
) -> list[tuple[int, float]]:
    """Return (document, score) pairs, best first, smallest document on ties.

    Each ranking lists document numbers from best to worst. A document earns
    1 / (c + rank) in every ranking where it appears (rank starts at 1) and
    nothing in the others. Only ranks matter, never the original scores.
    """
    if isinstance(c, bool) or not isinstance(c, int):
        raise TypeError("c must be an integer")
    if c < 0:
        raise ValueError("c must be at least 0")

    scores: dict[int, float] = {}
    for ranking in rankings:
        seen: set[int] = set()
        for rank, document in enumerate(ranking, start=1):
            if document in seen: 
                continue
            seen.add(document)
            scores[document] = scores.get(document, 0.0) + 1 / (c + rank)

    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
