"""Compare TF-IDF and BM25, with and without stemming, on known answers.

Run: python examples/evaluate.py
"""

import sys
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples.evaluation_data import DOCUMENTS, QUERIES
from src.evaluation import precision_at_k, reciprocal_rank
from src.search_engine import SearchEngine

K = 3
CONFIGURATIONS = [
    ("tf-idf", "tfidf", False),
    ("bm25", "bm25", False),
    ("tf-idf + stem", "tfidf", True),
    ("bm25 + stem", "bm25", True),
]


def main() -> None:
    """Print P@3 and MRR for each configuration, then the details."""
    engines = {stemming: SearchEngine(DOCUMENTS, stemming=stemming) for stemming in (False, True)}

    ranks: dict[str, dict[str, float]] = {}
    precisions: dict[str, dict[str, float]] = {}
    for name, scoring, stemming in CONFIGURATIONS:
        ranks[name], precisions[name] = {}, {}
        for query, relevant in QUERIES.items():
            results = engines[stemming].search(query, k=len(DOCUMENTS), scoring=scoring)
            ranked = [result.index for result in results]
            ranks[name][query] = reciprocal_rank(ranked, relevant)
            precisions[name][query] = precision_at_k(ranked, relevant, K)

    print(f"{len(DOCUMENTS)} documents, {len(QUERIES)} questions\n")
    print(f"{'configuration':<16}{'P@' + str(K):>8}{'MRR':>8}")
    for name, _, _ in CONFIGURATIONS:
        print(
            f"{name:<16}{fmean(precisions[name].values()):>8.3f}"
            f"{fmean(ranks[name].values()):>8.3f}"
        )

    print("\nReciprocal rank per question (1 = good answer first, 0 = not found)\n")
    names = [name for name, _, _ in CONFIGURATIONS]
    print(f"{'question':<22}" + "".join(f"{name:>15}" for name in names))
    for query in QUERIES:
        print(f"{query:<22}" + "".join(f"{ranks[name][query]:>15.2f}" for name in names))


if __name__ == "__main__":
    main()
