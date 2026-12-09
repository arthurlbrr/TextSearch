"""Compare BM25, embeddings and the hybrid search on known answers.

Needs the database (docker compose up -d) and the embedding model.
Run: python examples/evaluate.py
"""

import sys
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import psycopg

from examples.evaluation_data import CATEGORIES, CATEGORY, DOCUMENTS, QUERIES
from src.embeddings import SentenceTransformerEmbedder
from src.evaluation import precision_at_k, reciprocal_rank
from src.hybrid import CANDIDATES, HybridSearch
from src.search_engine import SearchEngine
from src.vector_store import VectorStore, database_url

K = 3
TABLE = "documents_evaluation"

CONFIGURATIONS = {
    "bm25": (False, "bm25"),
    "bm25 + stem": (True, "bm25"),
    "vector": (True, "vector"),
    "hybrid": (True, "hybrid"),
}


def mean(scores: dict[str, float], questions: list[str]) -> float:
    """Average score over some questions."""
    return fmean(scores[question] for question in questions)


def main() -> None:
    """Print P@3 and MRR per configuration, in total and per category."""
    print("Loading the model...")
    embedder = SentenceTransformerEmbedder()

    with psycopg.connect(database_url(), connect_timeout=3) as connection:
        store = VectorStore(connection, embedder, table=TABLE)
        store.drop_table()
        store.create_table()
        store.add(DOCUMENTS)
        searches = {
            stemming: HybridSearch(SearchEngine(DOCUMENTS, stemming=stemming), store)
            for stemming in (False, True)
        }

        ranks: dict[str, dict[str, float]] = {}
        precisions: dict[str, dict[str, float]] = {}
        for name, (stemming, mode) in CONFIGURATIONS.items():
            ranks[name], precisions[name] = {}, {}
            for query, relevant in QUERIES.items():
                results = searches[stemming].search(query, k=CANDIDATES, mode=mode)
                ranked = [result.index for result in results]
                ranks[name][query] = reciprocal_rank(ranked, relevant)
                precisions[name][query] = precision_at_k(ranked, relevant, K)
        store.drop_table()

    groups = {"total": list(QUERIES)}
    for category in CATEGORIES:
        groups[category] = [q for q in QUERIES if CATEGORY[q] == category]

    print(f"\n{len(DOCUMENTS)} documents, {len(QUERIES)} questions")
    for group, questions in groups.items():
        print(f"\n{group} ({len(questions)} questions)")
        print(f"{'configuration':<16}{'P@' + str(K):>8}{'MRR':>8}")
        for name in CONFIGURATIONS:
            print(
                f"{name:<16}{mean(precisions[name], questions):>8.3f}"
                f"{mean(ranks[name], questions):>8.3f}"
            )

    print("\nReciprocal rank per question (1 = good answer first, 0 = not found)\n")
    print(f"{'question':<44}{'category':<11}" + "".join(f"{n:>13}" for n in CONFIGURATIONS))
    for query in QUERIES:
        print(
            f"{query:<44}{CATEGORY[query]:<11}"
            + "".join(f"{ranks[name][query]:>13.2f}" for name in CONFIGURATIONS)
        )


if __name__ == "__main__":
    main()
