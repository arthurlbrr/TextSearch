"""Compare my scores with scikit-learn.

Run: python examples/compare_with_sklearn.py
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    sys.exit("scikit-learn is not installed. Run: pip install -r requirements-dev.txt")

from examples.demo import DOCUMENTS
from src.search_engine import SearchEngine
from src.tokenizer import tokenize

QUERIES = [
    "chat",
    "le chien court dans le jardin",
    "four four pain",
    "transport",
    "Où est la GARE ?",
    "recette de gâteau au chocolat",
    "licorne",
    "",
]
WORDS = ["chat", "chien", "train", "avion", "pain", "four", "gare", "port", "eau"]
TRIALS = 300


def check(documents: list[str], queries: list[str]) -> int:
    """Compare every score and return the number of scores compared."""
    engine = SearchEngine(documents)
    vectorizer = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False)
    matrix = vectorizer.fit_transform(documents)

    for query in queries:
        theirs = cosine_similarity(vectorizer.transform([query]), matrix)[0]
        # Documents missing from my results have a score of 0.
        ours = {r.text: r.score for r in engine.search(query, k=len(documents))}
        for text, expected in zip(documents, theirs):
            score = ours.get(text, 0.0)
            if not math.isclose(score, expected, abs_tol=1e-9):
                sys.exit(f"MISMATCH for {query!r} / {text!r}: {score} != {expected}")

    return len(documents) * len(queries)


def main() -> None:
    """Check the demo documents, then random ones."""
    count = check(DOCUMENTS, QUERIES)

    rng = random.Random(42)
    for _ in range(TRIALS):
        documents = [
            " ".join(rng.choices(WORDS, k=rng.randint(1, 8)))
            for _ in range(rng.randint(1, 10))
        ]
        queries = [
            " ".join(rng.choices(WORDS + ["licorne"], k=rng.randint(1, 4)))
            for _ in range(5)
        ]
        count += check(documents, queries)

    print(f"OK: {count} scores match scikit-learn.")


if __name__ == "__main__":
    main()
