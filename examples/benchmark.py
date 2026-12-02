"""Measure the speed gain of the inverted index.

Run: python examples/benchmark.py

Three ways to answer a question with TF-IDF:
- dense scan (v1): one full vector per document, compared with every document;
- sparse scan: only non-zero weights, but still every document;
- inverted index (v2): only the documents that share a word with the question.
"""

import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.search_engine import SearchEngine
from src.similarity import cosine_similarity, sparse_cosine_similarity
from src.tfidf import (
    build_vocabulary,
    inverse_document_frequency,
    vectorize,
    vectorize_sparse,
)
from src.tokenizer import tokenize

SIZES = (1_000, 10_000)
DENSE_MAX_SIZE = 1_000  
VOCABULARY_SIZE = 2_000
QUERY_COUNT = 50
SYLLABLES = "ba be bi bo da de di do fa fi fo ka ki ko ma mi mo pa pi po ra ri ro sa si so ta ti to va vi vo".split()


def make_vocabulary(rng: random.Random) -> list[str]:
    """Made-up 3-syllable words, e.g. "kafimo"."""
    words: set[str] = set()
    while len(words) < VOCABULARY_SIZE:
        words.add("".join(rng.choices(SYLLABLES, k=3)))
    return sorted(words)


def make_documents(rng: random.Random, vocabulary: list[str], count: int) -> list[str]:
    """Documents of 10 to 40 words. Word frequencies follow Zipf's law, like
    real text: the word of rank r appears about 1/r as often as the first."""
    weights = [1 / rank for rank in range(1, len(vocabulary) + 1)]
    return [
        " ".join(rng.choices(vocabulary, weights=weights, k=rng.randint(10, 40)))
        for _ in range(count)
    ]


def top(scores: dict[int, float], k: int = 3) -> list[int]:
    """Numbers of the k best documents."""
    ranked = sorted((n for n in scores if scores[n] > 0), key=lambda n: (-scores[n], n))
    return ranked[:k]


def timed(function, *args):
    """Return (result, seconds)."""
    start = time.perf_counter()
    result = function(*args)
    return result, time.perf_counter() - start


def dense_scan(documents: list[str], queries: list[str]) -> tuple[list, float, float]:
    """v1 method. Returns (top 3 per query, build time, time per query)."""
    def build():
        tokenized = [tokenize(d) for d in documents]
        vocabulary = build_vocabulary(tokenized)
        idf = inverse_document_frequency(tokenized)
        return vocabulary, idf, [vectorize(t, vocabulary, idf) for t in tokenized]

    (vocabulary, idf, vectors), build_time = timed(build)

    def run():
        tops = []
        for query in queries:
            q = vectorize(tokenize(query), vocabulary, idf)
            if not any(q):  # no known word
                tops.append([])
                continue
            tops.append(top({n: cosine_similarity(q, v) for n, v in enumerate(vectors)}))
        return tops

    tops, run_time = timed(run)
    return tops, build_time, run_time / len(queries)


def sparse_scan(documents: list[str], queries: list[str]) -> tuple[list, float, float]:
    """Sparse vectors, every document."""
    def build():
        tokenized = [tokenize(d) for d in documents]
        idf = inverse_document_frequency(tokenized)
        return idf, [vectorize_sparse(t, idf) for t in tokenized]

    (idf, vectors), build_time = timed(build)

    def run():
        tops = []
        for query in queries:
            q = vectorize_sparse(tokenize(query), idf)
            if not q: 
                tops.append([])
                continue
            tops.append(
                top({n: sparse_cosine_similarity(q, v) for n, v in enumerate(vectors)})
            )
        return tops

    tops, run_time = timed(run)
    return tops, build_time, run_time / len(queries)


def indexed(documents: list[str], queries: list[str], scoring: str) -> tuple[list, float, float]:
    """The v2 engine."""
    engine, build_time = timed(SearchEngine, documents)

    def run():
        return [[r.index for r in engine.search(q, scoring=scoring)] for q in queries]

    tops, run_time = timed(run)
    return tops, build_time, run_time / len(queries)


def main() -> None:
    """Compare the methods on growing collections."""
    rng = random.Random(42)
    vocabulary = make_vocabulary(rng)
    queries = [" ".join(rng.sample(vocabulary, rng.randint(1, 3))) for _ in range(QUERY_COUNT)]

    print(f"{QUERY_COUNT} questions, vocabulary of {VOCABULARY_SIZE} words")
    print("speed-up = compared with the first method of the same size\n")
    print(f"{'documents':>9}  {'method':<22}{'build':>9}{'per question':>15}{'speed-up':>10}")
    for size in SIZES:
        documents = make_documents(rng, vocabulary, size)
        rows = []
        if size <= DENSE_MAX_SIZE:
            rows.append(("dense scan (v1)", *dense_scan(documents, queries)))
        rows.append(("sparse scan", *sparse_scan(documents, queries)))
        rows.append(("inverted index tf-idf", *indexed(documents, queries, "tfidf")))
        rows.append(("inverted index bm25", *indexed(documents, queries, "bm25")))

        reference_tops, _, slowest = rows[0][1:]
        for name, tops, build_time, per_query in rows:
            if "bm25" not in name and tops != reference_tops:
                sys.exit(f"MISMATCH: {name} does not find the same documents")
            print(
                f"{size:>9}  {name:<22}{build_time:>8.2f}s"
                f"{per_query * 1000:>12.2f} ms{slowest / per_query:>9.0f}x"
            )
        print()


if __name__ == "__main__":
    main()
