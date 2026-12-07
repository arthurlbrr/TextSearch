"""Tests for the pgvector store.

Validation tests run without a database. The others are marked
`integration` and skipped automatically when PostgreSQL is not reachable.
"""

import math

import pytest

from src.vector_store import DIMENSIONS, VectorStore, database_url

KEYWORDS = ("chat", "chien", "voiture")


class FakeEmbedder:
    """One axis per keyword: 'chat' -> (1, 0, 0, ...), normalized."""

    def __init__(self):
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        vectors = []
        for text in texts:
            vector = [0.0] * DIMENSIONS
            for axis, keyword in enumerate(KEYWORDS):
                if keyword in text:
                    vector[axis] = 1.0
            norm = math.sqrt(sum(x * x for x in vector)) or 1.0
            vectors.append([x / norm for x in vector])
        return vectors


DOCUMENTS = [
    "le chat dort",          # 0: (1, 0, 0)
    "le chien aboie",        # 1: (0, 1, 0)
    "la voiture roule",      # 2: (0, 0, 1)
    "le chat et le chien",   # 3: (1, 1, 0) / sqrt(2)
]


# --- Without a database -----------------------------------------------------

@pytest.mark.parametrize("k, error", [(0, ValueError), (1.5, TypeError), (True, TypeError)])
def test_invalid_k(k, error):
    store = VectorStore(None, FakeEmbedder())
    with pytest.raises(error):
        store.search("chat", k=k)


def test_query_must_be_str():
    with pytest.raises(TypeError):
        VectorStore(None, FakeEmbedder()).search(3)


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_query_returns_nothing_without_embedding(query):
    embedder = FakeEmbedder()
    assert VectorStore(None, embedder).search(query) == []
    assert embedder.calls == 0


def test_add_rejects_invalid_documents():
    with pytest.raises(TypeError):
        VectorStore(None, FakeEmbedder()).add(["chat", 3])


def test_add_rejects_wrong_dimension():
    class ShortEmbedder:
        def encode(self, texts):
            return [[1.0, 0.0] for _ in texts]

    with pytest.raises(ValueError):
        VectorStore(None, ShortEmbedder()).add(["chat"])


def test_database_url_from_file(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    env = tmp_path / ".env"
    env.write_text("POSTGRES_PASSWORD=x\nDATABASE_URL=postgresql://u:p@h:1/db\n")
    assert database_url(env) == "postgresql://u:p@h:1/db"


def test_database_url_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(RuntimeError):
        database_url(tmp_path / "absent.env")


# --- With the database ------------------------------------------------------

@pytest.fixture(scope="module")
def connection():
    psycopg = pytest.importorskip("psycopg")
    try:
        conn = psycopg.connect(database_url(), connect_timeout=3)
    except (RuntimeError, psycopg.OperationalError) as error:
        pytest.skip(f"database not reachable: {type(error).__name__}")
    yield conn
    conn.close()


@pytest.fixture
def store(connection):
    store = VectorStore(connection, FakeEmbedder(), table="documents_test")
    store.drop_table()
    store.create_table()
    store.add(DOCUMENTS)
    yield store
    store.drop_table()


@pytest.mark.integration
def test_ids_follow_document_order(store):
    assert store.count() == 4
    results = store.search("voiture", k=1)
    assert [(r.index, r.text) for r in results] == [(2, "la voiture roule")]


@pytest.mark.integration
def test_search_scores_are_one_minus_distance(store):
    results = store.search("chat", k=4)
    assert [r.index for r in results] == [0, 3, 1, 2]
    expected = [1.0, 1 / math.sqrt(2), 0.0, 0.0]
    for result, score in zip(results, expected):
        assert result.score == pytest.approx(score, abs=1e-6)


@pytest.mark.integration
def test_search_respects_k(store):
    assert len(store.search("chien", k=2)) == 2
    assert len(store.search("chien", k=10)) == 4


@pytest.mark.integration
def test_add_continues_ids(store):
    store.add(["un autre chat"])
    assert store.count() == 5
    ids = sorted(r.index for r in store.search("chat", k=5))
    assert ids == [0, 1, 2, 3, 4]


@pytest.mark.integration
def test_clear(store):
    store.clear()
    assert store.count() == 0
    assert store.search("chat") == []
