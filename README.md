# TextSearch

A search engine for French documents, in three modes:

- **bm25**: by words (TF-IDF or BM25 with an inverted index, pure Python)
- **vector**: by meaning (sentence embeddings stored in PostgreSQL + pgvector)
- **hybrid**: both rankings merged with Reciprocal Rank Fusion (RRF)

Only the embedding model and the PostgreSQL client are libraries. Scores,
fusion and evaluation are written by hand.

## Formulas

`N` = number of documents, `df` = documents containing the word.

- TF-IDF: `tf = occurrences / words in the document`,
  `idf = ln((1 + N) / (1 + df)) + 1`, score = cosine
- BM25: `idf = ln(1 + (N - df + 0.5) / (df + 0.5))`, then for each question word
  `idf × tf × (k1 + 1) / (tf + k1 × (1 - b + b × length / average length))`,
  with `k1 = 1.2`, `b = 0.75`
- Embeddings: `paraphrase-multilingual-MiniLM-L12-v2`, 384 numbers, norm 1.
  pgvector's `<=>` is a distance, so score = `1 - distance` = cosine
- RRF: `sum of 1 / (60 + rank)` over the rankings where the document appears

"chien" and "toutou" share no word, so their TF-IDF cosine is 0. With
embeddings: cos(chien, toutou) = 0.517, cos(chien, voiture) = 0.483. Closer,
but the gap is small on single words.

**Why ranks and not scores?** A BM25 score has no limit (3 to 5 here), a cosine
stays between 0 and 1. Adding them would let BM25 decide alone. Ranks are on
the same scale for both methods. `c = 60` keeps the first rank from weighing
much more than the next ones.

## Install

Python 3.11+ and Docker.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # choose a password
docker compose up -d        # PostgreSQL + pgvector on port 5435
```

The model (470 MB) downloads on first use.

## Usage

```python
engine = SearchEngine(documents, stemming=True)
engine.search("chien", k=3, scoring="bm25")

store = VectorStore(psycopg.connect(database_url()), SentenceTransformerEmbedder())
store.create_table()
store.clear()
store.add(documents)       
HybridSearch(engine, store).search("toutou", k=3, mode="hybrid") 
```

Command line (`--mode vector` and `--mode hybrid` need the database):

```powershell
python -m src.cli examples/corpus --query "cuire au four" --stem
python -m src.cli examples/corpus --query "toutou" --mode hybrid
```

## Results

**Speed** (`examples/benchmark.py`, 10,000 documents): 43 ms per question
when comparing with every document, 0.4 ms with the inverted index.

**Quality** (`examples/evaluate.py`, 80 documents, 42 questions)

Questions and answers were written before running the vector search. A third
are about meaning ("toutou"), a third about exact words ("A380", "Douvres"), a
third mixed.

| | P@3 | MRR | MRR meaning | MRR exact | MRR mixed |
| --- | --- | --- | --- | --- | --- |
| BM25 | 0.222 | 0.567 | 0.214 | 1.000 | 0.488 |
| BM25 + stem | 0.238 | 0.627 | 0.214 | 1.000 | 0.667 |
| Vector | 0.325 | **0.824** | **0.640** | 0.933 | **0.900** |
| Hybrid | **0.357** | 0.789 | 0.606 | **1.000** | 0.762 |

P@3 is low everywhere: with only one good answer, the best P@3 is 0.33.

Vectors win:

- "transport en commun": BM25 finds nothing, vectors return the métro first.
- "animal qui vit dans l'eau": BM25 returns pasta in boiling water, vectors
  return the goldfish and the dolphins.

BM25 wins:

- "Douvres": the model doesn't know the town; the good answers come 15th and 18th.
- "plat qui mijote longtemps": BM25 finds "mijote" in the soup, vectors put it 12th.

**Conclusion.** Embeddings beat BM25 (MRR 0.824 vs 0.627), mostly on meaning
questions. BM25 stays perfect on exact words. The hybrid doesn't beat both: best
P@3 and perfect on exact words, but lower MRR than vectors alone. When BM25
returns one wrong document, it ties with the vectors' first one (1/61 each)
and can pass in front. With 42 questions, small gaps don't mean much.

## Tests

```powershell
python -m pytest -m "not slow and not integration"   # no Docker, no model
python -m pytest                                      # everything
python examples/check_pgvector.py                     # pgvector = my cosine
```

pgvector stores 32-bit floats, so scores match only to `1e-5`.

## Limits

- The model misses rare names, BM25 misses synonyms
- The stemmer only handles plurals
- No HNSW index: the vector search reads every document
