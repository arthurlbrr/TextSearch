# TextSearch

A small text search engine in pure Python (no NumPy, no NLP library). It ranks
French documents for a question with TF-IDF or BM25, using an inverted index.

## Formulas

`N` = number of documents, `df` = documents containing the word.

- TF-IDF: `tf = occurrences / words in the document`,
  `idf = ln((1 + N) / (1 + df)) + 1`, score = cosine of the two vectors
- BM25: `idf = ln(1 + (N - df + 0.5) / (df + 0.5))`, and for each question word
  `idf × tf × (k1 + 1) / (tf + k1 × (1 - b + b × length / average length))`,
  with `k1 = 1.2`, `b = 0.75`

BM25 stops rewarding a word after a few repetitions and penalizes long
documents.

## Install

Python 3.11+ is required.

```powershell
git clone https://github.com/arthurlbrr/textsearch.git
cd textsearch
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

```python
from src.search_engine import SearchEngine

engine = SearchEngine(["Le chat dort", "Les chiens courent"], stemming=True)
engine.search("chien", k=3, scoring="bm25")  # [SearchResult(text='Les chiens courent', ...)]
```

Search a folder of `.txt` and `.md` files:

```powershell
python -m src.cli examples/corpus --query "cuire au four" --stem
python -m src.cli examples/corpus          # interactive, empty line quits
```

## Results

**Speed** (`python examples/benchmark.py`, 10,000 generated documents):

| Method | Time per question |
| --- | --- |
| Compare with every document | 43 ms |
| Inverted index (TF-IDF) | 0.4 ms |

On 1,000 documents, the v1 method (dense vectors) takes 390 ms per question.

**Quality** (`python examples/evaluate.py`, 40 documents, 20 questions with
known answers):

| Configuration | P@3 | MRR |
| --- | --- | --- |
| TF-IDF | 0.417 | 0.875 |
| BM25 | 0.417 | 0.900 |
| TF-IDF + stemming | 0.517 | 0.900 |
| BM25 + stemming | 0.517 | 0.900 |

Stemming helps most. BM25 and TF-IDF are close on such a small set.

## Tests

```powershell
python -m pytest
```

Optional TF-IDF check against scikit-learn:

```powershell
pip install -r requirements-dev.txt
python examples/compare_with_sklearn.py
```

## Structure

- `src/`: tokenizer, TF-IDF, BM25, similarity, inverted index, stemmer,
  search engine, evaluation, command line
- `tests/`: one test file per module
- `examples/`: demo, benchmark, evaluation, scikit-learn check, sample corpus

## Limits

- Compares words, not meaning: "transport en commun" finds nothing
- The stemmer only handles plurals, and roughly
- Everything stays in memory and the index is rebuilt at each start
