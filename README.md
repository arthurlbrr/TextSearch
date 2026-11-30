# TextSearch

A small text search engine in pure Python. It turns French documents and a
question into TF-IDF vectors and returns the closest documents.

## Formulas

- `tf = occurrences of the word / words in the document`
- `idf = ln((1 + N) / (1 + df)) + 1`, where `N` is the number of documents and
  `df` the number of documents with the word
- `weight = tf × idf`
- `cos(a, b) = (a · b) / (‖a‖ × ‖b‖)`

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

engine = SearchEngine(["Le chat dort", "Le chien court", "La voiture roule vite"])
for result in engine.search("chat", k=3):
    print(f"{result.score:.3f} {result.text}") 
```

Interactive demo (an empty line quits):

```powershell
python examples/demo.py
```

## Tests

```powershell
python -m pytest
```

Optional score check against scikit-learn:

```powershell
pip install -r requirements-dev.txt
python examples/compare_with_sklearn.py
```

## Structure

- `src/`: tokenizer, TF-IDF, cosine similarity, search engine
- `tests/`: one test file per module
- `examples/`: demo and scikit-learn check

## Limits

- Compares words, not meaning
- No stemming: "chien" and "chiens" are different words
- Checks every document, so it is slow on large collections
