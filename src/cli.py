"""Search a folder of .txt and .md files from the command line.

Run: python -m src.cli FOLDER [--query TEXT] [-k 3] [--scoring bm25] [--stem]
"""

import argparse
from pathlib import Path

import psycopg

from .embeddings import SentenceTransformerEmbedder
from .hybrid import MODES, HybridSearch
from .search_engine import SCORINGS, SearchEngine, SearchResult
from .tokenizer import tokenize
from .vector_store import VectorStore, database_url

EXTENSIONS = (".txt", ".md")
SNIPPET_LENGTH = 70


def load_folder(folder: Path) -> tuple[list[Path], list[str]]:
    """Read every .txt and .md file of the folder and its subfolders.

    Files without any usable word are skipped.
    """
    paths, texts = [], []
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            text = path.read_text(encoding="utf-8", errors="replace")
            if tokenize(text):
                paths.append(path)
                texts.append(text)
    return paths, texts


def snippet(text: str) -> str:
    """First non-empty line, shortened."""
    line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    if len(line) > SNIPPET_LENGTH:
        line = line[: SNIPPET_LENGTH - 3] + "..."
    return line


def show(results: list[SearchResult], paths: list[Path], folder: Path) -> None:
    """Print rank, score, file and first line of each result."""
    if not results:
        print("No result: no word of the question is known.")
        return
    for rank, result in enumerate(results, start=1):
        print(f"{rank}. ({result.score:.2f}) {paths[result.index].relative_to(folder)}")
        print(f"   {snippet(result.text)}")


def open_hybrid(engine: SearchEngine, texts: list[str]) -> HybridSearch:
    """Fill the table with the texts and link it to the engine."""
    connection = psycopg.connect(database_url(), connect_timeout=3, autocommit=True)
    store = VectorStore(connection, SentenceTransformerEmbedder(), table="documents_cli")
    store.create_table()
    store.clear()
    store.add(texts)
    return HybridSearch(engine, store)


def main(argv: list[str] | None = None) -> int:
    """Index the folder, then answer one question or ask in a loop."""
    parser = argparse.ArgumentParser(
        prog="python -m src.cli", description="Search .txt and .md files."
    )
    parser.add_argument("folder", type=Path, help="folder to index")
    parser.add_argument("-q", "--query", help="one question, then quit")
    parser.add_argument("-k", type=int, default=3, help="number of results (default 3)")
    parser.add_argument("--scoring", choices=SCORINGS, default="bm25", help="default bm25")
    parser.add_argument("--mode", choices=MODES, default="bm25", help="default bm25")
    parser.add_argument("--stem", action="store_true", help="singular = plural")
    args = parser.parse_args(argv)

    if not args.folder.is_dir():
        parser.error(f"{args.folder} is not a folder")
    if args.k < 1:
        parser.error("k must be at least 1")
    paths, texts = load_folder(args.folder)
    if not texts:
        parser.error(f"no .txt or .md file with text in {args.folder}")

    engine = SearchEngine(texts, stemming=args.stem)
    print(f"{engine.document_count} files, {engine.vocabulary_size} words indexed.")

    hybrid = None if args.mode == "bm25" else open_hybrid(engine, texts)

    def ask(query: str) -> None:
        if hybrid is None:
            results = engine.search(query, k=args.k, scoring=args.scoring)
        else:
            results = hybrid.search(query, k=args.k, mode=args.mode)
        show(results, paths, args.folder)

    if args.query is not None:
        ask(args.query)
        return 0

    print("Empty line to quit.")
    while True:
        try:
            query = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query:
            break
        ask(query)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
