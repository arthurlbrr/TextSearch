"""Turn texts into dense vectors with a sentence-transformers model."""

from typing import Protocol

DEFAULT_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


class Embedder(Protocol):
    """Anything that turns texts into vectors (real model or fake one in tests)."""

    def encode(self, texts: list[str]) -> list[list[float]]: ...


def check_texts(texts: list[str]) -> None:
    """Raise TypeError if texts is not a list of strings."""
    if not isinstance(texts, list):
        raise TypeError("texts must be a list")
    for text in texts:
        if not isinstance(text, str):
            raise TypeError("every text must be a str")


class SentenceTransformerEmbedder:
    """Embedder backed by a local sentence-transformers model."""

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Return one normalized vector (norm 1) per text."""
        check_texts(texts)
        if not texts:
            return []
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return vectors.tolist()
