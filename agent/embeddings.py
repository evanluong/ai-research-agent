"""Turn text into embeddings: lists of 384 numbers that capture meaning."""
from functools import lru_cache

from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"  # small, fast, outputs 384 numbers per text


@lru_cache(maxsize=1)
def _get_model() -> SentenceTransformer:
    """Load the model once and reuse it (loading takes a few seconds)."""
    return SentenceTransformer(MODEL_NAME)


def embed(texts: list[str]) -> list[list[float]]:
    """Convert a list of texts into a list of 384-number vectors."""
    # normalize_embeddings=True scales each vector to length 1, so comparing
    # two vectors is just a dot product (= cosine similarity).
    vectors = _get_model().encode(texts, normalize_embeddings=True)
    return vectors.tolist()
