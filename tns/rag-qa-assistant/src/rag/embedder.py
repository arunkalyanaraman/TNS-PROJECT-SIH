"""Step 3 - Turn text into dense vectors."""
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from . import config


@lru_cache(maxsize=1)
def get_embedder(model_name: str = config.EMBED_MODEL) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def embed(texts: list[str]) -> list[list[float]]:
    """Return L2-normalised embeddings (cosine similarity == dot product)."""
    vectors = get_embedder().encode(
        texts, normalize_embeddings=True, batch_size=64, show_progress_bar=len(texts) > 100
    )
    return vectors.tolist()
