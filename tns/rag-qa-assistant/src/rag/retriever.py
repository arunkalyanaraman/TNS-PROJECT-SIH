"""Step 5 - Retrieve the most relevant chunks for a question."""
from . import config
from .vector_store import get_collection, query


def retrieve(question: str, k: int = config.TOP_K, collection=None) -> list[dict]:
    collection = collection or get_collection()
    if collection.count() == 0:
        raise RuntimeError("Vector store is empty. Run scripts/ingest.py first.")
    hits = query(collection, question, k)
    for h in hits:
        h["weak"] = h["score"] < config.MIN_SIMILARITY
    return hits
