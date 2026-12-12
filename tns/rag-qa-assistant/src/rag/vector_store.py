"""Step 4 - Store and search chunk embeddings in ChromaDB."""
from pathlib import Path

import chromadb
from langchain_core.documents import Document

from . import config
from .embedder import embed


def _client(path: Path = config.CHROMA_DIR) -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=str(path))


def get_collection(name: str = config.COLLECTION_NAME, path: Path = config.CHROMA_DIR):
    return _client(path).get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})


def build_index(
    chunks: list[Document], name: str = config.COLLECTION_NAME, path: Path = config.CHROMA_DIR
):
    """(Re)create the collection and add every chunk with its embedding."""
    client = _client(path)
    try:
        client.delete_collection(name)
    except Exception:
        pass
    collection = client.create_collection(name=name, metadata={"hnsw:space": "cosine"})
    texts = [c.page_content for c in chunks]
    vectors = embed(texts)
    batch = 1000
    for i in range(0, len(chunks), batch):
        collection.add(
            ids=[c.metadata["chunk_id"] for c in chunks[i : i + batch]],
            documents=texts[i : i + batch],
            embeddings=vectors[i : i + batch],
            metadatas=[c.metadata for c in chunks[i : i + batch]],
        )
    return collection


def query(collection, text: str, k: int = config.TOP_K) -> list[dict]:
    """Return top-k chunks as dicts with text, metadata and cosine similarity."""
    res = collection.query(query_embeddings=embed([text]), n_results=k)
    return [
        {"text": doc, "metadata": meta, "score": 1.0 - dist}
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]
