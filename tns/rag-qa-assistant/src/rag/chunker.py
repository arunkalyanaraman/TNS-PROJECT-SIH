"""Step 2 - Split documents into overlapping chunks."""
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config


def split_documents(
    docs: list[Document],
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> list[Document]:
    """Split docs on paragraph -> line -> sentence -> word boundaries.

    Each chunk keeps its parent's metadata plus a unique chunk_id.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=config.SEPARATORS,
    )
    chunks = splitter.split_documents(docs)
    counters: dict[str, int] = {}
    for chunk in chunks:
        src = chunk.metadata["source"]
        counters[src] = counters.get(src, -1) + 1
        chunk.metadata["chunk_id"] = f"{src}::{counters[src]}"
    return chunks
