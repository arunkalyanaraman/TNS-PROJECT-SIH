"""Build the vector index: load -> chunk -> embed -> store."""
import argparse

import _path  # noqa: F401

from rag import config
from rag.chunker import split_documents
from rag.loader import load_documents
from rag.vector_store import build_index, get_collection


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true", help="drop and rebuild the index")
    parser.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=config.CHUNK_OVERLAP)
    args = parser.parse_args()

    if not args.rebuild and get_collection().count() > 0:
        print(f"Index already has {get_collection().count()} chunks. Use --rebuild to redo it.")
        return

    docs = load_documents()
    chunks = split_documents(docs, args.chunk_size, args.chunk_overlap)
    print(f"Loaded {len(docs)} documents -> {len(chunks)} chunks")
    collection = build_index(chunks)
    print(f"Indexed {collection.count()} chunks into {config.CHROMA_DIR}")


if __name__ == "__main__":
    main()
