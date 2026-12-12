"""Step 1 - Load raw documents from disk."""
from pathlib import Path

from langchain_core.documents import Document

from . import config


def load_documents(data_dir: Path = config.DATA_DIR) -> list[Document]:
    """Load every .txt file in data_dir as one Document with source/title metadata."""
    docs = [
        Document(
            page_content=path.read_text(encoding="utf-8"),
            metadata={"source": path.name, "title": path.stem.replace("_", " ")},
        )
        for path in sorted(Path(data_dir).glob("*.txt"))
    ]
    if not docs:
        raise FileNotFoundError(f"No .txt files in {data_dir}. Run scripts/download_data.py first.")
    return docs
