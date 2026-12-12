"""Central configuration: every tunable parameter lives here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw"
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION_NAME = "renewable_energy"

# Chunking: ~800 chars ≈ 150-200 tokens, fits MiniLM's 256-token window.
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

# Embeddings
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Retrieval
TOP_K = 4
MIN_SIMILARITY = 0.25  # below this, a chunk is considered a weak match

# Generation
LLM_MODEL = "llama3.2:3b"
TEMPERATURE = 0.1
