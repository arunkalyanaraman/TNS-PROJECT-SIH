# Document Q&A Assistant Using RAG

A small, fully local Retrieval-Augmented Generation (RAG) system. It answers questions about
8 Wikipedia articles on **renewable energy** and shows which source passages each answer came from.
It uses only free, open-source tools and no paid APIs.

| Layer | Tool |
|---|---|
| Loading & chunking | Python file loader + LangChain `RecursiveCharacterTextSplitter` |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` (384-d) |
| Vector store | ChromaDB (persistent, cosine) |
| LLM | Ollama · Llama 3.2 3B (quantized) |
| App | Streamlit |

![Chat app showing an answer with its source chunks](report/app_screenshot.png)

## Architecture

```
            INGEST (offline, once)                          QUERY (per question)
data/raw/*.txt ─► loader ─► chunker ─► embedder ─► ChromaDB ◄─ retriever ◄─ embed(question)
                          (800 chars,  (MiniLM,                  │ top-k chunks
                           120 overlap) normalized)              ▼
                                                     prompt (grounded, cite sources)
                                                                 ▼
                                                     Ollama llama3.2:3b ─► answer + sources
```

| Module | Responsibility |
|---|---|
| `src/rag/config.py` | All tunable parameters in one place |
| `src/rag/loader.py` | Load `.txt` files into Documents with `source`/`title` metadata |
| `src/rag/chunker.py` | Recursive splitting into overlapping chunks with unique `chunk_id` |
| `src/rag/embedder.py` | Cached MiniLM model, normalized embeddings |
| `src/rag/vector_store.py` | Build, open and query the Chroma collection |
| `src/rag/retriever.py` | Top-k retrieval and flagging of weak matches |
| `src/rag/prompt.py` | Grounded system prompt and context formatting |
| `src/rag/llm.py` | Ollama health check and generation |
| `src/rag/pipeline.py` | `answer(question)` → answer, sources, chunks, latency |

## Setup

1. Install Python 3.10+ and [Ollama](https://ollama.com), then:
   ```bash
   ollama pull llama3.2:3b
   python -m venv .venv
   .venv\Scripts\activate          # Windows  (source .venv/bin/activate on macOS/Linux)
   pip install -r requirements.txt
   ```
2. Build the knowledge base:
   ```bash
   python scripts/download_data.py   # fetch 8 Wikipedia articles (already committed in data/raw)
   python scripts/ingest.py --rebuild
   ```
3. Chat:
   ```bash
   streamlit run app.py
   ```

## Evaluation

```bash
python scripts/evaluate.py                  # retrieval + answer metrics (needs Ollama running)
python scripts/evaluate.py --retrieval-only # Hit@k and MRR only, fast
python scripts/evaluate.py --ablation       # compare chunk sizes 400 / 800 / 1200
pytest tests/                               # unit tests
```

`eval/test_set.csv` has 15 questions: 12 single-article factual questions, 2 that need two
articles, and 1 out-of-scope question that the system should refuse. Results are written to
`eval/results.csv`. See `report/report.md` for the analysis.

## Data and licence

The article text comes from Wikipedia and is licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The articles are: Renewable energy,
Solar power, Wind power, Hydroelectricity, Geothermal energy, Bioenergy, Tidal power, Energy storage.
