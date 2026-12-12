# Document Q&A Assistant Using RAG — Project Report

## 1. Problem and approach

Organisations keep knowledge in long documents, and finding a specific answer means searching
by hand. This project builds a small **Retrieval-Augmented Generation (RAG)** assistant. It
finds the passages most relevant to a question and has a local language model answer from
those passages only, citing its sources. Every component is free, open-source and runs on a
laptop, with no paid APIs.

```
INGEST (once):  .txt files → load → chunk (800/120) → embed (MiniLM) → ChromaDB
QUERY:          question → embed → top-4 chunks → grounded prompt → Llama 3.2 3B → answer + sources
```

The pipeline is split into single-purpose modules (`loader`, `chunker`, `embedder`,
`vector_store`, `retriever`, `prompt`, `llm`, `pipeline`), and all parameters are in
`config.py`. The Streamlit app and the evaluation script both call the same `answer()` function.

## 2. Dataset

Eight English Wikipedia articles on one topic, **renewable energy**: Renewable energy, Solar
power, Wind power, Hydroelectricity, Geothermal energy, Bioenergy, Tidal power and Energy
storage. The total is about 263,000 characters. Plain text was downloaded through the
MediaWiki `extracts` API, and the files are committed so results can be reproduced. Using one
topic is deliberate: the articles overlap (storage is mentioned in the wind, hydro and
renewable articles), which makes retrieval harder than with unrelated documents.

*Data note:* the general "Biomass" article was replaced by "Bioenergy". The former is about
biological material in general, is only 3.6k characters long, and says little about energy.

## 3. Chunking strategy

`RecursiveCharacterTextSplitter` tries separators in order (paragraph → line → sentence →
word), so chunks break at natural boundaries rather than mid-sentence.

* **Chunk size 800 characters (about 150–200 tokens).** `all-MiniLM-L6-v2` truncates input at
  256 word-pieces, so larger chunks would be cut off silently during embedding. 800 characters
  stays inside that limit and still holds a complete fact with its context.
* **Overlap 120 characters (15%).** A sentence that crosses a chunk boundary still appears
  whole in one of the two chunks.
* **Metadata.** Each chunk keeps `source`, `title` and a unique `chunk_id`, which the app shows as citations.

**Ablation**: retrieval only, 14 in-scope questions, overlap at 15% of the chunk size.

| Chunk size | # chunks | Hit@1 | Hit@4 | MRR@4 |
|---|---|---|---|---|
| 400  | 1091 | 0.929 | 1.000 | 0.964 |
| **800** | **562** | **0.929** | **1.000** | **0.964** |
| 1200 | 361  | 0.857 | 1.000 | 0.929 |

400 and 800 tie. 800 is chosen because it halves the index size and gives the LLM more
context in each chunk. At 1200, quality drops: chunks go past MiniLM's 256-token window, so
their tails are never embedded, and each vector blends several topics.

## 4. Model choices

| Component | Choice | Why |
|---|---|---|
| Embeddings | `all-MiniLM-L6-v2` (384-d) | Fast on CPU (562 chunks in about 8 s), small (about 90 MB), strong on semantic similarity. Larger models (e.g. `bge-base`, 768-d) would cost 3–4× the time for little gain on a corpus this small. |
| Vector store | ChromaDB, cosine, persistent | No server needed, stores documents and metadata alongside vectors, and persists to disk. FAISS is faster at millions of vectors but needs separate metadata handling. |
| LLM | Llama 3.2 3B via Ollama (Q4, 2.0 GB) | Runs on an 8 GB laptop without a GPU at about 2 s per answer and follows grounding instructions well. Mistral 7B is a drop-in alternative (change `LLM_MODEL`) but needs about twice the memory. |
| Temperature | 0.1 | Factual Q&A should be close to deterministic. |
| Top-k | 4 | Hit@4 = 1.0, and 4 × 800 characters keeps the prompt short for a 3B model. |

**Grounding.** Hallucination is controlled at two levels:
1. The system prompt tells the model to answer only from the numbered context, to cite
   sources, and to reply with a fixed "I don't know" sentence when the answer is missing.
2. A **similarity gate**: if every retrieved chunk has cosine similarity below 0.25, the
   pipeline returns the refusal without calling the LLM. Measured scores support this
   threshold: off-topic questions top out at about 0.21, while every in-scope question has a
   top chunk above 0.25.

## 5. Evaluation

**Test set** (`eval/test_set.csv`): 15 questions with reference answers written from the
article text:
* 12 single-article factual questions, covering all 8 articles
* 2 multi-document questions (wind and storage, pumped hydro across storage and hydro)
* 1 out-of-scope question (the FIFA World Cup)

**Metrics**
* *Retrieval:*
  * **Hit@k**: whether an expected article appears in the top k.
  * **MRR**: the mean of 1/rank of the first correct chunk.
* *Answers:* cosine similarity (MiniLM) between the generated and reference answers. An
  answer counts as correct if the similarity is ≥ 0.7 and the system did not refuse. For the
  out-of-scope question, a refusal counts as correct.

**Results** (Llama 3.2 3B, k = 4):

| Metric | Value |
|---|---|
| Retrieval Hit@4 | **1.000** (14/14) |
| Retrieval MRR | **0.964** |
| Answer accuracy | **1.000** (15/15) |
| Mean answer similarity (in-scope) | 0.876 (min 0.811) |
| Out-of-scope refusal | ✔ (caught by the similarity gate) |
| Mean latency (CPU) | 1.9 s per question |

**Observations and errors found**
* The only retrieval rank error is Q9 ("What is traditional biomass?"). The *Renewable energy*
  overview chunk ranked first and the Bioenergy definition ranked second, because the overview
  also discusses traditional biomass. The answer was still correct.
* Every answer reproduced the key facts (Rance 1966, Betz 16/27 ≈ 59%, Larderello 1904,
  35–44% wind capacity factor), with no invented numbers.
* Some answers add plausible detail from *other* retrieved chunks. Q11 adds that compressed
  air is charged "during periods of high renewable production". This is in the corpus but
  not in the reference answer, which is why the similarity scores are 0.81–0.83 rather than
  higher. This is grounded elaboration, not hallucination; it was checked by hand against
  `results.csv`.
* The model often cites `[1]` (the chunk number) instead of the article title. The app shows
  the article title next to each numbered chunk, so the citation can still be traced.

## 6. Limitations and future work
* The 15-question test set is small, and semantic similarity is a rough proxy. A larger set
  with human 0/1/2 grading (the `manual_score_0_2` column) or an LLM-as-judge would be
  stronger.
* Pure dense retrieval can miss exact keyword matches such as names and numbers. **Hybrid
  BM25 + vector search** with a cross-encoder **reranker** would improve precision.
* There is no conversation memory: each question is answered on its own.
* Extend the loaders to PDF and HTML, and attach section headings to chunks for finer citations.
