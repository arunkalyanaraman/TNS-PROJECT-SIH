"""Step 7 - End-to-end: question -> retrieve -> prompt -> generate -> answer + sources."""
import time

from . import config
from .llm import generate
from .prompt import NO_ANSWER, SYSTEM_PROMPT, build_prompt
from .retriever import retrieve


def answer(
    question: str,
    k: int = config.TOP_K,
    model: str = config.LLM_MODEL,
    temperature: float = config.TEMPERATURE,
    collection=None,
) -> dict:
    start = time.perf_counter()
    chunks = retrieve(question, k, collection)
    if all(c["weak"] for c in chunks):
        text = NO_ANSWER  # nothing relevant enough: don't let the LLM guess
    else:
        text = generate(build_prompt(question, chunks), SYSTEM_PROMPT, model, temperature)
    sources = list(dict.fromkeys(c["metadata"]["title"] for c in chunks))
    return {
        "answer": text,
        "sources": sources,
        "chunks": chunks,
        "latency": round(time.perf_counter() - start, 2),
    }
