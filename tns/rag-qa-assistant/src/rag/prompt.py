"""Step 6a - Build a grounded prompt from retrieved chunks."""

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using ONLY the provided context. "
    "If the context does not contain the answer, reply exactly: "
    "\"I don't know based on the provided documents.\" "
    "Do not use outside knowledge. Keep answers concise (2-4 sentences) and cite the "
    "source titles in square brackets, e.g. [Solar power]."
)

NO_ANSWER = "I don't know based on the provided documents."


def build_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"[{i}] (Source: {c['metadata']['title']})\n{c['text']}" for i, c in enumerate(chunks, 1)
    )
    return f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
