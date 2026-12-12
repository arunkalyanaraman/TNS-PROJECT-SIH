"""Streamlit chat UI for the RAG Document Q&A Assistant.

Run: streamlit run app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st

from rag import config
from rag.chunker import split_documents
from rag.embedder import get_embedder
from rag.llm import is_available
from rag.loader import load_documents
from rag.pipeline import answer
from rag.vector_store import build_index, get_collection

st.set_page_config(page_title="Renewable Energy Q&A", page_icon="🔎", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model...")
def load_resources():
    get_embedder()
    return get_collection()


def render_sources(chunks: list[dict]) -> None:
    with st.expander(f"Sources ({len(chunks)} chunks)"):
        for i, c in enumerate(chunks, 1):
            flag = " · weak match" if c.get("weak") else ""
            st.markdown(f"**[{i}] {c['metadata']['title']}** — similarity {c['score']:.2f}{flag}")
            st.caption(c["text"])


# Sidebar
with st.sidebar:
    st.header("Settings")
    model = st.text_input("Ollama model", config.LLM_MODEL)
    top_k = st.slider("Chunks to retrieve (top_k)", 1, 10, config.TOP_K)
    temperature = st.slider("Temperature", 0.0, 1.0, config.TEMPERATURE, 0.05)
    if st.button("Rebuild index"):
        with st.spinner("Re-indexing documents..."):
            chunks = split_documents(load_documents())
            build_index(chunks)
            load_resources.clear()
        st.success(f"Indexed {len(chunks)} chunks")
    if st.button("Clear chat"):
        st.session_state.messages = []

    ok, msg = is_available(model)
    st.markdown("**Ollama:** " + ("🟢 ready" if ok else f"🔴 {msg}"))

collection = load_resources()
st.sidebar.caption(f"{collection.count()} chunks indexed · embeddings: all-MiniLM-L6-v2")

st.title("🔎 Renewable Energy Q&A")
st.caption("Ask questions about 8 Wikipedia articles. Answers come from a local LLM and cite their sources.")

if collection.count() == 0:
    st.warning("The index is empty. Click **Rebuild index** in the sidebar or run `python scripts/ingest.py`.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("chunks"):
            render_sources(m["chunks"])

if question := st.chat_input("e.g. How does a tidal barrage generate electricity?"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        if not ok:
            st.error(msg)
            st.stop()
        with st.spinner("Searching documents and generating an answer..."):
            result = answer(question, top_k, model, temperature, collection)
        body = f"{result['answer']}\n\n*Sources: {', '.join(result['sources'])} · {result['latency']}s*"
        st.markdown(body)
        render_sources(result["chunks"])
    st.session_state.messages.append({"role": "assistant", "content": body, "chunks": result["chunks"]})
