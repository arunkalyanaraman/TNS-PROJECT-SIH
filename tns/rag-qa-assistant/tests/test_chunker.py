from langchain_core.documents import Document

from rag.chunker import split_documents
from rag.prompt import build_prompt

TEXT = ("Solar panels convert sunlight into electricity. " * 60).strip()


def test_chunks_respect_size_and_keep_metadata():
    docs = [Document(page_content=TEXT, metadata={"source": "a.txt", "title": "a"})]
    chunks = split_documents(docs, chunk_size=200, chunk_overlap=40)
    assert len(chunks) > 1
    assert all(len(c.page_content) <= 200 for c in chunks)
    assert all(c.metadata["title"] == "a" for c in chunks)
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))


def test_chunks_overlap():
    docs = [Document(page_content=TEXT, metadata={"source": "a.txt", "title": "a"})]
    c0, c1 = split_documents(docs, chunk_size=200, chunk_overlap=60)[:2]
    assert c0.page_content[-30:] in c1.page_content


def test_prompt_contains_context_and_question():
    chunks = [{"text": "Wind turbines use kinetic energy.", "metadata": {"title": "Wind power"}}]
    prompt = build_prompt("How do turbines work?", chunks)
    assert "Wind turbines use kinetic energy." in prompt
    assert "(Source: Wind power)" in prompt
    assert "How do turbines work?" in prompt
