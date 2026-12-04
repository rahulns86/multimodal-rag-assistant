import pytest

from rag.chunking import chunk_documents, chunk_id, embedding_text, split_text
from rag.models import Document

TEXT = " ".join(f"Sentence number {i} talks about robots and leave policy." for i in range(60))


def test_chunks_respect_size():
    chunks = split_text(TEXT, chunk_size=200, overlap=40)
    assert len(chunks) > 5
    assert all(len(c) <= 200 for c in chunks)


def test_chunks_overlap():
    chunks = split_text(TEXT, chunk_size=200, overlap=60)
    first_tail_words = chunks[0].split()[-2:]
    assert all(w in chunks[1] for w in first_tail_words)


def test_short_text_is_one_chunk():
    assert split_text("Short text.", 200, 20) == ["Short text."]
    assert split_text("   ", 200, 20) == []


def test_paragraph_boundaries_preferred():
    text = ("A" * 150) + "\n\n" + ("B" * 150)
    assert split_text(text, chunk_size=200, overlap=0) == ["A" * 150, "B" * 150]


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        split_text(TEXT, chunk_size=100, overlap=100)


def test_ids_are_deterministic():
    assert chunk_id("a.pdf", 0, "hello") == chunk_id("a.pdf", 0, "hello")
    assert chunk_id("a.pdf", 0, "hello") != chunk_id("a.pdf", 1, "hello")


def test_chunk_documents_keeps_metadata_and_header():
    docs = [Document(TEXT, "manual.pdf", "pdf", {"title": "Manual", "page": 3})]
    chunks = chunk_documents(docs, 250, 50)
    assert chunks[0].metadata["page"] == 3
    assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert embedding_text(chunks[0]).startswith("Manual (page 3)")
