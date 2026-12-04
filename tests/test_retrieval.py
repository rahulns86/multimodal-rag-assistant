from rag.models import Chunk, RetrievedChunk
from rag.retriever import reciprocal_rank_fusion
from rag.sparse import SparseIndex, tokenize


def _rc(cid: str, score: float = 1.0) -> RetrievedChunk:
    return RetrievedChunk(Chunk(cid, f"text {cid}", "s", "text"), score)


def test_rrf_rewards_items_in_both_lists():
    dense = [_rc("a"), _rc("b"), _rc("c")]
    sparse = [_rc("c"), _rc("d"), _rc("a")]
    fused = [r.chunk.id for r in reciprocal_rank_fusion([dense, sparse])]
    assert fused[:2] == ["a", "c"]  # present in both lists
    assert set(fused) == {"a", "b", "c", "d"}


def test_tokenizer_keeps_codes():
    assert "e-17" in tokenize("What does error E-17 mean?")
    assert "r2-x400" in tokenize("model R2-X400")
    assert "what" not in tokenize("What is it?")


def test_bm25_finds_exact_code():
    idx = SparseIndex()
    idx.rebuild(
        [
            Chunk("1", "E-17 main brush jammed, remove the brush guard", "manual.pdf", "pdf"),
            Chunk("2", "Annual leave is 22 working days", "hr.md", "text"),
        ]
    )
    results = idx.search("error E-17", limit=5)
    assert results[0].chunk.id == "1"
    assert idx.search("error E-17", limit=5, source_types=["text"]) == []


def test_hybrid_retrieval_on_sample_data(loaded_pipeline):
    chunks, _ = loaded_pipeline.retrieve("How many days of annual leave do employees get?")
    assert chunks[0].chunk.source == "hr_leave_policy.md"

    chunks, _ = loaded_pipeline.retrieve("How do I fix error E-17?", source_types=["pdf"])
    assert all(c.chunk.source_type == "pdf" for c in chunks)
    assert any("E-17" in c.chunk.text for c in chunks)
