"""Hybrid retrieval = dense (vectors) + sparse (BM25), fused with RRF, then reranked.

Pipeline for one question:
  1. Dense search  -> top 20 by meaning
  2. Sparse search -> top 20 by keywords
  3. Reciprocal Rank Fusion merges the two ranked lists
  4. Cross-encoder reranks the merged candidates
  5. Keep the best top_k (default 5) for the LLM
"""

from rag.config import Settings
from rag.embeddings import Embedder
from rag.models import RetrievedChunk
from rag.reranker import Reranker
from rag.sparse import SparseIndex
from rag.vectorstore import QdrantStore


def reciprocal_rank_fusion(result_lists: list[list[RetrievedChunk]], k: int = 60) -> list[RetrievedChunk]:
    """score(chunk) = sum over lists of 1 / (k + rank).

    RRF only uses ranks, not raw scores, so it can merge cosine similarities (0..1)
    with BM25 scores (0..30+) without any normalisation. k=60 is the standard value.
    """
    fused: dict[str, float] = {}
    by_id: dict[str, RetrievedChunk] = {}
    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            fused[item.chunk.id] = fused.get(item.chunk.id, 0.0) + 1.0 / (k + rank)
            by_id.setdefault(item.chunk.id, item)
    ordered = sorted(fused, key=fused.get, reverse=True)
    return [RetrievedChunk(by_id[cid].chunk, fused[cid]) for cid in ordered]


class HybridRetriever:
    def __init__(
        self,
        settings: Settings,
        store: QdrantStore,
        embedder: Embedder,
        sparse: SparseIndex,
        reranker: Reranker | None = None,
    ):
        self.settings = settings
        self.store = store
        self.embedder = embedder
        self.sparse = sparse
        self.reranker = reranker

    def retrieve(
        self, query: str, top_k: int | None = None, source_types: list[str] | None = None
    ) -> list[RetrievedChunk]:
        top_k = top_k or self.settings.top_k_final
        dense = self.store.search(self.embedder.embed_query(query), self.settings.top_k_dense, source_types)
        sparse = self.sparse.search(query, self.settings.top_k_sparse, source_types)
        candidates = reciprocal_rank_fusion([dense, sparse], k=self.settings.rrf_k)
        candidates = candidates[: max(top_k * 4, 20)]
        if self.reranker and candidates:
            scores = self.reranker.score(query, [c.chunk.text for c in candidates])
            candidates = [
                RetrievedChunk(c.chunk, s)
                for c, s in sorted(zip(candidates, scores, strict=True), key=lambda x: x[1], reverse=True)
            ]
        return candidates[:top_k]
