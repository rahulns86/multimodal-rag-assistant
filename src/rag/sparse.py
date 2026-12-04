"""Keyword search with BM25.

Vector search is great for meaning but weak on exact tokens: product codes ("R2-X400"),
error codes ("E-17"), names and numbers. BM25 is the classic search-engine algorithm
that rewards exact word matches, weighting rare words more. Combining both = hybrid search.

This index lives in memory and is rebuilt from Qdrant when the collection changes.
That is fine up to a few hundred thousand chunks. At larger scale, use Qdrant sparse
vectors, Elasticsearch/OpenSearch, or PostgreSQL full-text search instead.
"""

import re
import threading

from rank_bm25 import BM25Okapi

from rag.models import Chunk, RetrievedChunk

_TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "of", "to", "in", "on", "for", "and", "or",
    "what", "how", "do", "does", "i", "my", "me", "can", "with", "it", "this", "that", "be", "by",
}  # fmt: skip


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class SparseIndex:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._chunks: list[Chunk] = []
        self._token_sets: list[set[str]] = []
        self._bm25: BM25Okapi | None = None

    @property
    def size(self) -> int:
        return len(self._chunks)

    def rebuild(self, chunks: list[Chunk]) -> None:
        corpus = [tokenize(f"{c.metadata.get('title', '')} {c.text}") for c in chunks]
        bm25 = BM25Okapi(corpus) if chunks else None
        with self._lock:
            self._chunks, self._bm25, self._token_sets = chunks, bm25, [set(t) for t in corpus]

    def search(self, query: str, limit: int, source_types: list[str] | None = None) -> list[RetrievedChunk]:
        with self._lock:
            bm25, chunks, token_sets = self._bm25, self._chunks, self._token_sets
        tokens = tokenize(query)
        if bm25 is None or not tokens:
            return []
        scores = bm25.get_scores(tokens)
        query_set = set(tokens)
        ranked = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
        results = []
        for i in ranked:
            if not query_set & token_sets[i]:
                continue  # no shared keyword at all -> not a keyword match
            if source_types and chunks[i].source_type not in source_types:
                continue
            results.append(RetrievedChunk(chunks[i], float(scores[i])))
            if len(results) == limit:
                break
        return results
