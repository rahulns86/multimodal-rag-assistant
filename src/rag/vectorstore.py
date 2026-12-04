"""Qdrant vector database wrapper.

Stores each chunk as a point: {id, vector, payload(text + metadata)}.
Qdrant runs three ways with the same code:
  * embedded on disk (default, no Docker) * in memory (tests) * as a server (Docker/K8s/cloud)
"""

from qdrant_client import QdrantClient, models

from rag.config import Settings
from rag.models import Chunk, RetrievedChunk


def _client(settings: Settings) -> QdrantClient:
    if settings.qdrant_url == ":memory:":
        return QdrantClient(":memory:")
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=30)
    return QdrantClient(path=settings.qdrant_path)


def _payload(chunk: Chunk) -> dict:
    return {"text": chunk.text, "source": chunk.source, "source_type": chunk.source_type, **chunk.metadata}


def payload_to_chunk(point_id, payload: dict) -> Chunk:
    meta = {k: v for k, v in payload.items() if k not in {"text", "source", "source_type"}}
    return Chunk(
        id=str(point_id),
        text=payload.get("text", ""),
        source=payload.get("source", ""),
        source_type=payload.get("source_type", ""),
        metadata=meta,
    )


def _type_filter(source_types: list[str] | None) -> models.Filter | None:
    if not source_types:
        return None
    return models.Filter(must=[models.FieldCondition(key="source_type", match=models.MatchAny(any=source_types))])


class QdrantStore:
    def __init__(self, settings: Settings, dim: int, client: QdrantClient | None = None):
        self.collection = settings.collection
        self.client = client or _client(settings)
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            )
            for field in ("source", "source_type"):
                if settings.qdrant_url and settings.qdrant_url != ":memory:":
                    # payload indexes speed up filters on a Qdrant server (embedded mode ignores them)
                    self.client.create_payload_index(self.collection, field, models.PayloadSchemaType.KEYWORD)

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        points = [
            models.PointStruct(id=c.id, vector=v, payload=_payload(c)) for c, v in zip(chunks, vectors, strict=True)
        ]
        for i in range(0, len(points), 256):
            self.client.upsert(self.collection, points=points[i : i + 256], wait=True)

    def delete_source(self, source: str) -> None:
        """Remove every chunk of one file/URL, so re-ingesting an edited file replaces it."""
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))])
            ),
            wait=True,
        )

    def search(self, vector: list[float], limit: int, source_types: list[str] | None = None) -> list[RetrievedChunk]:
        result = self.client.query_points(
            self.collection,
            query=vector,
            limit=limit,
            query_filter=_type_filter(source_types),
            with_payload=True,
        )
        return [RetrievedChunk(payload_to_chunk(p.id, p.payload or {}), float(p.score)) for p in result.points]

    def all_chunks(self) -> list[Chunk]:
        chunks: list[Chunk] = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection, limit=512, offset=offset, with_payload=True, with_vectors=False
            )
            chunks.extend(payload_to_chunk(p.id, p.payload or {}) for p in points)
            if offset is None:
                return chunks

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    def list_sources(self) -> list[dict]:
        summary: dict[str, dict] = {}
        for c in self.all_chunks():
            kind = "pdf" if c.source_type == "pdf-image" else c.source_type
            item = summary.setdefault(c.source, {"source": c.source, "source_type": kind, "chunks": 0})
            item["chunks"] += 1
        return sorted(summary.values(), key=lambda s: s["source"])
