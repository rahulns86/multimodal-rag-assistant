"""The RAG pipeline: ingestion (write path) and question answering (read path).

INGEST:  load -> chunk -> embed -> store (replace old chunks of the same source)
ANSWER:  validate -> retrieve (hybrid + rerank) -> filter unsafe chunks
         -> prompt -> LLM -> check citations -> Answer with sources
"""

import logging
import threading
import time
from collections.abc import Iterator
from pathlib import Path

from rag.chunking import chunk_documents, embedding_text
from rag.config import Settings, get_settings
from rag.embeddings import Embedder
from rag.guardrails import (
    GuardrailError,
    check_citations,
    looks_like_injection,
    redact_pii,
    validate_question,
)
from rag.llm import ChatModel
from rag.loaders import iter_files, load_file, load_web
from rag.models import Answer, Citation, Document, IngestReport, RetrievedChunk
from rag.prompts import NOT_FOUND, build_messages
from rag.reranker import Reranker
from rag.retriever import HybridRetriever
from rag.sparse import SparseIndex
from rag.vectorstore import QdrantStore

log = logging.getLogger("rag.pipeline")


class RAGPipeline:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        store: QdrantStore,
        llm: ChatModel,
        reranker: Reranker | None = None,
        captioner=None,
    ):
        self.settings = settings
        self.embedder = embedder
        self.store = store
        self.llm = llm
        self.captioner = captioner
        self.sparse = SparseIndex()
        self.retriever = HybridRetriever(settings, store, embedder, self.sparse, reranker)
        self._index_lock = threading.Lock()
        self.refresh_sparse_index()

    # ------------------------------------------------------------------ factory
    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "RAGPipeline":
        """Build the real components (downloads models on first run)."""
        from rag.embeddings import SentenceTransformerEmbedder
        from rag.llm import LLMClient
        from rag.reranker import CrossEncoderReranker

        settings = settings or get_settings()
        embedder = SentenceTransformerEmbedder(settings.embedding_model)
        store = QdrantStore(settings, embedder.dim)
        llm = LLMClient(settings)
        reranker = CrossEncoderReranker(settings.reranker_model) if settings.use_reranker else None
        captioner = llm.describe_image if settings.caption_images else None
        return cls(settings, embedder, store, llm, reranker, captioner)

    # ------------------------------------------------------------------ ingestion
    def refresh_sparse_index(self) -> None:
        with self._index_lock:
            self.sparse.rebuild(self.store.all_chunks())

    def _refresh_if_stale(self) -> None:
        # Another API replica may have ingested new data into the shared Qdrant.
        if self.store.count() != self.sparse.size:
            self.refresh_sparse_index()

    def ingest_documents(self, docs: list[Document], report: IngestReport | None = None) -> IngestReport:
        report = report or IngestReport()
        chunks = chunk_documents(docs, self.settings.chunk_size, self.settings.chunk_overlap)
        if not chunks:
            return report
        vectors = self.embedder.embed_documents([embedding_text(c) for c in chunks])
        for source in sorted({c.source for c in chunks}):
            self.store.delete_source(source)  # re-ingest = replace, never duplicate
        self.store.upsert(chunks, vectors)
        report.sources.extend(sorted({c.source for c in chunks}))
        report.documents += len(docs)
        report.chunks += len(chunks)
        self.refresh_sparse_index()
        log.info("ingested %d documents into %d chunks", len(docs), len(chunks))
        return report

    def ingest_path(self, path: str | Path) -> IngestReport:
        path = Path(path)
        files = list(iter_files(path)) if path.is_dir() else [path]
        report = IngestReport()
        docs: list[Document] = []
        for file in files:
            try:
                docs.extend(load_file(file, self.captioner, self.settings.min_image_px))
            except Exception as exc:  # one bad file must not stop the whole batch
                log.warning("skipped %s: %s", file.name, exc)
                report.skipped.append(f"{file.name}: {exc}")
        return self.ingest_documents(docs, report)

    def ingest_url(self, url: str) -> IngestReport:
        docs = load_web(
            url,
            allowlist=self.settings.web_domain_allowlist,
            timeout_s=self.settings.web_timeout_s,
            max_bytes=self.settings.web_max_bytes,
        )
        return self.ingest_documents(docs)

    def delete_source(self, source: str) -> None:
        self.store.delete_source(source)
        self.refresh_sparse_index()

    # ------------------------------------------------------------------ answering
    def retrieve(
        self, question: str, top_k: int | None = None, source_types: list[str] | None = None
    ) -> tuple[list[RetrievedChunk], list[str]]:
        self._refresh_if_stale()
        retrieved = self.retriever.retrieve(question, top_k, source_types)
        safe, warnings = [], []
        for item in retrieved:
            if looks_like_injection(item.chunk.text):
                warnings.append(f"Dropped a chunk from {item.chunk.source} that contained instruction-like text.")
                log.warning("indirect prompt injection suspected in %s", item.chunk.source)
                continue
            safe.append(item)
        return safe, warnings

    def answer(self, question: str, top_k: int | None = None, source_types: list[str] | None = None) -> Answer:
        start = time.perf_counter()
        try:
            question = validate_question(question, self.settings.max_question_chars)
        except GuardrailError as exc:
            return Answer(question or "", str(exc), [], 0, blocked=True)
        if looks_like_injection(question):
            log.warning("blocked direct prompt injection: %s", redact_pii(question)[:200])
            return Answer(
                question, "This request looks like an attempt to override my instructions.", [], 0, blocked=True
            )

        chunks, warnings = self.retrieve(question, top_k, source_types)
        if not chunks:
            return Answer(question, NOT_FOUND, [], _ms(start), warnings=warnings)

        text = self.llm.chat(build_messages(question, chunks)).strip() or NOT_FOUND
        warnings += check_citations(text, len(chunks))
        latency = _ms(start)
        log.info("answered in %d ms with %d sources", latency, len(chunks))
        return Answer(question, text, to_citations(chunks), latency, warnings=warnings)

    def stream_answer(self, question: str, top_k: int | None = None) -> tuple[list[Citation], Iterator[str]]:
        question = validate_question(question, self.settings.max_question_chars)
        if looks_like_injection(question):
            raise GuardrailError("This request looks like an attempt to override my instructions.")
        chunks, _ = self.retrieve(question, top_k)
        if not chunks:
            return [], iter([NOT_FOUND])
        return to_citations(chunks), self.llm.stream(build_messages(question, chunks))


def to_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    return [
        Citation(
            number=n,
            source=c.chunk.source,
            source_type=c.chunk.source_type,
            page=c.chunk.metadata.get("page"),
            score=round(c.score, 4),
            snippet=c.chunk.text[:300],
        )
        for n, c in enumerate(chunks, start=1)
    ]


def _ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)
