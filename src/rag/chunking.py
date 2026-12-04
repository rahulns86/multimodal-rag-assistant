"""Split documents into overlapping chunks.

Why chunk at all?
  * Embedding models have an input limit and work best on focused passages.
  * Retrieval should return the 3-5 most relevant paragraphs, not a 50-page PDF.
Why overlap?
  * A fact that straddles a boundary still appears whole in at least one chunk.

This is a "recursive" splitter: try to split on paragraph breaks first, then lines,
then sentences, then words, so chunks end at natural boundaries whenever possible.
"""

import hashlib
import uuid

from rag.models import Chunk, Document

SEPARATORS = ("\n\n", "\n", ". ", " ", "")
_NAMESPACE = uuid.UUID("6f1c2b5e-1d8a-4b4e-9a8e-2f1f0a3c7d10")


def split_text(text: str, chunk_size: int, overlap: int, separators: tuple[str, ...] = SEPARATORS) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    sep = next((s for s in separators if s == "" or s in text), "")
    remaining = separators[separators.index(sep) + 1 :] if sep else ()
    pieces = list(text) if sep == "" else text.split(sep)

    parts: list[str] = []
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        if len(piece) > chunk_size and remaining:
            parts.extend(split_text(piece, chunk_size, overlap, remaining))
        else:
            parts.append(piece)
    return _merge(parts, sep if sep else "", chunk_size, overlap)


def _merge(parts: list[str], sep: str, size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    current = ""
    for part in parts:
        candidate = f"{current}{sep}{part}" if current else part
        if len(candidate) <= size:
            current = candidate
            continue
        if current:
            chunks.append(current)
        tail = _tail(current, overlap)
        current = f"{tail}{sep}{part}" if tail else part
        if len(current) > size:
            current = part[:size]
    if current:
        chunks.append(current)
    return chunks


def _tail(text: str, overlap: int) -> str:
    """Last `overlap` characters, trimmed to start at a word boundary."""
    if not overlap or not text:
        return ""
    tail = text[-overlap:]
    space = tail.find(" ")
    return tail[space + 1 :] if 0 <= space < len(tail) - 1 else tail


def chunk_id(source: str, index: int, text: str) -> str:
    """Deterministic ID: re-ingesting the same file produces the same IDs (idempotent)."""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return str(uuid.uuid5(_NAMESPACE, f"{source}|{index}|{digest}"))


def chunk_documents(docs: list[Document], chunk_size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    counters: dict[str, int] = {}
    for doc in docs:
        for piece in split_text(doc.text, chunk_size, overlap):
            index = counters.get(doc.source, 0)
            counters[doc.source] = index + 1
            chunks.append(
                Chunk(
                    id=chunk_id(doc.source, index, piece),
                    text=piece,
                    source=doc.source,
                    source_type=doc.source_type,
                    metadata={**doc.metadata, "chunk_index": index},
                )
            )
    return chunks


def embedding_text(chunk: Chunk) -> str:
    """Text that is embedded: a short header + the chunk ("contextual chunk headers").

    A chunk saying "It must be returned within 30 days" is ambiguous on its own.
    Prefixing the document title and page makes the vector carry that context.
    """
    header = chunk.metadata.get("title") or chunk.source
    page = chunk.metadata.get("page")
    prefix = f"{header} (page {page})" if page else header
    return f"{prefix}\n{chunk.text}"
