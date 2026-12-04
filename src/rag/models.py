"""Plain data objects that flow through the pipeline.

Document -> (chunking) -> Chunk -> (retrieval) -> RetrievedChunk -> (generation) -> Answer
"""

from dataclasses import dataclass, field


@dataclass
class Document:
    """One unit of loaded content: a text file, one PDF page, one image, one web page."""

    text: str
    source: str  # file name or URL, shown to the user as a citation
    source_type: str  # "text" | "pdf" | "pdf-image" | "image" | "web"
    metadata: dict = field(default_factory=dict)  # page, title, ...


@dataclass
class Chunk:
    """A small piece of a Document. This is what gets embedded and searched."""

    id: str
    text: str
    source: str
    source_type: str
    metadata: dict = field(default_factory=dict)


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


@dataclass
class Citation:
    number: int
    source: str
    source_type: str
    page: int | None
    score: float
    snippet: str


@dataclass
class Answer:
    question: str
    text: str
    citations: list[Citation]
    latency_ms: int
    blocked: bool = False  # True when a guardrail stopped the request
    warnings: list[str] = field(default_factory=list)


@dataclass
class IngestReport:
    sources: list[str] = field(default_factory=list)
    documents: int = 0
    chunks: int = 0
    skipped: list[str] = field(default_factory=list)
