"""Test fixtures with fake models: tests run in seconds, offline, without a GPU or API key."""

import hashlib
import math
import re
from pathlib import Path

import pytest

from rag.config import Settings
from rag.pipeline import RAGPipeline
from rag.vectorstore import QdrantStore

DATA = Path(__file__).resolve().parent.parent / "data"


class FakeEmbedder:
    """Bag-of-words hashing embedder: same words -> similar vectors. Good enough for tests."""

    dim = 256

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeLLM:
    """Echoes the first source's text and cites it, so we can assert on grounding."""

    def __init__(self):
        self.calls: list[list[dict]] = []

    def chat(self, messages):
        self.calls.append(messages)
        return "According to the documents, see [1]."

    def stream(self, messages):
        yield from ["According ", "to the documents ", "[1]."]


def fake_captioner(image_bytes: bytes, mime: str) -> str:
    return "A chart showing support tickets. Brush jam E-17 tickets increased from 220 to 340."


@pytest.fixture
def settings() -> Settings:
    return Settings(qdrant_url=":memory:", chunk_size=300, chunk_overlap=50, use_reranker=False, api_key=None)


@pytest.fixture
def pipeline(settings) -> RAGPipeline:
    embedder = FakeEmbedder()
    store = QdrantStore(settings, embedder.dim)
    return RAGPipeline(settings, embedder, store, FakeLLM(), reranker=None, captioner=fake_captioner)


@pytest.fixture
def loaded_pipeline(pipeline) -> RAGPipeline:
    pipeline.ingest_path(DATA / "knowledge")
    return pipeline
