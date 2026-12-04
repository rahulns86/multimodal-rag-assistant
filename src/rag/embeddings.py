"""Embeddings turn text into vectors so that similar meanings are close together.

"How many days of annual leave do I get?" and "vacation entitlement is 22 days"
share few words, but their vectors are close. That is what makes semantic search work.
"""

from typing import Protocol


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    """Runs a local, free embedding model (downloaded once from Hugging Face)."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # heavy import, done lazily

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.dim = len(self.model.encode("dimension probe"))
        # BGE models retrieve better when queries carry this instruction
        self.query_prefix = (
            "Represent this sentence for searching relevant passages: " if "bge" in model_name.lower() else ""
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode(self.query_prefix + text, normalize_embeddings=True).tolist()
