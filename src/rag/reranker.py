"""Reranking: a second, more accurate look at the top candidates.

The first stage (vector + keyword search) is fast but approximate. A cross-encoder
reads the question and each candidate chunk *together* and scores how well the chunk
answers the question. It is too slow to run over the whole database, but perfect
for re-ordering the best 20-40 candidates.
"""

from typing import Protocol


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        return [float(s) for s in self.model.predict([(query, p) for p in passages])]
