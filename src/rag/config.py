"""Central configuration.

Every setting can be overridden with an environment variable prefixed with RAG_
(for example RAG_LLM_MODEL=gpt-4o-mini) or in a .env file. Keeping all knobs in one
place is what lets the same code run on a laptop, in Docker and in Kubernetes.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAG_", extra="ignore")

    # --- LLM: any OpenAI-compatible server (Ollama, OpenAI, vLLM, LM Studio, a gateway)
    llm_base_url: str = "http://localhost:11434/v1"  # Ollama's OpenAI-compatible endpoint
    llm_api_key: str = "ollama"  # Ollama ignores the key; OpenAI needs a real one
    llm_model: str = "llama3.1:8b"
    vision_model: str = "llava:7b"  # used to describe images
    llm_temperature: float = 0.1
    llm_timeout_s: float = 120.0
    llm_max_tokens: int = 700

    # --- Embeddings and reranking (run locally with sentence-transformers)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    use_reranker: bool = True

    # --- Vector database (Qdrant)
    # Empty URL  -> embedded local mode, data saved in qdrant_path (no Docker needed)
    # ":memory:" -> in-memory (tests)
    # "http://localhost:6333" -> Qdrant server (Docker / Kubernetes / Qdrant Cloud)
    qdrant_url: str = ""
    qdrant_path: str = "./storage/qdrant"
    qdrant_api_key: str | None = None
    collection: str = "knowledge_base"

    # --- Chunking
    chunk_size: int = 800  # characters
    chunk_overlap: int = 120  # characters

    # --- Retrieval
    top_k_dense: int = 20
    top_k_sparse: int = 20
    top_k_final: int = 5
    rrf_k: int = 60

    # --- Ingestion
    caption_images: bool = True  # describe images (and images inside PDFs) with the vision model
    min_image_px: int = 120  # skip tiny images such as icons and logos
    max_upload_mb: int = 25
    allowed_web_domains: str = ""  # comma-separated allowlist; empty = any public domain
    web_timeout_s: float = 20.0
    web_max_bytes: int = 5_000_000

    # --- API security
    api_key: str | None = None  # when set, clients must send header X-API-Key
    max_question_chars: int = 2000

    @property
    def web_domain_allowlist(self) -> list[str]:
        return [d.strip().lower() for d in self.allowed_web_domains.split(",") if d.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
