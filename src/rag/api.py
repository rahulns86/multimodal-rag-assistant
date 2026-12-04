"""REST API (FastAPI). Interactive docs at http://localhost:8000/docs

Endpoints
  GET    /health          liveness/readiness probe for Docker and Kubernetes
  POST   /query           ask a question, get an answer with citations
  POST   /query/stream    same, streamed token by token (Server-Sent Events)
  POST   /ingest/files    upload PDF / text / image files
  POST   /ingest/url      add a web page
  GET    /sources         list what is in the knowledge base
  DELETE /sources         remove one source
"""

import json
import logging
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from rag.config import get_settings
from rag.guardrails import GuardrailError
from rag.loaders import SUPPORTED_EXTENSIONS
from rag.loaders.web import UnsafeURLError
from rag.logging_setup import setup_logging
from rag.pipeline import RAGPipeline

log = logging.getLogger("rag.api")
SOURCE_TYPES = {"text", "pdf", "pdf-image", "image", "web"}


# ---------------------------------------------------------------- schemas
class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["How many days of annual leave do employees get?"])
    top_k: int | None = Field(None, ge=1, le=20)
    source_types: list[str] | None = Field(None, examples=[["pdf", "text"]])


class UrlRequest(BaseModel):
    url: str = Field(..., examples=["https://en.wikipedia.org/wiki/Retrieval-augmented_generation"])


# ---------------------------------------------------------------- app setup
@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    if not getattr(app.state, "pipeline", None):  # tests inject a fake pipeline
        app.state.pipeline = RAGPipeline.from_settings(get_settings())
    yield


app = FastAPI(title="Multimodal RAG Assistant", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["x-request-id"] = request_id
    log.info(
        "request",
        extra={
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "ms": int((time.perf_counter() - start) * 1000),
        },
    )
    return response


def get_pipeline(request: Request) -> RAGPipeline:
    return request.app.state.pipeline


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = get_settings().api_key
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header")


def _check_types(types: list[str] | None) -> None:
    if types and not set(types) <= SOURCE_TYPES:
        raise HTTPException(422, f"source_types must be a subset of {sorted(SOURCE_TYPES)}")


# ---------------------------------------------------------------- routes
@app.get("/health")
def health(pipeline: RAGPipeline = Depends(get_pipeline)) -> dict:
    return {"status": "ok", "chunks": pipeline.store.count()}


@app.post("/query", dependencies=[Depends(require_api_key)])
def query(req: QueryRequest, pipeline: RAGPipeline = Depends(get_pipeline)) -> dict:
    _check_types(req.source_types)
    try:
        answer = pipeline.answer(req.question, req.top_k, req.source_types)
    except Exception as exc:
        log.exception("query failed")
        raise HTTPException(502, f"The language model or vector store failed: {type(exc).__name__}") from exc
    return asdict(answer)


@app.post("/query/stream", dependencies=[Depends(require_api_key)])
def query_stream(req: QueryRequest, pipeline: RAGPipeline = Depends(get_pipeline)) -> StreamingResponse:
    try:
        citations, tokens = pipeline.stream_answer(req.question, req.top_k)
    except GuardrailError as exc:
        raise HTTPException(400, str(exc)) from exc

    def events():
        yield f"event: sources\ndata: {json.dumps([asdict(c) for c in citations])}\n\n"
        for token in tokens:
            yield f"data: {json.dumps(token)}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@app.post("/ingest/files", dependencies=[Depends(require_api_key)])
async def ingest_files(files: list[UploadFile] = File(...), pipeline: RAGPipeline = Depends(get_pipeline)) -> dict:
    max_bytes = get_settings().max_upload_mb * 1024 * 1024
    with tempfile.TemporaryDirectory() as tmp:
        for upload in files:
            name = Path(upload.filename or "upload").name  # strips any "../" path tricks
            if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise HTTPException(415, f"Unsupported file type: {name}")
            data = await upload.read()
            if len(data) > max_bytes:
                raise HTTPException(413, f"{name} is larger than {get_settings().max_upload_mb} MB")
            (Path(tmp) / name).write_bytes(data)
        report = pipeline.ingest_path(tmp)
    return asdict(report)


@app.post("/ingest/url", dependencies=[Depends(require_api_key)])
def ingest_url(req: UrlRequest, pipeline: RAGPipeline = Depends(get_pipeline)) -> dict:
    try:
        return asdict(pipeline.ingest_url(req.url))
    except UnsafeURLError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(422, f"Could not ingest {req.url}: {exc}") from exc


@app.get("/sources", dependencies=[Depends(require_api_key)])
def list_sources(pipeline: RAGPipeline = Depends(get_pipeline)) -> list[dict]:
    return pipeline.store.list_sources()


@app.delete("/sources", dependencies=[Depends(require_api_key)])
def delete_source(source: str, pipeline: RAGPipeline = Depends(get_pipeline)) -> dict:
    pipeline.delete_source(source)
    return {"deleted": source}
