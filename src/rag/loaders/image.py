"""Image loader: turn a picture into searchable text.

A text embedding model cannot "see" pixels, so we ask a vision LLM to write a detailed
description, including any text, numbers and table values it can read. That description
is indexed like any other text. (Alternative: multimodal embeddings such as CLIP or
ColPali, covered in the guide's "next steps".)
"""

from collections.abc import Callable
from pathlib import Path

from rag.models import Document

IMAGE_EXTENSIONS = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}

Captioner = Callable[[bytes, str], str]


def load_image(path: Path, captioner: Captioner | None) -> list[Document]:
    if captioner is None:
        raise ValueError("Image ingestion needs a vision model. Set RAG_CAPTION_IMAGES=true.")
    mime = IMAGE_EXTENSIONS[path.suffix.lower()]
    description = captioner(path.read_bytes(), mime).strip()
    if not description:
        raise ValueError(f"The vision model returned no description for {path.name}")
    return [
        Document(
            text=f"Image {path.name}: {description}",
            source=path.name,
            source_type="image",
            metadata={"title": path.stem},
        )
    ]
