"""Pick the right loader for each file type."""

from collections.abc import Callable
from pathlib import Path

from rag.loaders.image import IMAGE_EXTENSIONS, load_image
from rag.loaders.pdf import load_pdf
from rag.loaders.text import TEXT_EXTENSIONS, load_text
from rag.loaders.web import load_web
from rag.models import Document

SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | set(IMAGE_EXTENSIONS) | {".pdf"}

Captioner = Callable[[bytes, str], str]


def load_file(path: Path, captioner: Captioner | None = None, min_image_px: int = 120) -> list[Document]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return load_pdf(path, captioner, min_image_px)
    if ext in IMAGE_EXTENSIONS:
        return load_image(path, captioner)
    if ext in TEXT_EXTENSIONS:
        return load_text(path)
    raise ValueError(f"Unsupported file type: {ext}")


def iter_files(folder: Path):
    """All supported files under a folder (recursively), skipping hidden ones."""
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS and not path.name.startswith("."):
            yield path


__all__ = ["SUPPORTED_EXTENSIONS", "load_file", "load_web", "iter_files"]
