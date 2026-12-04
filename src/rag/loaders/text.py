from pathlib import Path

from rag.models import Document

TEXT_EXTENSIONS = {".txt", ".md", ".markdown", ".csv", ".json", ".html", ".htm"}


def load_text(path: Path) -> list[Document]:
    """Read a plain-text style file. Bad bytes are replaced instead of crashing ingestion."""
    text = path.read_text(encoding="utf-8", errors="replace")
    title = path.stem.replace("_", " ").replace("-", " ").title()
    return [Document(text=text, source=path.name, source_type="text", metadata={"title": title})]
