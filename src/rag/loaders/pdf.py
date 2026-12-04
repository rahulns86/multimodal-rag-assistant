"""PDF loader: one Document per page, plus one Document per meaningful embedded image.

Why per page? Page numbers become citations ("manual.pdf, page 4"), which users trust.
Why images? Manuals and reports hide key facts in charts, tables-as-pictures and diagrams.
We turn each image into searchable text with a vision model (see image.py).
"""

from collections.abc import Callable
from pathlib import Path

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24
except ImportError:  # older PyMuPDF
    import fitz

from rag.models import Document

Captioner = Callable[[bytes, str], str]  # (image_bytes, mime_type) -> description


def load_pdf(path: Path, captioner: Captioner | None = None, min_image_px: int = 120) -> list[Document]:
    docs: list[Document] = []
    with fitz.open(path) as pdf:
        title = (pdf.metadata or {}).get("title") or path.stem
        for page_index, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                docs.append(
                    Document(
                        text=text,
                        source=path.name,
                        source_type="pdf",
                        metadata={"title": title, "page": page_index},
                    )
                )
            if captioner is None:
                continue
            for img in page.get_images(full=True):
                xref = img[0]
                info = pdf.extract_image(xref)
                if not info or min(info.get("width", 0), info.get("height", 0)) < min_image_px:
                    continue  # icons, bullets, logos: not worth a vision call
                mime = f"image/{info.get('ext', 'png')}"
                description = captioner(info["image"], mime).strip()
                if description:
                    docs.append(
                        Document(
                            text=f"Image on page {page_index} of {path.name}: {description}",
                            source=path.name,
                            source_type="pdf-image",
                            metadata={"title": title, "page": page_index, "image_xref": xref},
                        )
                    )
    if not docs:
        # Scanned PDFs have no text layer. Production fix: OCR (e.g. Tesseract, docTR)
        # or render each page to an image and send it to the vision model.
        raise ValueError(f"No extractable text in {path.name}. It may be a scanned PDF that needs OCR.")
    return docs
