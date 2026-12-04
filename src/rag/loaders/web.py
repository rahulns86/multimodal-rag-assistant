"""Web loader with SSRF protection.

Letting users submit URLs is dangerous: an attacker could ask the server to fetch
http://169.254.169.254/ (cloud metadata with credentials) or http://localhost:6333
(your own database). This is called Server-Side Request Forgery (SSRF). We block it by
resolving the host name and refusing private, loopback and link-local addresses,
and by re-checking every redirect.
"""

import ipaddress
import re
import socket
from urllib.parse import urljoin, urlparse

import httpx

from rag.models import Document

USER_AGENT = "MultimodalRAGBot/1.0 (+https://github.com/your-username/multimodal-rag-assistant)"


class UnsafeURLError(ValueError):
    pass


def check_url_is_safe(url: str, allowlist: list[str] | None = None) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise UnsafeURLError("Only http and https URLs are allowed")
    host = (parsed.hostname or "").lower()
    if not host:
        raise UnsafeURLError("URL has no host")
    if allowlist and not any(host == d or host.endswith("." + d) for d in allowlist):
        raise UnsafeURLError(f"Domain {host} is not in the allowlist")
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise UnsafeURLError(f"Cannot resolve host {host}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise UnsafeURLError(f"Refusing to fetch internal address {ip}")


def _extract_main_text(html: str) -> tuple[str, str]:
    """Return (title, main text). trafilatura removes menus, footers and ads."""
    import trafilatura

    text = trafilatura.extract(html, include_tables=True, include_comments=False) or ""
    meta = trafilatura.extract_metadata(html)
    title = (meta.title if meta and meta.title else "") or ""
    if not text:  # fallback: crude tag stripping
        text = re.sub(r"<script.*?</script>|<style.*?</style>", " ", html, flags=re.S | re.I)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
    return title, text


def load_web(
    url: str,
    allowlist: list[str] | None = None,
    timeout_s: float = 20.0,
    max_bytes: int = 5_000_000,
) -> list[Document]:
    current = url
    with httpx.Client(timeout=timeout_s, follow_redirects=False, headers={"User-Agent": USER_AGENT}) as client:
        for _ in range(5):  # follow at most 5 redirects, checking each hop
            check_url_is_safe(current, allowlist)
            resp = client.get(current)
            if resp.is_redirect:
                current = urljoin(current, resp.headers.get("location", ""))
                continue
            resp.raise_for_status()
            break
        else:
            raise UnsafeURLError("Too many redirects")
    if len(resp.content) > max_bytes:
        raise ValueError(f"Page is larger than {max_bytes} bytes")
    content_type = resp.headers.get("content-type", "")
    if "html" not in content_type and "text" not in content_type:
        raise ValueError(f"Unsupported content type {content_type!r} (download PDFs and upload them as files)")
    title, text = _extract_main_text(resp.text)
    if not text.strip():
        raise ValueError(f"No readable text found at {url}")
    return [Document(text=text, source=url, source_type="web", metadata={"title": title or url})]
