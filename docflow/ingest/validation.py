"""Upload guardrails: every file is untrusted until proven otherwise.

Checks: size limit, empty files, content sniffing by magic bytes (the extension and the
client-supplied MIME type are never trusted), extension/content mismatch (spoofing),
encrypted or corrupt PDFs, page-count limits and embedded PDF JavaScript (flagged, never run).
"""

from __future__ import annotations

import hashlib
import io
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import PurePath

from pypdf import PdfReader
from pypdf.errors import PdfReadError

SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"%PDF-", "application/pdf"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"II*\x00", "image/tiff"),
    (b"MM\x00*", "image/tiff"),
)
EXTENSIONS: dict[str, set[str]] = {
    "application/pdf": {".pdf"},
    "image/png": {".png"},
    "image/jpeg": {".jpg", ".jpeg"},
    "image/tiff": {".tif", ".tiff"},
    "text/plain": {".txt", ".text", ".csv", ""},
    "message/rfc822": {".eml"},
}
EXECUTABLE_SIGNATURES = (b"MZ", b"\x7fELF", b"#!", b"PK\x03\x04")


class RejectedUploadError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class UploadInfo:
    filename: str
    content_type: str
    sha256: str
    size: int
    page_count: int | None = None
    flags: dict[str, object] = field(default_factory=dict)


def sanitize_filename(name: str | None) -> str:
    base = PurePath((name or "upload").replace("\\", "/")).name
    base = unicodedata.normalize("NFKC", base)
    base = re.sub(r"[^\w.\- ()]", "_", base).strip(" .")
    return (base or "upload")[:200]


def _looks_like_text(data: bytes) -> bool:
    sample = data[:4096]
    if b"\x00" in sample:
        return False
    try:
        decoded = sample.decode("utf-8")
    except UnicodeDecodeError:
        try:
            decoded = sample.decode("latin-1")
        except UnicodeDecodeError:  # pragma: no cover - latin-1 decodes everything
            return False
    printable = sum(ch.isprintable() or ch in "\r\n\t\f" for ch in decoded)
    return printable / max(len(decoded), 1) > 0.95


def sniff_content_type(data: bytes, filename: str) -> str:
    for signature, content_type in SIGNATURES:
        if data.startswith(signature):
            return content_type
    if data.startswith(EXECUTABLE_SIGNATURES):
        raise RejectedUploadError("unsupported_type", "Executables and archives are not accepted")
    if _looks_like_text(data):
        head = data[:2048].decode("utf-8", errors="replace").lower()
        if filename.lower().endswith(".eml") or ("from:" in head and "subject:" in head):
            return "message/rfc822"
        return "text/plain"
    raise RejectedUploadError("unsupported_type", "File type is not supported (PDF, PNG, JPEG, TIFF, TXT, EML)")


def _inspect_pdf(data: bytes, max_pages: int) -> tuple[int, dict[str, object]]:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise RejectedUploadError("encrypted_pdf", "Password-protected PDFs cannot be processed")
        pages = len(reader.pages)
    except RejectedUploadError:
        raise
    except (PdfReadError, ValueError, KeyError, TypeError) as exc:
        raise RejectedUploadError("corrupt_pdf", "The PDF is damaged and cannot be read") from exc
    if pages == 0:
        raise RejectedUploadError("corrupt_pdf", "The PDF has no pages")
    if pages > max_pages:
        raise RejectedUploadError("too_many_pages", f"PDF has {pages} pages; the limit is {max_pages}")
    flags: dict[str, object] = {}
    raw = data.lower()
    if b"/javascript" in raw or b"/js " in raw or b"/launch" in raw:
        flags["pdf_active_content"] = True  # never executed; flagged for the reviewer
    return pages, flags


def validate_upload(data: bytes, filename: str | None, max_bytes: int, max_pages: int) -> UploadInfo:
    name = sanitize_filename(filename)
    if not data:
        raise RejectedUploadError("empty_file", "The file is empty")
    if len(data) > max_bytes:
        raise RejectedUploadError("too_large", f"File exceeds the {max_bytes // (1024 * 1024)} MB limit")
    content_type = sniff_content_type(data, name)
    ext = PurePath(name).suffix.lower()
    allowed = EXTENSIONS.get(content_type, set())
    if ext and ext not in allowed and not (content_type == "text/plain" and ext in {".md", ".log"}):
        raise RejectedUploadError(
            "type_mismatch", f"File extension {ext} does not match its content ({content_type})"
        )
    info = UploadInfo(name, content_type, hashlib.sha256(data).hexdigest(), len(data))
    if content_type == "application/pdf":
        info.page_count, info.flags = _inspect_pdf(data, max_pages)
    return info
