"""Reading files: what kind of file it is, its text (PDF text layer, OCR for scans and photos, e-mail bodies)
and page images for the vision model.

The text is normalised once, here (NFKC, zero-width characters stripped). The agent's checks look values up in
this text, so it is the single reference for "is this value printed on the page?".
"""

from __future__ import annotations

import email
import email.policy
import hashlib
import io
import logging
import re
import shutil
import unicodedata
from dataclasses import dataclass, field
from typing import Any

import pdfplumber

log = logging.getLogger(__name__)

SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"%PDF-", "application/pdf"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"II*\x00", "image/tiff"),
    (b"MM\x00*", "image/tiff"),
    (b"RIFF", "image/webp"),
)


class UploadError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def content_type_of(data: bytes, filename: str, max_bytes: int) -> str:
    """The file's real type, from its first bytes (never from its name)."""
    if not data:
        raise UploadError("empty_file", "The file is empty")
    if len(data) > max_bytes:
        raise UploadError("too_large", f"The file is larger than {max_bytes // (1024 * 1024)} MB")
    for signature, content_type in SIGNATURES:
        if data.startswith(signature):
            return content_type
    sample = data[:4096]
    if b"\x00" not in sample:
        decoded = sample.decode("utf-8", errors="replace")
        if sum(ch.isprintable() or ch in "\r\n\t\f" for ch in decoded) / max(len(decoded), 1) > 0.95:
            head = decoded[:2048].lower()
            if filename.lower().endswith(".eml") or ("from:" in head and "subject:" in head):
                return "message/rfc822"
            return "text/plain"
    raise UploadError("unsupported_type", "Supported files: PDF, PNG, JPEG, TIFF, WebP, TXT and EML")


ZERO_WIDTH_RE = re.compile("[\u200b-\u200f\u2060\ufeff\u00ad]")
MIN_CHARS_PER_PAGE = 25


@dataclass
class TextResult:
    text: str
    pages: int
    method: str  # pdf_text | ocr | plain | email | none
    zero_width_removed: int = 0
    warnings: list[str] = field(default_factory=list)
    scanned: bool = False  # the text was recognised from a picture of the page (OCR), so it has misreadings


def ocr_available() -> bool:
    try:
        import pytesseract  # noqa: F401
    except ImportError:
        return False
    return shutil.which("tesseract") is not None


def normalize_text(text: str) -> tuple[str, int]:
    zero_width = len(ZERO_WIDTH_RE.findall(text))
    text = ZERO_WIDTH_RE.sub("", text)
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip(), zero_width


OCR_MIN_SIDE = 2000  # pixels on the long side; below this a page is enlarged before OCR
OCR_TARGET_SIDE = 2800


def _enlarge_for_ocr(image):
    from PIL import Image

    side = max(image.size)
    if side >= OCR_MIN_SIDE:
        return image
    scale = min(3.0, OCR_TARGET_SIDE / side)
    return image.convert("L").resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)


OSD_MIN_CONFIDENCE = 2.0  # Tesseract's orientation confidence; wrong guesses on our test pages scored below ~4


def _exif_upright(image):
    """Phone photos are often stored sideways with a tag saying how to turn them (EXIF orientation)."""
    from PIL import ImageOps

    try:
        return ImageOps.exif_transpose(image)
    except Exception:  # a broken EXIF block is no reason to lose the page
        return image


def upright(image):
    """Turn a scanned page or photo the right way up, using Tesseract's orientation detection.

    Scanners and phones often deliver pages sideways or upside down. Both OCR and the vision model read
    those badly, so pages without a text layer are turned first. Without Tesseract (or its orientation data)
    the page is left as it is."""
    if not ocr_available():
        return image
    import pytesseract

    try:
        osd = pytesseract.image_to_osd(_enlarge_for_ocr(image).convert("RGB"), config="--psm 0",
                                       output_type=pytesseract.Output.DICT)
    except Exception:  # too little text to tell, or no osd.traineddata installed
        return image
    angle = int(osd.get("rotate", 0)) % 360
    if angle and float(osd.get("orientation_conf", 0)) >= OSD_MIN_CONFIDENCE:
        return image.rotate(-angle, expand=True)  # Tesseract reports the clockwise turn needed
    return image


def _ocr_page(image) -> str:
    """OCR one page and rebuild visual rows from word coordinates.

    Tesseract's default segmentation reads multi-column layouts column by column, which separates
    labels ("Total Due") from their values. Clustering words by vertical position restores rows.

    Tesseract is tuned for about 300 dpi. Old fax-quality scans (a page 1,000 pixels tall, about 90 dpi) come
    out as noise, so small pages are enlarged first."""
    import pytesseract

    image = _enlarge_for_ocr(image)
    data = pytesseract.image_to_data(image, config="--psm 6", output_type=pytesseract.Output.DICT)
    words = [
        (data["top"][i] + data["height"][i] / 2, data["left"][i], data["height"][i], data["text"][i].strip())
        for i in range(len(data["text"]))
        if data["text"][i].strip() and float(data["conf"][i]) > 0
    ]
    if not words:
        return ""
    heights = sorted(w[2] for w in words)
    tolerance = max(heights[len(heights) // 2] * 0.55, 4)
    rows: list[list[tuple[float, float, float, str]]] = []
    for word in sorted(words):
        if rows and abs(word[0] - sum(w[0] for w in rows[-1]) / len(rows[-1])) <= tolerance:
            rows[-1].append(word)
        else:
            rows.append([word])
    return "\n".join(" ".join(w[3] for w in sorted(row, key=lambda w: w[1])) for row in rows)


def _ocr_images(images: list) -> str:
    return "\n\n".join(_ocr_page(img) for img in images)


def _is_scan(page) -> bool:
    """A page that is one big picture: whatever text layer it has came from OCR (a scanner's "searchable PDF")."""
    area = float(page.width * page.height) or 1.0
    return any(float((img["x1"] - img["x0"]) * (img["bottom"] - img["top"])) >= 0.6 * area for img in page.images)


def _read_pdf(data: bytes, dpi: int | None = None, max_pages: int | None = None) -> list[tuple[str, bool, Any]]:
    """Each page's text, whether the page is a scan, and a rendering (at ``dpi``) of the first ``max_pages``.

    pdfplumber gives the best text. Some scanner-made PDFs have a page tree it can't follow (it sees no pages at
    all); those are opened with pdfium, which is more forgiving."""
    def wanted(i: int) -> bool:
        return dpi is not None and (max_pages is None or i < max_pages)

    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            if pdf.pages:
                return [(page.extract_text() or "", _is_scan(page),
                         page.to_image(resolution=dpi).original if wanted(i) else None)
                        for i, page in enumerate(pdf.pages)]
    except Exception as exc:
        log.info("pdfplumber could not read the PDF, trying pdfium", extra={"error": str(exc)[:200]})
    import pypdfium2

    pdf = pypdfium2.PdfDocument(data)
    try:
        out = []
        for i, page in enumerate(pdf):
            text = page.get_textpage().get_text_range()
            out.append((text, len(text.strip()) < MIN_CHARS_PER_PAGE,
                        page.render(scale=dpi / 72).to_pil() if wanted(i) else None))
        return out
    finally:
        pdf.close()


def _from_pdf(data: bytes) -> TextResult:
    pages = _read_pdf(data)
    native = "\n\n".join(text for text, _, _ in pages)
    if len(native.strip()) >= MIN_CHARS_PER_PAGE * max(len(pages), 1) * 0.5:
        return TextResult(native, len(pages), "pdf_text", scanned=bool(pages) and all(s for _, s, _ in pages))
    if not ocr_available():
        return TextResult(native, len(pages), "pdf_text" if native.strip() else "none",
                          warnings=["scanned_pdf_ocr_unavailable"], scanned=True)
    images = [upright(image) for _, _, image in _read_pdf(data, dpi=300)]
    return TextResult(_ocr_images(images), len(pages), "ocr", scanned=True)


def _from_image(data: bytes) -> TextResult:
    if not ocr_available():
        return TextResult("", 1, "none", warnings=["image_ocr_unavailable"])
    from PIL import Image

    with Image.open(io.BytesIO(data)) as img:
        frames = []
        for i in range(getattr(img, "n_frames", 1)):
            img.seek(i)
            frame = _exif_upright(img) if i == 0 else img  # the orientation tag describes the first frame
            frames.append(upright(frame.convert("RGB")))
    return TextResult(_ocr_images(frames), len(frames), "ocr", scanned=True)


def _from_email(data: bytes) -> TextResult:
    msg = email.message_from_bytes(data, policy=email.policy.default)
    parts = [f"Subject: {msg.get('subject', '')}", f"From: {msg.get('from', '')}", ""]
    body = msg.get_body(preferencelist=("plain", "html"))
    content = body.get_content() if body is not None else ""
    if body is not None and body.get_content_type() == "text/html":
        content = re.sub(r"<[^>]+>", " ", content)
    parts.append(content)
    warnings = ["email_attachments_ignored"] if any(True for _ in msg.iter_attachments()) else []
    return TextResult("\n".join(parts), 1, "email", warnings=warnings)


def _png(image, max_side: int) -> bytes:
    """Every page at ``max_side`` on its long side. Larger pages are shrunk (fewer pixels, fewer image tokens: the
    image is what makes a vision model slow). Small images are enlarged: the model reads a 600-pixel page's 9-pixel
    text badly, and misses invoice numbers it can read at twice the size."""
    from PIL import Image

    image = image.convert("RGB")
    scale = max_side / max(image.size)
    if scale < 1 or scale > 1.5:
        resample = Image.Resampling.LANCZOS if scale > 1 else Image.Resampling.BICUBIC
        image = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))), resample)
    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def page_images(data: bytes, content_type: str, dpi: int = 150, max_pages: int = 3,
                max_side: int = 1280) -> list[bytes]:
    """PNG renderings of the first pages, for vision models. E-mails and plain text have no page to show."""
    if max_pages <= 0:
        return []
    try:
        if content_type == "application/pdf":
            # scans are often sideways or upside down
            return [_png(upright(image) if scanned else image, max_side)
                    for _, scanned, image in _read_pdf(data, dpi=dpi, max_pages=max_pages) if image is not None]
        if content_type.startswith("image/"):
            from PIL import Image

            out = []
            with Image.open(io.BytesIO(data)) as img:
                for i in range(min(getattr(img, "n_frames", 1), max_pages)):
                    img.seek(i)
                    frame = _exif_upright(img) if i == 0 else img
                    out.append(_png(upright(frame.convert("RGB")), max_side))
            return out
    except Exception as exc:  # a page that won't render is not worth failing the document over
        log.warning("page rendering failed", extra={"error": str(exc)[:200]})
    return []


def extract_text(data: bytes, content_type: str) -> TextResult:
    if content_type == "application/pdf":
        result = _from_pdf(data)
    elif content_type.startswith("image/"):
        result = _from_image(data)
    elif content_type == "message/rfc822":
        result = _from_email(data)
    else:
        try:
            decoded = data.decode("utf-8")
        except UnicodeDecodeError:
            decoded = data.decode("latin-1")
        result = TextResult(decoded, 1, "plain")
    result.text, result.zero_width_removed = normalize_text(result.text)
    return result
