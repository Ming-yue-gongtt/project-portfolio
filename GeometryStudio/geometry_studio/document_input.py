"""Local document ingestion, deliberately independent of AI and the GUI.

A PDF's extracted text and rendered page are both retained: text extraction
does not preserve every fraction, superscript, or embedded formula image.
Nothing in this module accesses a network or executes document content.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Literal

from PIL import Image, ImageOps, UnidentifiedImageError


MAX_FILE_BYTES = 256 * 1024 * 1024
MAX_TEXT_BYTES = 8 * 1024 * 1024
MAX_SOURCE_PIXELS = 80_000_000
MAX_RENDER_PIXELS = 6_000_000
MAX_RENDER_EDGE = 2600
TEXT_EXTENSIONS = {".txt", ".text", ".md", ".tex", ".latex"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".gif"}


class DocumentInputError(ValueError):
    """A readable explanation for a local document that cannot be opened."""


@dataclass
class DocumentInput:
    text: str = ""
    image: Image.Image | None = None
    page_count: int = 1
    page_index: int = 0
    source: str = ""
    warnings: list[str] = field(default_factory=list)
    preferred_input: Literal["text", "image"] = "image"
    has_embedded_images: bool = False


def _check_page_index(page_index: int, page_count: int) -> None:
    if isinstance(page_index, bool) or not isinstance(page_index, int):
        raise DocumentInputError("页码必须是整数（内部从 0 开始）。")
    if not 0 <= page_index < page_count:
        raise DocumentInputError(f"页码超出范围：共 {page_count} 页，请选择 1 至 {page_count} 页。")


def _rgb_copy(image: Image.Image) -> Image.Image:
    if image.width <= 0 or image.height <= 0:
        raise DocumentInputError("图片尺寸无效。")
    if image.width * image.height > MAX_SOURCE_PIXELS:
        raise DocumentInputError("图片超过 8000 万像素，请先缩小或裁剪后导入。")
    corrected = ImageOps.exif_transpose(image)
    # Transparent PNGs and screenshots must not turn into a black background.
    if corrected.mode in ("RGBA", "LA") or "transparency" in corrected.info:
        rgba = corrected.convert("RGBA")
        white = Image.new("RGBA", rgba.size, "white")
        white.alpha_composite(rgba)
        return white.convert("RGB")
    return corrected.convert("RGB").copy()


def _read_text(path: Path) -> DocumentInput:
    if path.stat().st_size > MAX_TEXT_BYTES:
        raise DocumentInputError("文本文件超过 8 MB，请分段导入。")
    data = path.read_bytes()
    encodings = ["utf-8-sig"]
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings.insert(0, "utf-16")
    encodings.append("gb18030")
    text = None
    for encoding in encodings:
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if text is None or "\x00" in text:
        raise DocumentInputError("无法按 UTF-8、带 BOM 的 UTF-16 或 GB18030 读取文本，请另存为 UTF-8。")
    if not text.strip():
        raise DocumentInputError("文本文件为空，请输入公式或文字。")
    return DocumentInput(text=text.strip(), source=str(path), preferred_input="text")


def _read_pdf(path: Path, page_index: int, prefer_text: bool) -> DocumentInput:
    try:
        import pymupdf
    except ImportError as exc:
        raise DocumentInputError("缺少 PDF 读取组件 PyMuPDF，无法打开 PDF。") from exc
    try:
        with pymupdf.open(path) as document:
            if document.needs_pass:
                raise DocumentInputError("PDF 已加密，请先提供解除密码保护的副本。")
            if document.page_count == 0:
                raise DocumentInputError("PDF 没有可读取的页面。")
            _check_page_index(page_index, document.page_count)
            page = document.load_page(page_index)
            text = page.get_text("text", sort=True).strip()
            width, height = page.rect.width, page.rect.height
            if not all(math.isfinite(v) and v > 0 for v in (width, height)):
                raise DocumentInputError("PDF 页面尺寸无效。")
            scale = min(180 / 72, MAX_RENDER_EDGE / max(width, height),
                        math.sqrt(MAX_RENDER_PIXELS / (width * height)))
            pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale),
                                     colorspace=pymupdf.csRGB, alpha=False)
            image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
            embedded = bool(page.get_images())
            warnings = []
            suspicious = "\ufffd" in text or any(0xE000 <= ord(c) <= 0xF8FF for c in text)
            if text:
                warnings.append("PDF 提取文本可能丢失分式、上下标及多栏关系；请对照预览，复杂公式可改用图像识别或框选识别。")
            else:
                warnings.append("本页未提取到文字，已提供页面图像用于本地 AI 识别。")
            if embedded:
                warnings.append("本页含嵌入图片，提取文本可能遗漏图片中的公式；优先使用图像识别。")
            if suspicious:
                warnings.append("提取文本包含异常字形，优先使用图像识别。")
            return DocumentInput(text=text, image=image, page_count=document.page_count,
                                 page_index=page_index, source=str(path), warnings=warnings,
                                 preferred_input="text" if prefer_text and text and not embedded and not suspicious else "image",
                                 has_embedded_images=embedded)
    except DocumentInputError:
        raise
    except Exception as exc:
        raise DocumentInputError(f"PDF 读取失败：{exc}") from exc


def read_document(path: str | Path | Image.Image, page_index: int = 0,
                  prefer_text: bool = True) -> DocumentInput:
    """Read one page locally. Page indices are zero-based.

    PIL input is supported for clipboard screenshots. No OCR is performed by
    this function. For PDFs, ``image`` is available even when text is preferred.
    Caller can display it, crop a formula, or explicitly choose image OCR.
    """
    if isinstance(path, Image.Image):
        _check_page_index(page_index, 1)
        return DocumentInput(image=_rgb_copy(path), source="剪贴板 / 内存图像")
    try:
        file_path = Path(path).expanduser().resolve()
        if not file_path.is_file():
            raise DocumentInputError(f"文件不存在或不是普通文件：{file_path}")
        if file_path.stat().st_size > MAX_FILE_BYTES:
            raise DocumentInputError("文件超过 256 MB，请先拆分或压缩后导入。")
        extension = file_path.suffix.lower()
        if extension == ".pdf":
            return _read_pdf(file_path, page_index, prefer_text)
        if extension in TEXT_EXTENSIONS:
            _check_page_index(page_index, 1)
            return _read_text(file_path)
        if extension not in IMAGE_EXTENSIONS:
            raise DocumentInputError("不支持该文件类型。可导入 TXT、MD、TEX、PDF 或 PNG/JPEG/BMP/WebP/TIFF/GIF 图片。")
        with Image.open(file_path) as image:
            frame_count = getattr(image, "n_frames", 1)
            _check_page_index(page_index, frame_count)
            image.seek(page_index)
            rgb = _rgb_copy(image)
        warnings = ["动图 / 多帧图片按当前帧作为静态图片识别。"] if frame_count > 1 else []
        return DocumentInput(image=rgb, page_count=frame_count, page_index=page_index,
                             source=str(file_path), warnings=warnings)
    except DocumentInputError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise DocumentInputError(f"文件读取失败：{exc}") from exc


# Stable short alias for integrations and command-line validation.
read_file = read_document
