"""Writing the PDF: the cleaned page picture, with the recognised text hidden behind it (so it can be searched, selected and copied)."""
import cv2
import pymupdf as fitz
import numpy as np
from PIL import Image

PAPER_PT = {"A4": (595.28, 841.89), "Letter": (612.0, 792.0), "Legal": (612.0, 1008.0), "A5": (419.53, 595.28)}


def page_size(w_px, h_px, label=""):
    """Page size in points. A page that matches a standard paper gets exactly that size; others keep their shape (long side 11 inch)."""
    if label in PAPER_PT:
        W, H = PAPER_PT[label]
        return (H, W) if w_px > h_px else (W, H)
    long_side = 792.0
    s = long_side / max(w_px, h_px)
    return w_px * s, h_px * s


def encode(img):
    """Picture -> (bytes, extension). Black-and-white pages become tiny 1-bit PNGs; the rest high-quality JPEGs."""
    if img.ndim == 2 and set(np.unique(img[:: max(1, img.shape[0] // 400), :: max(1, img.shape[1] // 400)])) <= {0, 255}:
        buf = __import__("io").BytesIO()
        Image.fromarray(img).convert("1").save(buf, "PNG", optimize=True)
        return buf.getvalue(), "png"
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88, cv2.IMWRITE_JPEG_OPTIMIZE, 1])
    return enc.tobytes(), "jpg"


def _font_for(text):
    return "china-s" if any(ord(c) > 0x24F and 0x2E80 <= ord(c) <= 0x9FFF or 0xFF00 <= ord(c) <= 0xFFEF for c in text) else "helv"


def add_text_layer(page, boxes, w_px, h_px):
    sx, sy = page.rect.width / w_px, page.rect.height / h_px
    for b in boxes:
        bh = (b.y1 - b.y0) * sy
        bw = (b.x1 - b.x0) * sx
        if bh < 2 or bw < 2:
            continue
        font = _font_for(b.text)
        size = max(3.0, bh * 0.8)
        try:
            width = fitz.get_text_length(b.text, fontname=font, fontsize=size)
        except Exception:
            continue
        if width <= 0:
            continue
        scale = min(4.0, max(0.25, bw / width))
        x, y = b.x0 * sx, b.y1 * sy - bh * 0.22
        try:
            page.insert_text((x, y), b.text, fontsize=size, fontname=font, render_mode=3,
                             morph=(fitz.Point(x, y), fitz.Matrix(scale, 0, 0, 1, 0, 0)))
        except Exception:
            continue


def build_pdf(pages, path, title="Scan"):
    """pages: [(image, boxes, paper_label)] -> a PDF file at `path`."""
    doc = fitz.open()
    for img, boxes, label in pages:
        h, w = img.shape[:2]
        W, H = page_size(w, h, label)
        page = doc.new_page(width=W, height=H)
        data, _ext = encode(img)
        page.insert_image(page.rect, stream=data)
        if boxes:
            add_text_layer(page, boxes, w, h)
    doc.set_metadata({"title": title, "producer": "FlatScan"})
    doc.save(path, deflate=True, garbage=3)
    doc.close()
    return path
