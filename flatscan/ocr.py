"""Reading the text on the page (RapidOCR: free, runs on your computer, its models come with the program)."""
from dataclasses import dataclass

import cv2
import numpy as np

_engine = {}
MAX_SIDE = 2200          # the page is shown to the reader at most this big (long side)


@dataclass
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    conf: float


class OcrUnavailable(RuntimeError):
    pass


def _get():
    if "e" not in _engine:
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as e:
            raise OcrUnavailable("The text-reading package (rapidocr-onnxruntime) is not installed. Run install_and_run.bat again.") from e
        _engine["e"] = RapidOCR()
    return _engine["e"]


def read(img, max_side=MAX_SIDE):
    """img: uint8 (gray, bw or BGR). Returns [Box] in the image's own pixel coordinates."""
    h, w = img.shape[:2]
    f = min(1.0, max_side / max(h, w))
    work = cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA) if f < 1 else img
    if work.ndim == 2:
        work = cv2.cvtColor(work, cv2.COLOR_GRAY2BGR)
    pad = 24                                                           # a white border helps with text that touches the edge
    work = cv2.copyMakeBorder(work, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    res, _ = _get()(work)
    out = []
    for quad, text, conf in res or []:
        text = (text or "").strip()
        if not text:
            continue
        q = np.asarray(quad, np.float32) - pad
        x0, y0 = q.min(axis=0) / f
        x1, y1 = q.max(axis=0) / f
        out.append(Box(float(max(0, x0)), float(max(0, y0)), float(min(w, x1)), float(min(h, y1)), text, float(conf)))
    return out


def quality(boxes):
    """How believable a reading is: average confidence, counting only boxes that really have letters. Used to pick the page's turn."""
    if not boxes:
        return 0.0
    good = [b for b in boxes if sum(ch.isalnum() for ch in b.text) >= 2]
    if not good:
        return 0.0
    chars = sum(len(b.text) for b in good)
    return float(np.mean([b.conf for b in good])) * min(1.0, chars / 80.0 + 0.2)


def upside_down(img, max_side=1200):
    """True when most text lines on the (already horizontal) page are upside down. Uses RapidOCR's own line-direction check."""
    eng = _get()
    h, w = img.shape[:2]
    f = min(1.0, max_side / max(h, w))
    work = cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA) if f < 1 else img
    if work.ndim == 2:
        work = cv2.cvtColor(work, cv2.COLOR_GRAY2BGR)
    try:
        boxes, _ = eng.text_detector(work)
        if boxes is None or len(boxes) < 2:
            return False
        crops = eng.get_crop_img_list(work, eng.sorted_boxes(boxes))
        _imgs, res, _t = eng.text_cls(crops)
    except Exception:
        return False
    flipped = sum(float(sc) for lab, sc in res if str(lab) == "180")
    upright = sum(float(sc) for lab, sc in res if str(lab) == "0")
    return flipped > 1.3 * upright and flipped >= 2.0
