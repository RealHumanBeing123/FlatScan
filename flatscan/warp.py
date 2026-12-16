"""Flattening the page: perspective correction to a straight, upright rectangle."""
import cv2
import numpy as np

# width : height of the common paper sizes (portrait)
PAPERS = {"A4": 210 / 297, "Letter": 8.5 / 11, "Legal": 8.5 / 14, "A5": 148 / 210}


def target_size(q, max_side=4000):
    """How big the flattened page should be: the average length of opposite sides keeps the photo's own resolution."""
    tl, tr, br, bl = q
    w = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    h = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    s = min(1.0, max_side / max(w, h, 1))
    return max(16, int(round(w * s))), max(16, int(round(h * s)))


def snap_to_paper(w, h, tolerance=0.06):
    """If the page is within a few percent of a standard paper shape, use that exact shape (stops tiny stretching)."""
    r = w / h
    for name, ratio in PAPERS.items():
        for rr, label in ((ratio, name), (1 / ratio, name)):
            if abs(r - rr) / rr <= tolerance:
                return (w, int(round(w / rr))) if rr < 1 else (int(round(h * rr)), h), label
    return (w, h), ""


def flatten(bgr, q, snap=True):
    w, h = target_size(q)
    label = ""
    if snap:
        (w, h), label = snap_to_paper(w, h)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    m = cv2.getPerspectiveTransform(np.asarray(q, np.float32), dst)
    out = cv2.warpPerspective(bgr, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out, label


def rotate90(img, times):
    """times quarter turns clockwise (negative = anticlockwise)."""
    t = times % 4
    return img if t == 0 else cv2.rotate(img, {1: cv2.ROTATE_90_CLOCKWISE, 2: cv2.ROTATE_180, 3: cv2.ROTATE_90_COUNTERCLOCKWISE}[t])


def rotate_quad(q, shape, times):
    """The corners of a picture after rotate90(picture, times)."""
    h, w = shape[:2]
    q = np.asarray(q, np.float32).copy()
    for _ in range(times % 4):
        q = np.stack([h - 1 - q[:, 1], q[:, 0]], axis=1)       # one clockwise quarter turn
        h, w = w, h
    return q
