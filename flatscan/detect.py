"""Finding the sheet of paper in a photo.

Two independent ways are tried and the more convincing one wins:
  * edges: the outline of the paper is a big four-sided shape in the picture's edges;
  * brightness: paper is usually brighter and less colourful than the table under it.
If neither finds a believable page, the whole picture is used and the confidence is 0 (the window then asks you to check the corners).
"""
import cv2
import numpy as np

WORK = 900          # the search runs on a copy this big (long side), then the result is scaled back


def order_corners(pts):
    """Four points -> top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).reshape(4)
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], np.float32)


def quad_area(q):
    x, y = q[:, 0], q[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _is_convex(q):
    return cv2.isContourConvex(q.reshape(-1, 1, 2).astype(np.float32))


def _angles_ok(q, tol=38):
    """Every corner of a photographed rectangle stays reasonably close to 90 degrees."""
    for i in range(4):
        a, b, c = q[i - 1], q[i], q[(i + 1) % 4]
        v1, v2 = a - b, c - b
        cosv = abs(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
        if cosv > np.sin(np.radians(tol)):
            return False
    return True


def _quad_from_contour(cnt):
    hull = cv2.convexHull(cnt)
    peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.01, 0.08, 15):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            return order_corners(ap.reshape(4, 2))
    rect = cv2.minAreaRect(hull)                                  # not four-sided: the tightest tilted rectangle
    return order_corners(cv2.boxPoints(rect))


def _score(q, shape, edge_strength=1.0):
    h, w = shape
    area = quad_area(q) / float(h * w)
    if area < 0.12 or area > 0.985 or not _is_convex(q) or not _angles_ok(q):
        return 0.0
    # a quad that touches the picture's border on every side is probably the picture itself
    margin = np.min(np.concatenate([q[:, 0], w - q[:, 0], q[:, 1], h - q[:, 1]]))
    touch = 0.3 if margin < 0.012 * min(h, w) else 1.0
    return float(min(1.0, area * 1.25) * touch * edge_strength)


def _by_edges(gray):
    h, w = gray.shape
    blur = cv2.bilateralFilter(gray, 7, 40, 7)
    med = float(np.median(blur))
    best, best_s = None, 0.0
    # low-contrast pass: remove the slow lighting change, stretch, then look for faint edges (white paper on a white desk)
    flat = gray.astype(np.float32) - cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 40)
    flat = cv2.normalize(flat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    flat = cv2.GaussianBlur(flat, (0, 0), 2.0)
    maps = [cv2.Canny(blur, lo, hi) for lo, hi in ((0.5 * med, 1.2 * med), (0.25 * med, 0.7 * med), (30, 90))]
    maps += [cv2.Canny(flat, 6, 18), cv2.Canny(flat, 10, 30)]
    for edges in maps:
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
        cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:6]:
            if cv2.contourArea(c) < 0.1 * h * w:
                continue
            q = _quad_from_contour(c)
            s = _score(q, gray.shape, 0.55 + 0.45 * _outline_on_edges(q, edges))
            if s > best_s:
                best, best_s = q, s
    return best, best_s


def _outline_on_edges(q, edges):
    hit = tot = 0
    near = cv2.dilate(edges, np.ones((7, 7), np.uint8))
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        n = int(max(abs(b - a)) // 3) + 2
        for t in np.linspace(0, 1, n):
            x, y = (a + (b - a) * t).round().astype(int)
            if 0 <= x < near.shape[1] and 0 <= y < near.shape[0]:
                tot += 1
                hit += near[y, x] > 0
    return hit / max(tot, 1)


def _by_brightness(bgr, support=None):
    h, w = bgr.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (0, 0), 3), cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (0, 0), 3), cv2.COLOR_BGR2HSV)
    best, best_s = None, 0.0
    for key in (lab[..., 0], lab[..., 0] - 0.6 * np.hypot(lab[..., 1] - 128, lab[..., 2] - 128), 255.0 - hsv[..., 1].astype(np.float32)):
        k8 = cv2.normalize(key, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        t, _ = cv2.threshold(k8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        for off in (0, -12, 12):
            mask = (k8 > t + off).astype(np.uint8) * 255
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))   # text and print do not make holes
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            c = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(c) < 0.1 * h * w:
                continue
            q = _quad_from_contour(c)
            fill = cv2.contourArea(c) / max(quad_area(q), 1.0)           # a page fills its four-sided outline
            strength = min(1.0, fill) ** 2 * 0.9
            if support is not None:                                       # the outline must also lie on real (even faint) edges
                strength *= 0.35 + 0.65 * _outline_on_edges(q, support)
            s = _score(q, (h, w), strength)
            if s > best_s:
                best, best_s = q, s
    return best, best_s


def find_page(bgr):
    """Returns (corners [4,2] float32 in the picture's own pixels, confidence 0..1, how)."""
    h, w = bgr.shape[:2]
    f = min(1.0, WORK / max(h, w))
    small = cv2.resize(bgr, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA) if f < 1 else bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    cands = []
    q, s = _by_edges(gray)
    if q is not None:
        cands.append((s, q, "edges"))
    flat = gray.astype(np.float32) - cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 40)
    flat = cv2.GaussianBlur(cv2.normalize(flat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), (0, 0), 2.0)
    support = cv2.Canny(flat, 8, 24)
    q, s = _by_brightness(small, support)
    if q is not None:
        cands.append((s, q, "brightness"))
    if cands:
        s, q, how = max(cands, key=lambda c: c[0])
        if s >= 0.35:
            q = refine_corners(gray, q)
            return (q / f).astype(np.float32), float(min(1.0, s)), how
    m = 0.02
    full = np.array([[m * w, m * h], [(1 - m) * w, m * h], [(1 - m) * w, (1 - m) * h], [m * w, (1 - m) * h]], np.float32)
    return full, 0.0, "whole picture"


def refine_corners(gray, q):
    """Nudges each corner to the nearest strong corner of the picture, when one is close (a few pixels)."""
    pts = cv2.goodFeaturesToTrack(gray, 200, 0.02, 8)
    if pts is None:
        return q
    pts = pts.reshape(-1, 2)
    out = q.copy()
    for i, p in enumerate(q):
        d = np.hypot(*(pts - p).T)
        j = d.argmin()
        if d[j] < max(gray.shape) * 0.012:
            out[i] = pts[j]
    return out if _is_convex(out) else q
