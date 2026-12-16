"""Making the flattened page look like a real scan: even light (no shadows), white paper, dark crisp text."""
import cv2
import numpy as np

MODES = (("color", "Colour (cleaned)"), ("gray", "Greyscale"), ("bw", "Black and white"), ("original", "Original colours (only flattened)"))


def _odd(n):
    n = int(n)
    return n if n % 2 else n + 1


def paper_light(img):
    """The light falling on the paper, per pixel: what a blank page would look like here. Text is wiped away (it is thinner than the kernel)."""
    h, w = img.shape[:2]
    f = min(1.0, 700.0 / max(h, w))
    small = cv2.resize(img, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA) if f < 1 else img
    k = _odd(max(9, min(small.shape[:2]) // 22))
    bg = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))       # the brightest paper nearby: removes dark print
    bg = cv2.GaussianBlur(bg, (0, 0), k / 2.0)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    bg = bg.astype(np.float32)
    if bg.ndim == 2:
        bg = bg[..., None]
    # big dark pictures printed on the page must not be lifted to white: the light is never assumed darker than 55% of the paper's own brightness
    p = np.percentile(bg.reshape(-1, bg.shape[-1]).max(axis=1), 90)
    return np.maximum(bg, 0.55 * p)


def flatten_light(img):
    """img (uint8, 2D or 3D) -> float32 0..1, the paper becomes 1.0 everywhere."""
    x = img.astype(np.float32)
    if x.ndim == 2:
        x = x[..., None]
    out = np.clip(x / paper_light(img), 0, 1.0)
    return out[..., 0] if img.ndim == 2 else out


def _levels(x, black_pct=0.5, white=0.93, gamma=1.0):
    """Stretches so that ink gets a real black and anything nearly white becomes white."""
    g = x if x.ndim == 2 else x.mean(axis=2)
    lo = float(np.percentile(g, black_pct))
    lo = min(lo, 0.6)
    y = np.clip((x - lo) / max(white - lo, 0.05), 0, 1)
    return y ** gamma if gamma != 1.0 else y


def _unsharp(img8, amount=0.7, sigma=1.1):
    blur = cv2.GaussianBlur(img8, (0, 0), sigma)
    return cv2.addWeighted(img8, 1 + amount, blur, -amount, 0)


def _remove_specks(bw255, min_area):
    """bw255: text is 0, paper is 255. Removes ink blobs smaller than min_area pixels (dust)."""
    inv = (bw255 == 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    small = np.where(st[:, cv2.CC_STAT_AREA] < min_area)[0]
    small = small[small != 0]
    if len(small):
        bw255[np.isin(lab, small)] = 255
    return bw255


def enhance(bgr, mode="color", sharpen=True):
    """bgr (flattened page) -> image in the chosen mode (uint8: 3 channels for colour, 1 for the rest)."""
    if mode == "original":
        return bgr
    if mode == "gray" or mode == "bw":
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        x = flatten_light(g)
        if mode == "gray":
            y = (_levels(x, gamma=1.15) * 255).astype(np.uint8)
            return _unsharp(y) if sharpen else y
        g8 = (np.clip(x, 0, 1) * 255).astype(np.uint8)
        block = _odd(max(25, min(g8.shape) // 24))
        local = cv2.adaptiveThreshold(g8, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 14)
        bw = np.where((local == 0) & (g8 < 205), 0, 255).astype(np.uint8)
        return _remove_specks(bw, max(3, g8.size // 600000))
    x = flatten_light(bgr)
    y = _levels(x, gamma=1.1)
    out = (y * 255 + 0.5).astype(np.uint8)
    return _unsharp(out, 0.6) if sharpen else out


# ------------------------------------------------------------------ straightening the text lines
def _ink(gray, width=900):
    h, w = gray.shape
    f = min(1.0, width / w)
    g = cv2.resize(gray, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA) if f < 1 else gray
    g = cv2.GaussianBlur(g, (0, 0), 0.8)
    _t, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return b


def estimate_skew(img, limit=6.0):
    """Angle in degrees (to rotate by, anticlockwise positive) that makes the text lines horizontal. 0 when not sure."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    b = _ink(gray)
    if b.mean() / 255 < 0.004:
        return 0.0
    h, w = b.shape
    c = (w / 2, h / 2)

    def score(a):
        m = cv2.getRotationMatrix2D(c, a, 1.0)
        r = cv2.warpAffine(b, m, (w, h), flags=cv2.INTER_LINEAR)
        prof = r.sum(axis=1).astype(np.float64)
        return float(np.sum(np.diff(prof) ** 2))
    coarse = np.arange(-limit, limit + 1e-6, 0.5)
    s = [score(a) for a in coarse]
    a0 = float(coarse[int(np.argmax(s))])
    fine = np.arange(a0 - 0.5, a0 + 0.5 + 1e-6, 0.1)
    sf = [score(a) for a in fine]
    best = float(fine[int(np.argmax(sf))])
    base = score(0.0)
    return best if max(sf) > base * 1.04 and abs(best) >= 0.7 else 0.0


def rotate_small(img, angle, fill):
    if abs(angle) < 0.05:
        return img
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)


def text_is_vertical(img):
    """True when the text lines run up/down instead of left/right (the page was photographed turned by a quarter)."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    b = _ink(gray, 800)
    if b.mean() / 255 < 0.004:
        return False
    rows = b.sum(axis=1).astype(np.float64)
    cols = b.sum(axis=0).astype(np.float64)
    return np.var(cols) > 1.25 * np.var(rows)
