"""Fake 'phone photos of paper', with a known answer, so the scanner can be measured."""
import random
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORDS = "the quick brown fox jumps over lazy dog invoice total amount payment received thank you meeting agenda budget report summary quarter revenue customer service delivery address contract signed".split()


def font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default()


def make_page(w=1240, h=1754, seed=0, size=34):
    rnd = random.Random(seed)
    im = Image.new("RGB", (w, h), (252, 251, 247))
    d = ImageDraw.Draw(im)
    f = font(size)
    y = 140
    lines = []
    while y < h - 160:
        t = rnd.choice(WORDS)
        for _ in range(rnd.randint(4, 8)):
            nxt = t + " " + rnd.choice(WORDS)
            if d.textlength(nxt, font=f) > w - 260:
                break
            t = nxt
        d.text((120, y), t, fill=(25, 25, 30), font=f)
        lines.append(t)
        y += int(size * 1.9)
    return np.array(im)[:, :, ::-1].copy(), lines


def backgrounds(kind, w, h, rnd):
    if kind == "wood":
        x = np.linspace(0, 30, w)[None, :] + rnd.random() * 10
        g = 110 + 25 * np.sin(x * 3.1) + np.random.RandomState(1).randn(h, 1) * 6
        bg = np.dstack([g * 0.75, g * 0.9, g * 1.15])
    elif kind == "white":
        bg = np.full((h, w, 3), 232, np.float32) + np.random.RandomState(2).randn(h, w, 1) * 2
    elif kind == "dark":
        bg = np.full((h, w, 3), 38, np.float32)
    else:
        bg = np.full((h, w, 3), 140, np.float32)
    return np.clip(bg, 0, 255).astype(np.uint8)


def photograph(page, seed=0, bg="wood", shadow=True, out=(1600, 1200), tilt=0.12, noise=6, blur=1.0):
    """Returns (photo, true_corners tl,tr,br,bl)."""
    rnd = random.Random(seed)
    H, W = page.shape[:2]
    ow, oh = out
    scale = min(ow, oh) * 0.8 / max(W, H) * 1.15
    pw, ph = W * scale, H * scale
    cx, cy = ow / 2 + rnd.uniform(-60, 60), oh / 2 + rnd.uniform(-40, 40)
    ang = np.radians(rnd.uniform(-25, 25))
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    base = np.float32([[-pw / 2, -ph / 2], [pw / 2, -ph / 2], [pw / 2, ph / 2], [-pw / 2, ph / 2]])
    c, s = np.cos(ang), np.sin(ang)
    R = np.float32([[c, -s], [s, c]])
    dst = base @ R.T
    dst += np.float32([[rnd.uniform(-1, 1) * tilt * pw * 0.35, rnd.uniform(-1, 1) * tilt * ph * 0.2] for _ in range(4)])
    # shrink so the whole page (with margin) stays inside the photo
    ext = np.abs(dst).max(axis=0)
    k = min(1.0, (ow / 2 * 0.93) / ext[0], (oh / 2 * 0.93) / ext[1])
    dst = dst * k
    dst += np.float32([ow / 2, oh / 2])
    M = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    bgi = backgrounds(bg, ow, oh, rnd)
    warped = cv2.warpPerspective(page, M, (ow, oh), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT)
    mask = cv2.warpPerspective(np.full((H, W), 255, np.uint8), M, (ow, oh))
    # light falloff over the page + optional hand shadow
    yy, xx = np.mgrid[0:oh, 0:ow].astype(np.float32)
    light = 1.0 - 0.28 * (xx / ow) - 0.12 * (yy / oh)
    if shadow:
        sx, sy = rnd.uniform(0.2, 0.8) * ow, rnd.uniform(0.2, 0.8) * oh
        r = rnd.uniform(0.18, 0.3) * ow
        light *= 1 - 0.42 * np.exp(-(((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * r * r)))
    m3 = (mask.astype(np.float32) / 255)[..., None]
    # a thin soft shadow under the page edge
    edge = cv2.GaussianBlur(mask, (0, 0), 9).astype(np.float32) / 255
    bgi = (bgi.astype(np.float32) * (1 - 0.25 * (edge * (1 - mask / 255.0)))[..., None])
    img = (warped.astype(np.float32) * m3 + bgi * (1 - m3)) * light[..., None]
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    img += np.random.RandomState(seed).randn(*img.shape) * noise
    img = np.clip(img, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return cv2.imdecode(enc, 1), dst.astype(np.float32)


def quad_iou(a, b, shape):
    ma = np.zeros(shape[:2], np.uint8)
    mb = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(ma, [np.round(a).astype(np.int32)], 1)
    cv2.fillPoly(mb, [np.round(b).astype(np.int32)], 1)
    i = (ma & mb).sum()
    u = (ma | mb).sum()
    return i / max(u, 1)
