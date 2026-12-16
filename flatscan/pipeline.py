"""One photo in, one clean page out (plus its recognised text)."""
import os
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import detect, enhance, ocr as ocrmod, pdfout, warp

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
MAX_PHOTO = 4200          # photos bigger than this (long side) are shrunk on loading: keeps memory sane


def load_photo(path):
    """Opens a photo as BGR, with the phone's rotation flag applied."""
    im = Image.open(path)
    im = ImageOps.exif_transpose(im).convert("RGB")
    if max(im.size) > MAX_PHOTO:
        im.thumbnail((MAX_PHOTO, MAX_PHOTO), Image.LANCZOS)
    return np.array(im)[:, :, ::-1].copy()


@dataclass
class Options:
    mode: str = "color"
    straighten: bool = False       # level slightly crooked text lines (cosmetic; off by default, it can slightly hurt reading)
    auto_turn: bool = True         # turn sideways / upside-down pages upright
    ocr: bool = True               # make the text searchable
    paper: str = "auto"            # auto, A4, Letter, ...
    sharpen: bool = True


@dataclass
class Page:
    image: np.ndarray
    boxes: list = field(default_factory=list)
    paper: str = ""
    corners: np.ndarray = None
    confidence: float = 0.0
    turned: int = 0
    skew: float = 0.0


def find_corners(photo):
    return detect.find_page(photo)


def scan(photo, opt=None, corners=None, turn=0):
    """photo: BGR. corners: four points (tl,tr,br,bl) or None to find them. turn: extra clockwise quarter turns."""
    opt = opt or Options()
    conf = 1.0
    if corners is None:
        corners, conf, _how = detect.find_page(photo)
    corners = np.asarray(corners, np.float32)
    flat, label = warp.flatten(photo, corners, snap=(opt.paper == "auto"))
    if opt.paper not in ("auto", ""):
        label = opt.paper
    img = enhance.enhance(flat, opt.mode, opt.sharpen)
    boxes, turned, skew = [], 0, 0.0
    if turn:
        img = warp.rotate90(img, turn)
        turned = turn % 4
    # sideways pages: lines run up and down, so turn a quarter, then check whether it is now upside down
    if opt.auto_turn and enhance.text_is_vertical(img):
        img = warp.rotate90(img, 1)
        turned = (turned + 1) % 4
    if opt.auto_turn and ocrmod.upside_down(img):
        img = warp.rotate90(img, 2)
        turned = (turned + 2) % 4
    if opt.straighten:
        skew = enhance.estimate_skew(img)
        if skew:
            fill = 255 if img.ndim == 2 else (255, 255, 255)
            img = enhance.rotate_small(img, skew, fill)
    if opt.paper == "auto":
        label = warp.snap_to_paper(img.shape[1], img.shape[0])[1]
    if opt.ocr:
        boxes = ocrmod.read(img)
    return Page(img, boxes, label if isinstance(label, str) else "", corners, conf, turned, skew)


def save_pdf(pages, path, title="Scan"):
    return pdfout.build_pdf([(p.image, p.boxes, p.paper) for p in pages], path, title)


def save_images(pages, folder, stem="page", fmt="png"):
    os.makedirs(folder, exist_ok=True)
    out = []
    for i, p in enumerate(pages, 1):
        f = os.path.join(folder, f"{stem}-{i:02d}.{fmt}")
        cv2.imwrite(f, p.image) if fmt != "jpg" else cv2.imwrite(f, p.image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        out.append(f)
    return out
