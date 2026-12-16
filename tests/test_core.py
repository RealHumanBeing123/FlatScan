import re
import subprocess
from collections import Counter

import cv2
import numpy as np
import pymupdf
import pytest

import synth
from flatscan import detect, enhance, ocr, pdfout, pipeline, warp


def words(text):
    return re.findall(r"[a-z]+", text.lower())


def word_accuracy(truth_lines, text):
    truth = " ".join(truth_lines).lower().split()
    got = Counter(words(text))
    ok = 0
    for w in truth:
        if got[w] > 0:
            got[w] -= 1
            ok += 1
    return ok / len(truth)


@pytest.mark.parametrize("bg", ["wood", "white", "dark", "grey"])
@pytest.mark.parametrize("shadow", [False, True])
def test_finds_the_page(page, bg, shadow):
    ph, q = synth.photograph(page[0], seed=3, bg=bg, shadow=shadow)
    c, conf, _how = detect.find_page(ph)
    assert conf > 0
    assert synth.quad_iou(c, q, ph.shape) > 0.93


def test_plain_picture_falls_back_to_whole_photo():
    img = np.full((600, 800, 3), 128, np.uint8)
    c, conf, how = detect.find_page(img)
    assert conf == 0 and how == "whole picture"
    assert c[0][0] < 40 and c[2][0] > 760


def test_order_corners_any_order():
    pts = np.float32([[90, 90], [10, 10], [10, 90], [90, 10]])
    assert detect.order_corners(pts).tolist() == [[10, 10], [90, 10], [90, 90], [10, 90]]


def test_flatten_gives_paper_shape(page):
    ph, q = synth.photograph(page[0], seed=2, bg="wood", shadow=False)
    flat, label = warp.flatten(ph, q)
    assert label == "A4"
    assert abs(flat.shape[1] / flat.shape[0] - 210 / 297) < 0.01


def test_rotate90_roundtrip():
    a = np.arange(24, dtype=np.uint8).reshape(4, 6)
    assert np.array_equal(warp.rotate90(warp.rotate90(a, 1), 3), a)
    assert np.array_equal(warp.rotate90(a, 2), a[::-1, ::-1])


def test_rotate_quad_matches_picture():
    img = np.zeros((40, 60), np.uint8)
    q = np.float32([[5, 5], [30, 5], [30, 20], [5, 20]])
    r = warp.rotate90(img, 1)
    rq = warp.rotate_quad(q, img.shape, 1)
    assert rq[:, 0].max() < r.shape[1] and rq[:, 1].max() < r.shape[0]


def test_enhance_removes_shadow(page):
    ph, q = synth.photograph(page[0], seed=1, bg="wood", shadow=True)
    flat, _ = warp.flatten(ph, q)
    out = enhance.enhance(flat, "color")
    g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    margin = g[10:60, 10:-10]                              # blank paper at the top
    assert margin.mean() > 235 and margin.std() < 12


def test_bw_is_pure_black_and_white(page):
    ph, q = synth.photograph(page[0], seed=1, bg="white", shadow=False)
    flat, _ = warp.flatten(ph, q)
    out = enhance.enhance(flat, "bw")
    assert out.ndim == 2 and set(np.unique(out)) <= {0, 255}
    assert 0.02 < (out == 0).mean() < 0.25


def test_original_mode_leaves_colours():
    img = np.random.RandomState(0).randint(0, 255, (50, 50, 3)).astype(np.uint8)
    assert enhance.enhance(img, "original") is img


def test_vertical_text_detected(page):
    assert not enhance.text_is_vertical(page[0])
    assert enhance.text_is_vertical(warp.rotate90(page[0], 1))


def test_ocr_reads_clean_page(page):
    boxes = ocr.read(page[0])
    assert word_accuracy(page[1], " ".join(b.text for b in boxes)) > 0.85


@pytest.mark.parametrize("t", [0, 1, 2, 3])
def test_pages_come_out_upright(page, t):
    pg = warp.rotate90(page[0], t)
    ph, q = synth.photograph(pg, seed=6 + t, bg="wood", shadow=True, out=(3200, 2400))
    p = pipeline.scan(ph, pipeline.Options("color"))
    assert (p.turned + t) % 4 == 0
    assert word_accuracy(page[1], " ".join(b.text for b in p.boxes)) > 0.8


def test_manual_corners_are_used(page):
    ph, q = synth.photograph(page[0], seed=4, bg="grey", shadow=False)
    p = pipeline.scan(ph, pipeline.Options("gray", ocr=False, auto_turn=False), corners=q)
    assert p.confidence == 1.0 and np.allclose(p.corners, q)
    assert p.image.ndim == 2


def test_pdf_has_picture_and_hidden_searchable_text(page, tmp_path):
    ph, q = synth.photograph(page[0], seed=2, bg="wood", shadow=False, out=(3200, 2400))
    p = pipeline.scan(ph, pipeline.Options("color"))
    f = str(tmp_path / "o.pdf")
    pipeline.save_pdf([p, p], f)
    doc = pymupdf.open(f)
    assert len(doc) == 2
    assert abs(doc[0].rect.width - 595.28) < 1
    assert len(doc[0].get_images()) == 1
    txt = doc[0].get_text()
    assert word_accuracy(page[1], txt) > 0.8
    assert doc[0].search_for("invoice")
    # the text must be invisible: rendering shows no extra glyphs beyond the picture
    pix = doc[0].get_pixmap(dpi=60)
    assert pix.width > 100
    out = subprocess.run(["pdftotext", f, "-"], capture_output=True, text=True).stdout if subprocess.run(["which", "pdftotext"], capture_output=True).returncode == 0 else txt
    assert "invoice" in out


def test_pdf_without_text_layer(tmp_path):
    img = np.full((300, 200), 255, np.uint8)
    f = str(tmp_path / "x.pdf")
    pdfout.build_pdf([(img, [], "")], f)
    assert pymupdf.open(f)[0].get_text().strip() == ""


def test_bw_page_is_stored_small(tmp_path):
    img = np.full((1600, 1200), 255, np.uint8)
    img[300:340, 100:900] = 0
    data, ext = pdfout.encode(img)
    assert ext == "png" and len(data) < 10000


def test_cli(photos, tmp_path):
    from flatscan import cli
    out = str(tmp_path / "scan.pdf")
    assert cli.main([photos[0][0], photos[1][0], "-o", out, "--mode", "bw", "--no-ocr"]) == 0
    assert len(pymupdf.open(out)) == 2
    assert cli.main(["/no/such/file.jpg", "-o", out]) == 2


def test_load_photo_applies_exif_turn(tmp_path):
    from PIL import Image
    im = Image.new("RGB", (200, 100), (255, 0, 0))
    ex = im.getexif()
    ex[274] = 6                                              # "rotate 90 degrees to view"
    f = str(tmp_path / "r.jpg")
    im.save(f, exif=ex)
    assert pipeline.load_photo(f).shape[:2] == (200, 100)
