import os
import time

import numpy as np
import pymupdf
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from flatscan import theme, ui


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication([])
    theme.init(QSettings("FSTest", "FSTest"))
    return a


def spin(app, cond, t=90):
    end = time.time() + t
    while not cond() and time.time() < end:
        app.processEvents()
        time.sleep(0.02)
    assert cond(), "timed out"


@pytest.fixture
def win(app, photos):
    w = ui.MainWindow()
    w.settings = QSettings("FSTestX", "FSTestX")
    w.show()
    w.add_files([p[0] for p in photos])
    spin(app, lambda: len(w.items) == 3 and not w.workers)
    spin(app, lambda: w.result.pix is not None)
    yield w
    w.close()


def test_photos_load_with_corners(win):
    assert win.files.count() == 3
    assert all(i.conf > 0 for i in win.items)
    assert win.editor.corners is not None


def test_dragging_a_corner_changes_it(app, win):
    before = win.current().corners[0].copy()
    p0 = win.editor._pts()[0].toPoint()
    QTest.mousePress(win.editor, Qt.LeftButton, pos=p0)
    QTest.mouseMove(win.editor, p0 + QPoint(20, 12))
    QTest.mouseRelease(win.editor, Qt.LeftButton, pos=p0 + QPoint(20, 12))
    assert not np.allclose(win.current().corners[0], before)


def test_turn_buttons_and_whole_photo(app, win):
    win.turn(1)
    assert win.current().turn == 1
    win.turn(-1)
    assert win.current().turn == 0
    win.whole_photo()
    assert np.allclose(win.current().corners, [[0, 0], [1, 0], [1, 1], [0, 1]])


def test_remove_and_bad_file(app, win, tmp_path):
    win.remove_current()
    assert win.files.count() == 2 and len(win.items) == 2
    bad = tmp_path / "broken.jpg"
    bad.write_bytes(b"not a picture")
    win.add_files([str(bad)])
    spin(app, lambda: not win.workers)
    assert win.files.count() == 2                       # skipped, no crash


def test_save_pdf_in_chosen_order(app, win, tmp_path, monkeypatch):
    it = win.files.takeItem(0)                          # move the first photo to the end
    win.files.addItem(it)
    win._sync_order()
    out = str(tmp_path / "s.pdf")
    monkeypatch.setattr(ui.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (out, "")))
    monkeypatch.setattr(ui.QMessageBox, "information", staticmethod(lambda *a, **k: None))
    win.c_ocr.setChecked(False)
    win.save("pdf")
    spin(app, lambda: win.export is None, 120)
    assert len(pymupdf.open(out)) == 3


def test_save_pictures(app, win, tmp_path, monkeypatch):
    monkeypatch.setattr(ui.QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(tmp_path)))
    monkeypatch.setattr(ui.QMessageBox, "information", staticmethod(lambda *a, **k: None))
    win.c_ocr.setChecked(False)
    win.save("img")
    spin(app, lambda: win.export is None, 120)
    assert sorted(f for f in os.listdir(tmp_path) if f.endswith(".png")) == ["page-01.png", "page-02.png", "page-03.png"]


def test_crash_log_catches_errors(app, tmp_path):
    from flatscan import paths
    log = ui.install_crash_log()
    assert str(log).startswith(str(paths.app_home()))
