"""The FlatScan window."""
import os
import sys
import threading
import traceback

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QSettings, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QDesktopServices, QIcon, QImage, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox,
                               QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QProgressBar,
                               QPushButton, QSplitter, QVBoxLayout, QWidget)

from . import __version__, detect, enhance, paths, pipeline, theme

ORG = "FlatScan"
PREVIEW_SIDE = 1500
PAPERS = ("auto", "A4", "Letter", "Legal", "A5")
MODE_LABELS = [(k, v) for k, v in enhance.MODES]


def to_qimage(img):
    """BGR or grey numpy picture -> QImage (a private copy, so numpy can free its memory)."""
    img = np.ascontiguousarray(img)
    h, w = img.shape[:2]
    if img.ndim == 2:
        q = QImage(img.data, w, h, w, QImage.Format.Format_Grayscale8)
    else:
        rgb = np.ascontiguousarray(img[:, :, ::-1])
        q = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888)
        return q.copy()
    return q.copy()


class Item:
    """One photo in the list."""

    def __init__(self, path, small, corners, conf, size):
        self.path, self.small, self.corners, self.conf, self.size = path, small, corners, conf, size   # corners are 0..1 fractions of the photo
        self.turn = 0

    def corners_px(self, shape):
        h, w = shape[:2]
        return (self.corners * np.float32([w, h])).astype(np.float32)


class LoadWorker(QThread):
    loaded = Signal(object)       # Item
    failed = Signal(str, str)

    def __init__(self, files):
        super().__init__()
        self.files = files

    def run(self):
        for f in self.files:
            try:
                photo = pipeline.load_photo(f)
                h, w = photo.shape[:2]
                s = min(1.0, PREVIEW_SIDE / max(h, w))
                small = cv2.resize(photo, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else photo
                c, conf, _how = detect.find_page(small)
                sh, sw = small.shape[:2]
                self.loaded.emit(Item(f, small, c / np.float32([sw, sh]), conf, (w, h)))
            except Exception as e:           # a damaged or unsupported picture must not stop the others
                self.failed.emit(f, str(e))


class PreviewWorker(QThread):
    ready = Signal(object, int)

    def __init__(self, small, corners, turn, opt, gen):
        super().__init__()
        self.small, self.corners, self.turn, self.opt, self.gen = small, corners, turn, opt, gen

    def run(self):
        try:
            p = pipeline.scan(self.small, self.opt, self.corners, self.turn)
            self.ready.emit(p.image, self.gen)
        except Exception:
            self.ready.emit(None, self.gen)


class ExportWorker(QThread):
    step = Signal(int, int, str)
    done = Signal(str, list)      # where it went, problems

    def __init__(self, items, opt, kind, target):
        super().__init__()
        self.items, self.opt, self.kind, self.target = items, opt, kind, target
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        pages, bad = [], []
        n = len(self.items)
        for i, it in enumerate(self.items, 1):
            if self._stop:
                self.done.emit("", ["Stopped."])
                return
            self.step.emit(i, n, os.path.basename(it.path))
            try:
                photo = pipeline.load_photo(it.path)
                pages.append(pipeline.scan(photo, self.opt, it.corners_px(photo.shape), it.turn))
            except Exception as e:
                bad.append(f"{os.path.basename(it.path)}: {e}")
        if not pages:
            self.done.emit("", bad or ["Nothing to save."])
            return
        try:
            if self.kind == "pdf":
                pipeline.save_pdf(pages, self.target)
                self.done.emit(self.target, bad)
            else:
                pipeline.save_images(pages, self.target)
                self.done.emit(self.target, bad)
        except Exception as e:
            self.done.emit("", bad + [f"Could not save: {e}"])


class PageView(QWidget):
    """Shows a picture; with handles=True the four corners can be dragged."""
    changed = Signal()
    finished = Signal()

    def __init__(self, handles=False):
        super().__init__()
        self.handles = handles
        self.pix = None
        self.corners = None            # 4x2 fractions
        self.drag = -1
        self.setMinimumSize(260, 260)
        self.setMouseTracking(handles)

    def set_image(self, img, corners=None):
        self.pix = QPixmap.fromImage(to_qimage(img)) if img is not None else None
        self.corners = None if corners is None else np.array(corners, np.float32)
        self.update()

    def _rect(self):
        if not self.pix:
            return 0, 0, 1, 1
        s = min((self.width() - 20) / self.pix.width(), (self.height() - 20) / self.pix.height())
        w, h = self.pix.width() * s, self.pix.height() * s
        return (self.width() - w) / 2, (self.height() - h) / 2, w, h

    def _pts(self):
        x, y, w, h = self._rect()
        return [QPointF(x + c[0] * w, y + c[1] * h) for c in self.corners]

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), self.palette().alternateBase())
        if not self.pix:
            p.setPen(self.palette().text().color())
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Nothing to show yet")
            return
        x, y, w, h = self._rect()
        p.drawPixmap(int(x), int(y), int(w), int(h), self.pix)
        if self.handles and self.corners is not None:
            pts = self._pts()
            p.setPen(QPen(QColor(0, 160, 255), 2))
            p.setBrush(QColor(0, 160, 255, 40))
            p.drawPolygon(QPolygonF(pts))
            p.setBrush(QColor(255, 255, 255))
            for q in pts:
                p.drawEllipse(q, 8, 8)

    def mousePressEvent(self, e):
        if not (self.handles and self.corners is not None and self.pix):
            return
        pts = self._pts()
        d = [(q - e.position()).manhattanLength() for q in pts]
        i = int(np.argmin(d))
        if d[i] < 40:
            self.drag = i

    def mouseMoveEvent(self, e):
        if self.drag < 0:
            return
        x, y, w, h = self._rect()
        fx = min(1.0, max(0.0, (e.position().x() - x) / w))
        fy = min(1.0, max(0.0, (e.position().y() - y) / h))
        self.corners[self.drag] = (fx, fy)
        self.update()
        self.changed.emit()

    def mouseReleaseEvent(self, _e):
        if self.drag >= 0:
            self.drag = -1
            self.finished.emit()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = QSettings(ORG, ORG)
        self.setWindowTitle(f"FlatScan {__version__}")
        self.resize(1250, 780)
        self.setAcceptDrops(True)
        self.items = []
        self.workers = []
        self.preview_gen = 0
        self.preview_busy = False
        self.preview_again = False
        self.export = None
        self._build()
        self._menus()
        self.timer = QTimer(self, singleShot=True, interval=180)
        self.timer.timeout.connect(self.refresh_preview)
        self.update_buttons()

    # ---------------------------------------------------------------- layout
    def _build(self):
        s = self.settings
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.addWidget(QLabel("<b>Photos</b> (drag to reorder, or drop pictures here)"))
        self.files = QListWidget()
        self.files.setIconSize(QSize(64, 64))
        self.files.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.files.currentRowChanged.connect(self.select)
        self.files.model().rowsMoved.connect(self.reordered)
        lv.addWidget(self.files, 1)
        row = QHBoxLayout()
        self.b_add = QPushButton("Add photos…")
        self.b_add.clicked.connect(self.add_dialog)
        self.b_rm = QPushButton("Remove")
        self.b_rm.clicked.connect(self.remove_current)
        row.addWidget(self.b_add)
        row.addWidget(self.b_rm)
        lv.addLayout(row)
        row = QHBoxLayout()
        self.b_ccw = QPushButton("⟲ Turn left")
        self.b_ccw.clicked.connect(lambda: self.turn(-1))
        self.b_cw = QPushButton("Turn right ⟳")
        self.b_cw.clicked.connect(lambda: self.turn(1))
        row.addWidget(self.b_ccw)
        row.addWidget(self.b_cw)
        lv.addLayout(row)

        mid = QWidget()
        mv = QVBoxLayout(mid)
        self.hint = QLabel("<b>Your photo</b> - drag the four blue circles onto the corners of the paper")
        mv.addWidget(self.hint)
        self.editor = PageView(handles=True)
        self.editor.changed.connect(self.timer_start)
        self.editor.finished.connect(self.corners_changed)
        mv.addWidget(self.editor, 1)
        row = QHBoxLayout()
        self.b_find = QPushButton("Find the page again")
        self.b_find.clicked.connect(self.find_again)
        self.b_whole = QPushButton("Use the whole photo")
        self.b_whole.clicked.connect(self.whole_photo)
        row.addWidget(self.b_find)
        row.addWidget(self.b_whole)
        mv.addLayout(row)

        right = QWidget()
        rv = QVBoxLayout(right)
        rv.addWidget(QLabel("<b>Result</b> (preview)"))
        self.result = PageView()
        rv.addWidget(self.result, 1)
        box = QGroupBox("How it should look")
        form = QFormLayout(box)
        self.mode = QComboBox()
        for k, v in MODE_LABELS:
            self.mode.addItem(v, k)
        self.mode.setCurrentIndex(max(0, self.mode.findData(s.value("mode", "color"))))
        self.mode.currentIndexChanged.connect(self.options_changed)
        form.addRow("Look:", self.mode)
        self.paper = QComboBox()
        self.paper.addItems(PAPERS)
        self.paper.setCurrentText(s.value("paper", "auto"))
        self.paper.setToolTip("auto: pages that look like A4 / Letter get exactly that shape")
        self.paper.currentIndexChanged.connect(self.options_changed)
        form.addRow("Paper size:", self.paper)
        self.c_turn = QCheckBox("Turn sideways / upside-down pages upright")
        self.c_turn.setChecked(s.value("auto_turn", True, bool))
        self.c_turn.toggled.connect(self.options_changed)
        self.c_ocr = QCheckBox("Make the text searchable (takes a few seconds per page)")
        self.c_ocr.setChecked(s.value("ocr", True, bool))
        self.c_ocr.toggled.connect(self.options_changed)
        self.c_straight = QCheckBox("Also level slightly crooked lines (cosmetic)")
        self.c_straight.setChecked(s.value("straighten", False, bool))
        self.c_straight.toggled.connect(self.options_changed)
        form.addRow(self.c_turn)
        form.addRow(self.c_ocr)
        form.addRow(self.c_straight)
        rv.addWidget(box)
        row = QHBoxLayout()
        self.b_pdf = QPushButton("Save as PDF…")
        self.b_pdf.clicked.connect(lambda: self.save("pdf"))
        self.b_img = QPushButton("Save as pictures…")
        self.b_img.clicked.connect(lambda: self.save("img"))
        row.addWidget(self.b_pdf)
        row.addWidget(self.b_img)
        rv.addLayout(row)

        sp = QSplitter()
        sp.addWidget(left)
        sp.addWidget(mid)
        sp.addWidget(right)
        sp.setSizes([260, 500, 480])
        root = QWidget()
        v = QVBoxLayout(root)
        v.addWidget(sp, 1)
        bar = QHBoxLayout()
        self.status = QLabel("Add photos of paper to start.")
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.b_stop = QPushButton("Stop")
        self.b_stop.setVisible(False)
        self.b_stop.clicked.connect(self.stop_export)
        bar.addWidget(self.status, 1)
        bar.addWidget(self.progress, 1)
        bar.addWidget(self.b_stop)
        v.addLayout(bar)
        self.setCentralWidget(root)

    def _menus(self):
        m = self.menuBar().addMenu("&File")
        for text, fn in (("Add photos…", self.add_dialog), ("Save as PDF…", lambda: self.save("pdf")), ("Save as pictures…", lambda: self.save("img"))):
            a = QAction(text, self)
            a.triggered.connect(fn)
            m.addAction(a)
        m.addSeparator()
        q = QAction("Quit", self)
        q.triggered.connect(self.close)
        m.addAction(q)
        theme.add_menu(self, self.settings)
        h = self.menuBar().addMenu("&Help")
        a = QAction("About FlatScan", self)
        a.triggered.connect(self.about)
        h.addAction(a)
        a = QAction("Open the folder with the crash log", self)
        a.triggered.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(paths.app_home()))))
        h.addAction(a)

    def about(self):
        QMessageBox.information(self, "About FlatScan", f"FlatScan {__version__}\n\nTurns photos of paper into straight, clean, searchable PDFs.\nEverything happens on your computer; nothing is uploaded.")

    # ---------------------------------------------------------------- adding photos
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.add_files([u.toLocalFile() for u in e.mimeData().urls()])

    def add_dialog(self):
        exts = " ".join("*" + x for x in pipeline.IMAGE_EXTS)
        files, _ = QFileDialog.getOpenFileNames(self, "Choose photos of paper", self.settings.value("last_dir", ""), f"Pictures ({exts});;All files (*)")
        if files:
            self.settings.setValue("last_dir", os.path.dirname(files[0]))
            self.add_files(files)

    def add_files(self, files):
        out = []
        for f in files:
            if os.path.isdir(f):
                out += [os.path.join(f, n) for n in sorted(os.listdir(f)) if n.lower().endswith(pipeline.IMAGE_EXTS)]
            elif f.lower().endswith(pipeline.IMAGE_EXTS):
                out.append(f)
        if not out:
            return
        self.status.setText(f"Looking for the paper in {len(out)} photo(s)…")
        w = LoadWorker(out)
        w.loaded.connect(self.item_loaded)
        w.failed.connect(lambda f, m: self.status.setText(f"Could not open {os.path.basename(f)}: {m}"))
        w.finished.connect(lambda: self.workers.remove(w) if w in self.workers else None)
        w.finished.connect(lambda: self.status.setText(f"{len(self.items)} photo(s). Check the blue corners, then save."))
        self.workers.append(w)
        w.start()

    def item_loaded(self, it):
        self.items.append(it)
        h, w = it.small.shape[:2]
        t = 64 / max(h, w)
        icon = QIcon(QPixmap.fromImage(to_qimage(cv2.resize(it.small, (max(1, int(w * t)), max(1, int(h * t))), interpolation=cv2.INTER_AREA))))
        li = QListWidgetItem(icon, os.path.basename(it.path) + ("" if it.conf > 0 else "  (page not found: please check corners)"))
        li.setData(Qt.ItemDataRole.UserRole, it)
        self.files.addItem(li)
        if self.files.currentRow() < 0:
            self.files.setCurrentRow(0)
        self.update_buttons()

    def reordered(self, *_):
        QTimer.singleShot(0, self._sync_order)

    def _sync_order(self):
        self.items = [self.files.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.files.count())]

    # ---------------------------------------------------------------- the selected photo
    def current(self):
        r = self.files.currentRow()
        return self.files.item(r).data(Qt.ItemDataRole.UserRole) if r >= 0 else None

    def select(self, _row):
        it = self.current()
        if it is None:
            self.editor.set_image(None)
            self.result.set_image(None)
        else:
            self.editor.set_image(it.small, it.corners)
            self.refresh_preview()
        self.update_buttons()

    def update_buttons(self):
        has = self.files.count() > 0
        busy = self.export is not None
        for b in (self.b_rm, self.b_ccw, self.b_cw, self.b_find, self.b_whole):
            b.setEnabled(self.current() is not None and not busy)
        for b in (self.b_pdf, self.b_img):
            b.setEnabled(has and not busy)

    def remove_current(self):
        r = self.files.currentRow()
        if r >= 0:
            self.files.takeItem(r)
            self._sync_order()
            self.select(self.files.currentRow())

    def turn(self, d):
        it = self.current()
        if it:
            it.turn = (it.turn + d) % 4
            self.refresh_preview()

    def find_again(self):
        it = self.current()
        if it:
            sh, sw = it.small.shape[:2]
            c, conf, _ = detect.find_page(it.small)
            it.corners, it.conf = c / np.float32([sw, sh]), conf
            self.editor.set_image(it.small, it.corners)
            self.refresh_preview()

    def whole_photo(self):
        it = self.current()
        if it:
            it.corners = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
            it.conf = 1.0
            self.editor.set_image(it.small, it.corners)
            self.refresh_preview()

    def timer_start(self):
        it = self.current()
        if it is not None and self.editor.corners is not None:
            it.corners = self.editor.corners.copy()
        self.timer.start()

    def corners_changed(self):
        it = self.current()
        if it is not None:
            it.corners = self.editor.corners.copy()
            it.conf = 1.0
            self.refresh_preview()

    # ---------------------------------------------------------------- options + preview
    def options(self, preview=False):
        return pipeline.Options(mode=self.mode.currentData(), straighten=self.c_straight.isChecked(), auto_turn=self.c_turn.isChecked(),
                                ocr=False if preview else self.c_ocr.isChecked(), paper=self.paper.currentText())

    def options_changed(self, *_):
        s = self.settings
        s.setValue("mode", self.mode.currentData())
        s.setValue("paper", self.paper.currentText())
        s.setValue("auto_turn", self.c_turn.isChecked())
        s.setValue("ocr", self.c_ocr.isChecked())
        s.setValue("straighten", self.c_straight.isChecked())
        self.refresh_preview()

    def refresh_preview(self):
        it = self.current()
        if it is None:
            return
        if self.preview_busy:
            self.preview_again = True
            return
        self.preview_busy = True
        self.preview_gen += 1
        sh, sw = it.small.shape[:2]
        w = PreviewWorker(it.small, (it.corners * np.float32([sw, sh])).astype(np.float32), it.turn, self.options(True), self.preview_gen)
        w.ready.connect(self.preview_ready)
        w.finished.connect(lambda: self.workers.remove(w) if w in self.workers else None)
        self.workers.append(w)
        w.start()

    def preview_ready(self, img, _gen):
        self.preview_busy = False
        if self.preview_again:
            self.preview_again = False
            self.refresh_preview()
            return
        self.result.set_image(img)

    # ---------------------------------------------------------------- saving
    def save(self, kind):
        if not self.items:
            return
        self._sync_order()
        last = self.settings.value("last_out", "")
        if kind == "pdf":
            target, _ = QFileDialog.getSaveFileName(self, "Save the scan as PDF", os.path.join(last, "scan.pdf") if last else "scan.pdf", "PDF (*.pdf)")
            if not target:
                return
            if not target.lower().endswith(".pdf"):
                target += ".pdf"
            self.settings.setValue("last_out", os.path.dirname(target))
        else:
            target = QFileDialog.getExistingDirectory(self, "Choose a folder for the pictures", last)
            if not target:
                return
            self.settings.setValue("last_out", target)
        self.export = ExportWorker(list(self.items), self.options(False), kind, target)
        self.export.step.connect(self.export_step)
        self.export.done.connect(self.export_done)
        self.progress.setRange(0, len(self.items))
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.b_stop.setVisible(True)
        self.update_buttons()
        self.export.start()

    def export_step(self, i, n, name):
        self.progress.setValue(i - 1)
        self.status.setText(f"Scanning {i} of {n}: {name}")

    def export_done(self, where, problems):
        w, self.export = self.export, None
        if w:
            w.wait()
        self.progress.setVisible(False)
        self.b_stop.setVisible(False)
        self.update_buttons()
        if where:
            self.status.setText(f"Saved: {where}")
            msg = f"Saved:\n{where}"
            if problems:
                msg += "\n\nSome photos could not be used:\n" + "\n".join(problems)
            QMessageBox.information(self, "Done", msg)
        else:
            self.status.setText("Nothing was saved.")
            if problems != ["Stopped."]:
                QMessageBox.warning(self, "Not saved", "\n".join(problems))

    def stop_export(self):
        if self.export:
            self.export.stop()

    def closeEvent(self, e):
        for w in list(self.workers) + ([self.export] if self.export else []):
            if hasattr(w, "stop"):
                w.stop()
            w.wait(3000)
        super().closeEvent(e)


def install_crash_log():
    import faulthandler
    import time
    log = paths.app_home() / "crash.log"
    try:
        faulthandler.enable(open(log, "a", buffering=1))
    except Exception:
        pass

    def report(kind, value, tb):
        text = "".join(traceback.format_exception(kind, value, tb))
        try:
            with open(log, "a", encoding="utf-8") as f:
                f.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n{text}")
        except Exception:
            pass
        sys.stderr.write(text)
        try:
            if QApplication.instance() and threading.current_thread() is threading.main_thread():
                QMessageBox.critical(None, "FlatScan hit a problem", f"Something went wrong, but FlatScan is still running.\n\n{kind.__name__}: {value}\n\nDetails were saved in:\n{log}")
        except Exception:
            pass
    sys.excepthook = report
    threading.excepthook = lambda a: report(a.exc_type, a.exc_value, a.exc_traceback)
    return log


def run():
    app = QApplication(sys.argv)
    install_crash_log()
    theme.init(QSettings(ORG, ORG))
    w = MainWindow()
    w.show()
    return app.exec()
