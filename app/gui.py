"""Desktop GUI (PySide6)."""
from __future__ import annotations

import os
import threading
import traceback
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QPoint, QRect, Qt, QThread, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar,
    QPushButton, QSlider, QVBoxLayout, QWidget,
)

from .config import DEFAULT_OUTPUT_DIR, EDGE_VOICES, WHISPER_MODELS
from .pipeline import Options, Pipeline


# ------------------------------------------------------------------ preview
class Preview(QLabel):
    """Shows a video frame; drag the mouse to mark watermark regions."""
    regions_changed = Signal()

    def __init__(self):
        super().__init__("Download or open a video to preview it here.\n"
                         "Then drag boxes over the watermark (optional).")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(560, 315)
        self.setStyleSheet("background:#111;color:#aaa;border:1px solid #333;")
        self.frame = None
        self.regions: list[tuple[int, int, int, int]] = []
        self.auto_boxes: list[tuple[int, int, int, int]] = []
        self.caption_top = 0.62
        self._drag = None

    def set_frame(self, bgr: np.ndarray):
        self.frame = bgr
        self.update()

    def _geom(self):
        h, w = self.frame.shape[:2]
        s = min(self.width() / w, self.height() / h)
        dw, dh = int(w * s), int(h * s)
        return s, (self.width() - dw) // 2, (self.height() - dh) // 2, dw, dh

    def paintEvent(self, ev):
        if self.frame is None:
            return super().paintEvent(ev)
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#111"))
        s, ox, oy, dw, dh = self._geom()
        rgb = cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)
        img = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888)
        p.drawPixmap(QRect(ox, oy, dw, dh), QPixmap.fromImage(img))
        # caption search band
        p.setPen(QPen(QColor(80, 160, 255), 1, Qt.DashLine))
        yb = oy + int(dh * self.caption_top)
        p.drawLine(ox, yb, ox + dw, yb)
        p.drawText(ox + 6, yb - 4, "caption search area below")
        for boxes, color in ((self.auto_boxes, QColor(255, 200, 0)), (self.regions, QColor(255, 60, 60))):
            p.setPen(QPen(color, 2))
            for x, y, w, h in boxes:
                p.drawRect(int(ox + x * s), int(oy + y * s), int(w * s), int(h * s))
        if self._drag:
            p.setPen(QPen(QColor(255, 60, 60), 1, Qt.DashLine))
            p.drawRect(QRect(self._drag[0], self._drag[1]).normalized())
        p.end()

    def mousePressEvent(self, e):
        if self.frame is not None and e.button() == Qt.LeftButton:
            self._drag = [e.position().toPoint(), e.position().toPoint()]

    def mouseMoveEvent(self, e):
        if self._drag:
            self._drag[1] = e.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, e):
        if not self._drag:
            return
        r = QRect(self._drag[0], self._drag[1]).normalized()
        self._drag = None
        s, ox, oy, _, _ = self._geom()
        x, y = int((r.x() - ox) / s), int((r.y() - oy) / s)
        w, h = int(r.width() / s), int(r.height() / s)
        H, W = self.frame.shape[:2]
        x, y = max(0, x), max(0, y)
        w, h = min(w, W - x), min(h, H - y)
        if w > 4 and h > 4:
            self.regions.append((x, y, w, h))
            self.regions_changed.emit()
        self.update()


# ------------------------------------------------------------------ worker
class Worker(QObject):
    log = Signal(str)
    progress = Signal(str, float)
    finished = Signal(str)
    failed = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.finished.emit(str(self.fn(self) or ""))
        except Exception as e:
            from .downloader import Cancelled

            if isinstance(e, Cancelled):
                self.failed.emit("Cancelled")
            else:
                self.log.emit(traceback.format_exc())
                self.failed.emit(str(e))


# -------------------------------------------------------------- main window
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Bilibili Video Translator - download, clean, translate to English")
        self.resize(1180, 820)
        self.cancel_event = threading.Event()
        self.thread = None
        self.video_path = ""

        root = QWidget()
        self.setCentralWidget(root)
        main = QHBoxLayout(root)

        # left: source + preview + log
        left = QVBoxLayout()
        main.addLayout(left, 3)
        src = QGroupBox("1. Video")
        sl = QFormLayout(src)
        self.url = QLineEdit()
        self.url.setPlaceholderText("https://www.bilibili.com/video/BV...")
        row = QHBoxLayout()
        row.addWidget(self.url)
        self.btn_dl = QPushButton("Download")
        self.btn_open = QPushButton("Open local file...")
        row.addWidget(self.btn_dl)
        row.addWidget(self.btn_open)
        sl.addRow("Video address:", row)
        crow = QHBoxLayout()
        self.cookie_browser = QComboBox()
        self.cookie_browser.addItems(["(none)", "edge", "chrome", "firefox"])
        self.cookie_file = QLineEdit()
        self.cookie_file.setPlaceholderText("optional cookies.txt (for 1080p+ / members-only)")
        b = QPushButton("...")
        b.clicked.connect(lambda: self._pick_file(self.cookie_file, "Cookies (*.txt)"))
        crow.addWidget(QLabel("Login cookies from"))
        crow.addWidget(self.cookie_browser)
        crow.addWidget(self.cookie_file)
        crow.addWidget(b)
        sl.addRow(crow)
        orow = QHBoxLayout()
        self.out_dir = QLineEdit(str(DEFAULT_OUTPUT_DIR))
        b2 = QPushButton("...")
        b2.clicked.connect(self._pick_dir)
        orow.addWidget(self.out_dir)
        orow.addWidget(b2)
        sl.addRow("Output folder:", orow)
        self.lbl_file = QLabel("No video loaded")
        sl.addRow("Loaded:", self.lbl_file)
        left.addWidget(src)

        self.preview = Preview()
        left.addWidget(self.preview, 1)
        prow = QHBoxLayout()
        self.btn_detect = QPushButton("Auto-detect watermark")
        self.btn_clear = QPushButton("Clear boxes")
        self.btn_test = QPushButton("Test removal on this frame")
        self.seek = QSlider(Qt.Horizontal)
        self.seek.setRange(0, 1000)
        self.seek.setValue(300)
        prow.addWidget(QLabel("Frame:"))
        prow.addWidget(self.seek, 1)
        prow.addWidget(self.btn_detect)
        prow.addWidget(self.btn_clear)
        prow.addWidget(self.btn_test)
        left.addLayout(prow)

        self.status = QLabel("Ready")
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        left.addWidget(self.status)
        left.addWidget(self.bar)
        self.logbox = QPlainTextEdit()
        self.logbox.setReadOnly(True)
        self.logbox.setMaximumHeight(170)
        left.addWidget(self.logbox)

        # right: options
        right = QVBoxLayout()
        main.addLayout(right, 2)

        wm = QGroupBox("2. Watermark removal (AI fill - no blur)")
        wl = QFormLayout(wm)
        self.chk_wm = QCheckBox("Remove watermark")
        self.chk_wm.setChecked(True)
        wl.addRow(self.chk_wm)
        self.engine = QComboBox()
        self.engine.addItem("MI-GAN AI fill (sharp, recommended)", "migan")
        self.engine.addItem("LaMa AI fill (best, very slow on CPU)", "lama")
        self.engine.addItem("OpenCV (fastest, softer)", "opencv")
        wl.addRow("Engine:", self.engine)
        wl.addRow(QLabel("Tip: drag red boxes on the preview around the logo.\n"
                         "No boxes = automatic search along the edges."))
        right.addWidget(wm)

        cap = QGroupBox("3. Captions -> English")
        cl = QFormLayout(cap)
        self.chk_rmcap = QCheckBox("Erase original burned-in captions (AI fill)")
        self.chk_rmcap.setChecked(True)
        self.chk_burn = QCheckBox("Burn English captions into video")
        self.chk_burn.setChecked(True)
        self.chk_soft = QCheckBox("Also add selectable English subtitle track + .srt")
        self.chk_soft.setChecked(True)
        self.band = QDoubleSpinBox()
        self.band.setRange(0.0, 0.95)
        self.band.setSingleStep(0.02)
        self.band.setValue(0.62)
        self.band.valueChanged.connect(self._band_changed)
        for w in (self.chk_rmcap, self.chk_burn, self.chk_soft):
            cl.addRow(w)
        cl.addRow("Caption area starts at (0-1 of height):", self.band)
        right.addWidget(cap)

        au = QGroupBox("4. Speech -> English audio")
        al = QFormLayout(au)
        self.chk_dub = QCheckBox("Replace speech with English voice")
        self.chk_dub.setChecked(True)
        al.addRow(self.chk_dub)
        self.whisper = QComboBox()
        self.whisper.addItems(WHISPER_MODELS)
        self.whisper.setCurrentText("small")
        al.addRow("Speech model (Whisper):", self.whisper)
        self.translator = QComboBox()
        self.translator.addItem("Google Translate (free, online)", "google")
        self.translator.addItem("Whisper translate (free, offline)", "whisper")
        al.addRow("Translator:", self.translator)
        self.tts = QComboBox()
        self.tts.addItem("Edge neural voice (free, online)", "edge")
        self.tts.addItem("Windows voice (free, offline)", "offline")
        al.addRow("Voice engine:", self.tts)
        self.voice = QComboBox()
        self.voice.addItems(EDGE_VOICES)
        al.addRow("Voice:", self.voice)
        self.orig_vol = QSlider(Qt.Horizontal)
        self.orig_vol.setRange(0, 60)
        self.orig_vol.setValue(12)
        al.addRow("Keep original audio (music) %:", self.orig_vol)
        right.addWidget(au)

        self.btn_go = QPushButton("Start processing")
        self.btn_go.setMinimumHeight(44)
        self.btn_go.setStyleSheet("font-weight:bold;font-size:15px;")
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        self.btn_out = QPushButton("Open output folder")
        right.addWidget(self.btn_go)
        right.addWidget(self.btn_cancel)
        right.addWidget(self.btn_out)
        right.addStretch(1)

        self.btn_dl.clicked.connect(self.on_download)
        self.btn_open.clicked.connect(self.on_open)
        self.btn_detect.clicked.connect(self.on_detect)
        self.btn_clear.clicked.connect(self.on_clear)
        self.btn_test.clicked.connect(self.on_test)
        self.seek.sliderReleased.connect(self._load_preview)
        self.btn_go.clicked.connect(self.on_start)
        self.btn_cancel.clicked.connect(lambda: (self.cancel_event.set(), self.status.setText("Cancelling...")))
        self.btn_out.clicked.connect(lambda: os.startfile(self.out_dir.text()))

    # ------------------------------------------------------------ helpers
    def _pick_file(self, edit, flt):
        p, _ = QFileDialog.getOpenFileName(self, "Choose file", "", flt)
        if p:
            edit.setText(p)

    def _pick_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Output folder", self.out_dir.text())
        if d:
            self.out_dir.setText(d)

    def _band_changed(self, v):
        self.preview.caption_top = v
        self.preview.update()

    def append_log(self, s):
        self.logbox.appendPlainText(s)

    def set_progress(self, stage, f):
        self.status.setText(stage)
        self.bar.setValue(int(f * 1000))

    def _busy(self, busy):
        for w in (self.btn_go, self.btn_dl, self.btn_open, self.btn_detect, self.btn_test):
            w.setEnabled(not busy)
        self.btn_cancel.setEnabled(busy)

    def _run_bg(self, fn, on_done):
        if self.thread is not None:
            return
        self.cancel_event.clear()
        self._busy(True)
        self.thread = QThread()
        self.worker = Worker(fn)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.log.connect(self.append_log)
        self.worker.progress.connect(self.set_progress)

        def done(result):
            self._finish()
            on_done(result)

        def fail(msg):
            self._finish()
            self.status.setText("Error: " + msg[:200])
            if msg != "Cancelled":
                QMessageBox.warning(self, "Problem", msg[:1500])

        self.worker.finished.connect(done)
        self.worker.failed.connect(fail)
        self.thread.start()

    def _finish(self):
        self.thread.quit()
        self.thread.wait()
        self.thread = None
        self._busy(False)

    def _set_video(self, path):
        self.video_path = str(path)
        self.lbl_file.setText(Path(path).name)
        self.preview.regions.clear()
        self.preview.auto_boxes.clear()
        self._load_preview()

    def _load_preview(self):
        if not self.video_path:
            return
        from .ffmpeg_utils import probe, read_frame

        info = probe(self.video_path)
        t = info.duration * self.seek.value() / 1000
        self.preview.set_frame(read_frame(self.video_path, t))

    def _cookies(self):
        b = self.cookie_browser.currentText()
        return self.cookie_file.text().strip(), ("" if b.startswith("(") else b)

    # ------------------------------------------------------------ actions
    def on_open(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open video", "", "Video (*.mp4 *.mkv *.flv *.webm *.mov *.avi)")
        if p:
            self._set_video(p)

    def on_download(self):
        url = self.url.text().strip()
        if not url:
            QMessageBox.information(self, "Video address", "Paste a Bilibili video address first.")
            return
        out = Path(self.out_dir.text()) / "downloads"
        cf, cb = self._cookies()

        def job(w):
            from .downloader import download

            return download(url, out, w.log.emit, lambda f: w.progress.emit("Downloading", f),
                            self.cancel_event, cf or None, cb or None)

        self._run_bg(job, lambda p: (self._set_video(p), self.set_progress("Downloaded", 1)))

    def on_clear(self):
        self.preview.regions.clear()
        self.preview.auto_boxes.clear()
        self.preview.update()

    def on_detect(self):
        if not self.video_path:
            return
        path = self.video_path
        regions = list(self.preview.regions)

        def job(w):
            from .ffmpeg_utils import probe
            from .masks import detect_watermark, mask_to_boxes

            w.progress.emit("Finding watermark...", 0.3)
            m = detect_watermark(path, probe(path), regions=regions or None, log=w.log.emit)
            self._wm_mask = m
            return mask_to_boxes(m)

        def done(_):
            from .masks import mask_to_boxes

            self.preview.auto_boxes = mask_to_boxes(self._wm_mask)
            self.preview.update()
            self.set_progress(f"Found {len(self.preview.auto_boxes)} watermark area(s) (yellow)", 1)

        self._run_bg(job, done)

    def on_test(self):
        if self.preview.frame is None:
            return
        frame = self.preview.frame.copy()
        regions = list(self.preview.regions)
        path = self.video_path
        engine = self.engine.currentData()
        band = self.band.value()
        rm_cap = self.chk_rmcap.isChecked()

        def job(w):
            from .ffmpeg_utils import probe
            from .inpaint import Inpainter
            from .masks import detect_watermark

            info = probe(path)
            w.progress.emit("Building mask...", 0.2)
            mask = detect_watermark(path, info, samples=20, regions=regions or None, log=w.log.emit)
            if rm_cap:
                from rapidocr_onnxruntime import RapidOCR

                y0 = int(info.height * band)
                res, _ = RapidOCR()(frame[y0:])
                for box, text, score in res or []:
                    if float(score) >= 0.5:
                        pts = (np.array(box, np.float32) + [0, y0]).astype(np.int32)
                        cv2.fillPoly(mask, [pts], 255)
                mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
            w.progress.emit("Inpainting...", 0.6)
            self._test_result = Inpainter(engine, w.log.emit).inpaint(frame, mask)
            return ""

        def done(_):
            self.preview.set_frame(self._test_result)
            self.set_progress("Preview of the cleaned frame (move the slider to reset)", 1)

        self._run_bg(job, done)

    def on_start(self):
        url = self.url.text().strip()
        if not self.video_path and not url:
            QMessageBox.information(self, "Video", "Paste a video address or open a local file.")
            return
        cf, cb = self._cookies()
        o = Options(
            url=url, local_file=self.video_path, out_dir=self.out_dir.text(),
            cookies_file=cf, cookies_browser=cb,
            remove_watermark=self.chk_wm.isChecked(),
            watermark_regions=list(self.preview.regions),
            inpaint_engine=self.engine.currentData(),
            remove_captions=self.chk_rmcap.isChecked(),
            caption_band_top=self.band.value(),
            burn_subs=self.chk_burn.isChecked(), soft_subs=self.chk_soft.isChecked(),
            dub_audio=self.chk_dub.isChecked(), whisper_model=self.whisper.currentText(),
            translator=self.translator.currentData(), tts_engine=self.tts.currentData(),
            voice=self.voice.currentText(), original_volume=self.orig_vol.value() / 100,
        )
        self.logbox.clear()

        def job(w):
            return Pipeline(o, w.log.emit, w.progress.emit, self.cancel_event).run()

        def done(p):
            self.set_progress("Done!", 1)
            QMessageBox.information(self, "Finished", f"Saved:\n{p}")

        self._run_bg(job, done)


def main():
    app = QApplication([])
    app.setStyle("Fusion")
    w = MainWindow()
    w.show()
    app.exec()
