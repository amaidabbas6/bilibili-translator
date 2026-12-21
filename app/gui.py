"""Desktop GUI (PySide6) — dark 'studio' design: a setup screen and a live processing screen."""
from __future__ import annotations

import os
import re
import tempfile
import threading
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QSettings, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QColor, QGuiApplication, QIcon, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (QApplication, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
                               QLineEdit, QMainWindow, QMenu, QMessageBox, QPlainTextEdit,
                               QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider,
                               QStackedWidget, QToolButton, QVBoxLayout, QWidget)

from .config import DEFAULT_OUTPUT_DIR, ROOT
from .pipeline import Options, Pipeline, keep_ranges
from .ui import theme as T
from .ui.widgets import (Preview, Segmented, StageChip, StepRow, Toggle, Tracks, card, card_header,
                         inset_row, label, setting_row, tool_button)

VOICES = [
    ("Aria · US English, female", "edge", "en-US-AriaNeural"),
    ("Guy · US English, male", "edge", "en-US-GuyNeural"),
    ("Jenny · US English, female", "edge", "en-US-JennyNeural"),
    ("Christopher · US English, male", "edge", "en-US-ChristopherNeural"),
    ("Sonia · British English, female", "edge", "en-GB-SoniaNeural"),
    ("Ryan · British English, male", "edge", "en-GB-RyanNeural"),
    ("Natasha · Australian English, female", "edge", "en-AU-NatashaNeural"),
    ("Neerja · Indian English, female", "edge", "en-IN-NeerjaNeural"),
    ("Windows voice · offline", "offline", ""),
]
STAGES = [("download", "Download"), ("speech", "Recognise speech"), ("translate", "Translate to English"),
          ("voice", "English voice"), ("clean", "Clean video & add captions"), ("export", "Export MP4")]
CHIP_NAMES = {"download": "Downloaded", "speech": "Speech", "translate": "Translate", "voice": "Voice",
              "clean": "Clean video", "export": "Export"}
LANG_NAMES = {"zh": "Chinese", "ja": "Japanese", "ko": "Korean", "en": "English", "es": "Spanish",
              "fr": "French", "de": "German", "ru": "Russian", "pt": "Portuguese", "it": "Italian",
              "ar": "Arabic", "hi": "Hindi", "ur": "Urdu", "th": "Thai", "vi": "Vietnamese", "id": "Indonesian"}


def fmt_time(sec: float) -> str:
    sec = int(max(0, sec))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60:02d}:{sec % 60:02d}"


def fmt_duration(sec: float) -> str:
    if sec < 60:
        return "under a minute"
    m = int(round(sec / 60))
    return f"≈ {m // 60} h {m % 60:02d} min" if m >= 60 else f"≈ {m} min"


def dot_icon(color: str) -> QIcon:
    pm = QPixmap(16, 16)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(color))
    p.drawEllipse(4, 4, 8, 8)
    p.end()
    return QIcon(pm)


# ------------------------------------------------------------------ worker
class Worker(QObject):
    log = Signal(str)
    progress = Signal(str, float)
    preview = Signal(object, object, int, int)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        from .downloader import Cancelled

        try:
            self.finished.emit(self.fn(self))
        except Cancelled:
            self.failed.emit("Cancelled")
        except Exception as e:
            self.log.emit(traceback.format_exc())
            self.failed.emit(str(e) or e.__class__.__name__)


# ============================================================ setup screen
class SetupPage(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("page")
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # source bar
        src = QHBoxLayout()
        src.setContentsMargins(20, 16, 20, 16)
        src.setSpacing(12)
        self.url_box = QFrame()
        self.url_box.setObjectName("urlBox")
        ub = QHBoxLayout(self.url_box)
        ub.setContentsMargins(16, 6, 8, 6)
        ub.setSpacing(10)
        li = QLabel()
        li.setPixmap(T.icon_pixmap("link", T.MUTED, 18))
        self.url = QLineEdit()
        self.url.setObjectName("url")
        self.url.setPlaceholderText("Paste a Bilibili video address, e.g. https://www.bilibili.com/video/BV…")
        self.url.setAccessibleName("Video address")
        self.btn_paste = QPushButton("Paste")
        self.btn_paste.setObjectName("ghost")
        ub.addWidget(li)
        ub.addWidget(self.url, 1)
        ub.addWidget(self.btn_paste)
        self.url_box.setMinimumHeight(48)
        src.addWidget(self.url_box, 1)
        self.btn_download = QPushButton("  Download")
        self.btn_download.setObjectName("primary")
        self.btn_download.setIcon(T.icon("download", T.BG, 18))
        self.btn_download.setMinimumHeight(48)
        self.btn_open = QPushButton("Open local file")
        self.btn_open.setMinimumHeight(48)
        self.login = QToolButton()
        self.login.setObjectName("chip")
        self.login.setPopupMode(QToolButton.InstantPopup)
        self.login.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        for w in (self.btn_download, self.btn_open, self.login):
            src.addWidget(w)
        root.addLayout(src)

        # body
        body = QHBoxLayout()
        body.setContentsMargins(20, 0, 20, 16)
        body.setSpacing(16)
        root.addLayout(body, 1)

        # preview card
        pc, pl = card((0, 0, 0, 0), 0)
        head = QFrame()
        head.setObjectName("cardHead")
        hl = QHBoxLayout(head)
        hl.setContentsMargins(14, 12, 14, 12)
        tcol = QVBoxLayout()
        tcol.setSpacing(2)
        self.video_title = label("No video yet")
        self.video_title.setStyleSheet("font-weight: 600;")
        self.video_meta = label("Download a video or open one to start", "muted")
        tcol.addWidget(self.video_title)
        tcol.addWidget(self.video_meta)
        hl.addLayout(tcol, 1)
        self.view = Segmented([("Original", "original"), ("Cleaned", "cleaned"), ("Split", "split")])
        self.view.setFixedWidth(270)
        hl.addWidget(self.view)
        pl.addWidget(head)

        self.preview = Preview()
        pl.addWidget(self.preview, 1)
        self.toolbar = QFrame(self.preview)
        self.toolbar.setObjectName("toolbar")
        tb = QHBoxLayout(self.toolbar)
        tb.setContentsMargins(6, 6, 6, 6)
        tb.setSpacing(6)
        self.t_draw = tool_button("draw", "Draw a box around the watermark", checkable=True)
        self.t_detect = tool_button("sparkle", "Auto-detect watermark")
        self.t_test = tool_button("eye", "Test removal on this frame")
        self.t_clear = tool_button("trash", "Clear boxes")
        for b in (self.t_draw, self.t_detect, self.t_test, self.t_clear):
            tb.addWidget(b)
        self.toolbar.move(12, 12)
        self.toolbar.adjustSize()

        tl = QVBoxLayout()
        tl.setContentsMargins(14, 12, 14, 14)
        tl.setSpacing(10)
        srow = QHBoxLayout()
        srow.setSpacing(12)
        self.time_label = label("00:00 / 00:00", "muted")
        self.time_label.setStyleSheet(f"color: {T.TEXT_2};")
        self.seek = QSlider(Qt.Horizontal)
        self.seek.setRange(0, 10000)
        self.seek.setValue(3000)
        self.seek.setAccessibleName("Preview position")
        srow.addWidget(self.time_label)
        srow.addWidget(self.seek, 1)
        tl.addLayout(srow)
        erow = QHBoxLayout()
        erow.setSpacing(8)
        self.btn_mark = QPushButton("Mark start")
        self.btn_mark.setToolTip("Remove a part: move the slider to where it starts, click Mark start,\n"
                                 "move to where it ends, then click Cut to here.")
        self.btn_cut = QPushButton("Cut to here")
        self.btn_cut.setToolTip("Remove everything between the start mark and this point")
        self.btn_undo_cut = QPushButton("Undo cut")
        self.btn_undo_cut.setToolTip("Put the most recently removed part back\n(or click a red part on the timeline)")
        for b in (self.btn_mark, self.btn_cut, self.btn_undo_cut):
            b.setObjectName("ghost")
            b.setEnabled(False)
            erow.addWidget(b)
        self.cut_info = label("Mark a part of the video to remove it", "muted")
        erow.addWidget(self.cut_info, 1)
        tl.addLayout(erow)
        self.tracks = Tracks()
        tl.addWidget(self.tracks)
        pl.addLayout(tl)
        body.addWidget(pc, 1)

        # settings column
        side = QWidget()
        side.setObjectName("transparent")
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 4, 0)
        sl.setSpacing(12)

        c1, l1 = card()
        self.wm_on = Toggle(True, "Remove watermark")
        h, self.wm_sub = card_header("eraser", T.AMBER, "Remove watermark", "Auto-find, or draw a box · AI fill, no blur", self.wm_on)
        l1.addLayout(h)
        l1.addWidget(label("Fill engine", "muted"))
        self.engine = Segmented([("MI-GAN", "migan"), ("LaMa · best", "lama"), ("Fast draft", "opencv")])
        self.engine.setToolTip("MI-GAN: sharp and practical on a laptop.\nLaMa: best quality, about 10× slower.\n"
                               "Fast draft: instant but softer.")
        l1.addWidget(self.engine)
        sl.addWidget(c1)

        c2, l2 = card()
        h, self.cap_sub = card_header("captions", T.ACCENT, "English captions", "Any language → English")
        l2.addLayout(h)
        self.burn_on = Toggle(True, "Burn English captions into video")
        self.soft_on = Toggle(True, "Add subtitle track and .srt file")
        l2.addLayout(setting_row("Burn English captions into video", self.burn_on))
        l2.addLayout(setting_row("Add subtitle track + .srt file", self.soft_on))
        self.translator = Segmented([("Google · free", "google"), ("Offline", "whisper")], compact=True)
        self.translator.setFixedWidth(220)
        l2.addWidget(inset_row("Translator", self.translator))
        sl.addWidget(c2)

        c3, l3 = card()
        self.dub_on = Toggle(True, "English voice")
        h, _ = card_header("mic", T.GREEN, "English voice", "Replaces the original speech", self.dub_on)
        l3.addLayout(h)
        vrow = QHBoxLayout()
        vrow.setSpacing(10)
        self.btn_sample = QToolButton()
        self.btn_sample.setIcon(T.icon("play", T.GREEN, 14))
        self.btn_sample.setFixedSize(40, 40)
        self.btn_sample.setToolTip("Play a voice sample")
        self.btn_sample.setAccessibleName("Play a voice sample")
        self.btn_sample.setStyleSheet(f"QToolButton {{ background: {T.RAISED}; border-radius: 10px; }}")
        self.voice = QComboBox()
        for text, engine, v in VOICES:
            self.voice.addItem(text, (engine, v))
        self.voice.setAccessibleName("Voice")
        vrow.addWidget(self.btn_sample)
        vrow.addWidget(self.voice, 1)
        l3.addLayout(vrow)
        mrow = QHBoxLayout()
        mrow.addWidget(label("Keep background music", "muted"), 1)
        self.music_val = label("50%")
        mrow.addWidget(self.music_val)
        l3.addLayout(mrow)
        self.music = QSlider(Qt.Horizontal)
        self.music.setObjectName("green")
        self.music.setRange(0, 100)
        self.music.setValue(50)
        self.music.setAccessibleName("Keep background music")
        self.music.setToolTip("The original speaker's voice is removed; only music and sounds are kept.\n0% = English voice only.")
        l3.addWidget(self.music)
        self.accuracy = Segmented([("Fast", "base"), ("Balanced", "small"), ("Best", "medium")], current="small", compact=True)
        self.accuracy.setFixedWidth(220)
        self.accuracy.setToolTip("Speech recognition model: Fast = Whisper base, Balanced = small, Best = medium")
        l3.addWidget(inset_row("Speech accuracy", self.accuracy))
        sl.addWidget(c3)

        c4, l4 = card()
        self.logo_on = Toggle(False, "Add my logo")
        h, self.logo_sub = card_header("image", T.ACCENT, "Channel logo", "Drawn sharp on every frame", self.logo_on)
        l4.addLayout(h)
        lrow = QHBoxLayout()
        lrow.setSpacing(10)
        self.logo_thumb = QLabel()
        self.logo_thumb.setFixedSize(44, 44)
        self.logo_thumb.setAlignment(Qt.AlignCenter)
        self.logo_thumb.setStyleSheet(f"background: {T.RAISED}; border-radius: 10px;")
        self.logo_name = label("No logo chosen", "muted")
        self.btn_logo = QPushButton("Choose…")
        self.btn_logo.setObjectName("ghost")
        self.btn_logo.setAccessibleName("Choose logo image")
        lrow.addWidget(self.logo_thumb)
        lrow.addWidget(self.logo_name, 1)
        lrow.addWidget(self.btn_logo)
        l4.addLayout(lrow)
        self.logo_corner = QComboBox()
        for text, v in (("Top right", "top-right"), ("Top left", "top-left"),
                        ("Bottom right", "bottom-right"), ("Bottom left", "bottom-left")):
            self.logo_corner.addItem(text, v)
        self.logo_corner.setAccessibleName("Logo corner")
        self.logo_corner.setFixedWidth(160)
        l4.addWidget(inset_row("Corner", self.logo_corner))
        self.logo_size = Segmented([("Small", "small"), ("Medium", "medium"), ("Large", "large")], current="medium", compact=True)
        self.logo_size.setFixedWidth(220)
        l4.addWidget(inset_row("Size", self.logo_size))
        self.logo_edge = Toggle(True, "White edge")
        self.logo_edge.setToolTip("A thin white border, like a sticker, so the logo stands out\non dark scenes and on colours that match the logo.")
        l4.addLayout(setting_row("White edge", self.logo_edge))
        orow = QHBoxLayout()
        orow.addWidget(label("Opacity", "muted"), 1)
        self.logo_op_val = label("90%")
        orow.addWidget(self.logo_op_val)
        l4.addLayout(orow)
        self.logo_opacity = QSlider(Qt.Horizontal)
        self.logo_opacity.setRange(30, 100)
        self.logo_opacity.setValue(90)
        self.logo_opacity.setAccessibleName("Logo opacity")
        l4.addWidget(self.logo_opacity)
        sl.addWidget(c4)

        c5, l5 = card()
        self.short_on = Toggle(False, "Make a vertical Short")
        h, _ = card_header("film", T.AMBER, "Vertical Short (9:16)", "1080×1920 · full picture, nothing cropped", self.short_on)
        self.short_on.setToolTip("For YouTube Shorts, Reels and TikTok.\nThe whole picture stays sharp in the middle; a blurred copy fills\n"
                                 "the space above and below, and the English captions go under the picture.")
        l5.addLayout(h)
        self.short_fill = Segmented([("Black bars", "black"), ("Blurred", "blur")], current="black", compact=True)
        self.short_fill.setFixedWidth(220)
        self.short_fill.setAccessibleName("Short background")
        self.short_fill.setToolTip("What fills the space above and below the picture.\n"
                                   "Black bars: no blur anywhere. Blurred: a blurred copy of the video.")
        l5.addWidget(inset_row("Background", self.short_fill))
        sl.addWidget(c5)

        c6, l6 = card()
        h, self.speed_sub = card_header("play", T.GREEN, "Playback speed", "Normal speed")
        l6.addLayout(h)
        self.speed = Segmented([("0.5×", 0.5), ("0.75×", 0.75), ("1×", 1.0), ("1.25×", 1.25),
                                ("1.5×", 1.5), ("2×", 2.0)], current=1.0, compact=True)
        self.speed.setToolTip("Makes the finished video faster or slower, like YouTube's speed setting.\n"
                              "Voices keep their normal pitch; captions are re-timed to match.")
        self.speed.setAccessibleName("Playback speed")
        l6.addWidget(self.speed)
        self.music_speed = Segmented([("Normal speed", "normal"), ("Video speed", "video")],
                                     current="normal", compact=True)
        self.music_speed.setFixedWidth(220)
        self.music_speed.setAccessibleName("Background music speed")
        self.music_speed.setToolTip("How the background music plays when the video is faster or slower.\n"
                                    "Normal speed: the music plays as in the original; only the English voice\n"
                                    "follows the video's speed.\n"
                                    "Video speed: the music speeds up or slows down together with the video.\n"
                                    "Used when the English voice is on with some background music kept.")
        l6.addWidget(inset_row("Background music", self.music_speed))
        sl.addWidget(c6)
        sl.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(392)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        body.addWidget(scroll)

        # footer
        foot = QFrame()
        foot.setObjectName("footer")
        fl = QHBoxLayout(foot)
        fl.setContentsMargins(20, 14, 20, 14)
        fl.setSpacing(16)
        self.chips = {}
        chips = QHBoxLayout()
        chips.setSpacing(6)
        for key, _ in STAGES:
            c = StageChip(CHIP_NAMES[key])
            self.chips[key] = c
            chips.addWidget(c)
        fl.addLayout(chips)
        fl.addStretch(1)
        ecol = QVBoxLayout()
        ecol.setSpacing(2)
        self.est = label("")
        self.est.setAlignment(Qt.AlignRight)
        self.est_sub = label("Saves as “… [EN].mp4” with .srt", "muted")
        self.est_sub.setAlignment(Qt.AlignRight)
        ecol.addWidget(self.est)
        ecol.addWidget(self.est_sub)
        fl.addLayout(ecol)
        self.cta = QPushButton("Translate video  ")
        self.cta.setObjectName("cta")
        self.cta.setIcon(T.icon("arrow", T.BG, 18))
        self.cta.setLayoutDirection(Qt.RightToLeft)
        fl.addWidget(self.cta)
        root.addWidget(foot)


# ======================================================= processing screen
class ProcessingPage(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("page")
        body = QHBoxLayout(self)
        body.setContentsMargins(20, 16, 20, 16)
        body.setSpacing(16)

        pc, pl = card((0, 0, 0, 0), 0)
        head = QFrame()
        head.setObjectName("cardHead")
        hl = QHBoxLayout(head)
        hl.setContentsMargins(14, 12, 14, 12)
        tcol = QVBoxLayout()
        tcol.setSpacing(2)
        self.title = label("")
        self.title.setStyleSheet("font-weight: 600;")
        self.sub = label("Live preview appears while the video is being cleaned", "muted")
        tcol.addWidget(self.title)
        tcol.addWidget(self.sub)
        hl.addLayout(tcol, 1)
        self.view = Segmented([("Original", "original"), ("Cleaned", "cleaned"), ("Split", "split")], current="split")
        self.view.setFixedWidth(270)
        hl.addWidget(self.view)
        pl.addWidget(head)
        self.preview = Preview(interactive=False)
        self.preview.mode = "split"
        self.preview.empty_text = "Preparing… the before/after preview starts with the video-cleaning step"
        pl.addWidget(self.preview, 1)
        brow = QHBoxLayout()
        brow.setContentsMargins(14, 14, 14, 14)
        brow.setSpacing(12)
        self.render_bar = QProgressBar()
        self.render_bar.setRange(0, 1000)
        self.render_bar.setTextVisible(False)
        self.render_bar.setMaximumHeight(6)
        self.render_label = label("", "muted")
        self.btn_watch = QPushButton("Watch so far")
        self.btn_watch.setIcon(T.icon("play", T.ACCENT, 14))
        self.btn_watch.setToolTip("Play the part of the translated video that is already rendered")
        self.btn_watch.setAccessibleName("Watch the part rendered so far")
        self.btn_watch.setEnabled(False)
        brow.addWidget(self.render_bar, 1)
        brow.addWidget(self.render_label)
        brow.addWidget(self.btn_watch)
        pl.addLayout(brow)
        body.addWidget(pc, 1)

        side = QVBoxLayout()
        side.setSpacing(12)
        c, l = card((20, 20, 20, 20), 18)
        top = QHBoxLayout()
        self.percent = label("0%", "big")
        top.addWidget(self.percent, 0, Qt.AlignBottom)
        top.addStretch(1)
        eta = QVBoxLayout()
        eta.setSpacing(0)
        self.eta_title = e1 = label("Time left", "muted")
        e1.setAlignment(Qt.AlignRight)
        self.eta = label("—")
        self.eta.setAlignment(Qt.AlignRight)
        self.eta.setStyleSheet("font-size: 14pt; font-weight: 600;")
        eta.addWidget(e1)
        eta.addWidget(self.eta)
        top.addLayout(eta)
        l.addLayout(top)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        l.addWidget(self.bar)
        steps = QVBoxLayout()
        steps.setSpacing(2)
        self.steps = {}
        for key, title in STAGES:
            r = StepRow(title)
            self.steps[key] = r
            steps.addWidget(r)
        l.addLayout(steps)
        self.btn_row = QHBoxLayout()
        self.btn_row.setSpacing(10)
        self.btn_pause = QPushButton("Pause")
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setObjectName("danger")
        self.btn_open_video = QPushButton("Open video")
        self.btn_open_video.setObjectName("primary")
        self.btn_show = QPushButton("Show in folder")
        self.btn_again = QPushButton("New video")
        for b in (self.btn_pause, self.btn_cancel, self.btn_open_video, self.btn_show, self.btn_again):
            b.setMinimumHeight(44)
            self.btn_row.addWidget(b)
        l.addLayout(self.btn_row)
        side.addWidget(c)

        dc, dl = card((0, 0, 0, 0), 0)
        self.btn_details = QPushButton("Details")
        self.btn_details.setObjectName("flat")
        self.btn_details.setIcon(T.icon("chevron_down", T.MUTED, 14))
        self.btn_details.setLayoutDirection(Qt.RightToLeft)
        dl.addWidget(self.btn_details)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(170)
        self.log.setVisible(False)
        wrap = QVBoxLayout()
        wrap.setContentsMargins(12, 0, 12, 12)
        wrap.addWidget(self.log)
        dl.addLayout(wrap)
        self.last_line = label("", "mono")
        self.last_line.setContentsMargins(16, 0, 16, 14)
        self.last_line.setWordWrap(True)
        dl.addWidget(self.last_line)
        side.addWidget(dc)
        side.addStretch(1)
        sw = QWidget()
        sw.setObjectName("transparent")
        sw.setLayout(side)
        # In a scroll area: with Details open the column is taller than a short window, and
        # squeezed into it the step rows were drawn on top of each other. Now it scrolls.
        side_scroll = QScrollArea()
        side_scroll.setWidget(sw)
        side_scroll.setWidgetResizable(True)
        sw.setFixedWidth(400)
        side_scroll.setFixedWidth(416)  # the 400 px column + the theme's 10 px scroll bar and its margins
        side_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        body.addWidget(side_scroll)
        self.side_scroll = side_scroll
        self.btn_details.clicked.connect(self.toggle_details)
        self.set_finished(False)

    def toggle_details(self):
        show = not self.log.isVisible()
        self.log.setVisible(show)
        self.last_line.setVisible(not show)
        self.btn_details.setIcon(T.icon("chevron_up" if show else "chevron_down", T.MUTED, 14))
        if show:  # bring the opened log into view (the column may need to scroll for it)
            QTimer.singleShot(0, lambda: self.side_scroll.ensureWidgetVisible(self.log, 0, 16))

    def set_finished(self, done: bool):
        for b in (self.btn_pause, self.btn_cancel, self.btn_watch):
            b.setVisible(not done)
        for b in (self.btn_open_video, self.btn_show, self.btn_again):
            b.setVisible(done)


# ============================================================ main window
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Bilibili Translator")
        self.setWindowIcon(QIcon(T.logo_pixmap(64)))
        self.resize(1440, 900)
        self.setMinimumSize(1180, 760)
        self.cancel_event = threading.Event()
        self.pause_event = threading.Event()
        self.thread = None
        self.video_path = ""
        self.cuts: list[tuple[float, float]] = []  # parts of the video to remove, in the order they were added
        self.cut_mark = None
        self.info = None
        self.out_dir = str(DEFAULT_OUTPUT_DIR)
        self.cookies_file = ""
        self.cookies_browser = ""
        self.result_path = None
        self.logo_path = ""
        self.settings = QSettings("BilibiliTranslator", "BilibiliTranslator")

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        rl = QVBoxLayout(root)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)
        rl.addWidget(self._header())
        self.pages = QStackedWidget()
        self.setup = SetupPage()
        self.proc = ProcessingPage()
        self.pages.addWidget(self.setup)
        self.pages.addWidget(self.proc)
        rl.addWidget(self.pages, 1)

        self._login_menu()
        self._wire()
        self._init_logo()
        self._update_estimate()

    # ---------------------------------------------------------- header
    def _header(self):
        h = QFrame()
        h.setObjectName("header")
        l = QHBoxLayout(h)
        l.setContentsMargins(20, 12, 20, 12)
        l.setSpacing(12)
        logo = QLabel()
        logo.setPixmap(T.logo_pixmap(28))
        l.addWidget(logo)
        l.addWidget(label("Bilibili Translator", "title"))
        l.addWidget(label("Free models · runs on this PC", "pill"))
        l.addStretch(1)
        self.status_dot = QLabel()
        self.status_dot.setFixedSize(10, 10)
        self.status_text = label("", "")
        self.status_text.setStyleSheet(f"color: {T.TEXT_2};")
        l.addWidget(self.status_dot)
        l.addWidget(self.status_text)
        self.btn_folder = QPushButton()
        self.btn_folder.setIcon(T.icon("folder", T.TEXT_2, 16))
        self.btn_folder.setToolTip("Where finished videos are saved — click to change")
        self._set_folder_text()
        l.addWidget(self.btn_folder)
        self.btn_settings = QToolButton()
        self.btn_settings.setIcon(T.icon("settings", T.TEXT_2, 16))
        self.btn_settings.setFixedSize(36, 36)
        self.btn_settings.setAccessibleName("Settings")
        self.btn_settings.setStyleSheet(f"QToolButton {{ border: 1px solid {T.LINE_2}; border-radius: 8px; }}")
        self.btn_settings.setPopupMode(QToolButton.InstantPopup)
        m = QMenu(self)
        m.addAction("Open output folder", lambda: os.startfile(self.out_dir))
        m.addAction("Change output folder…", self.pick_folder)
        m.addSeparator()
        m.addAction("Reset caption area", lambda: self._set_band(0.62))
        m.addAction("Open project page", lambda: os.startfile("https://github.com/amaidabbas6/bilibili-translator"))
        self.btn_settings.setMenu(m)
        l.addWidget(self.btn_settings)
        self._set_status(None)
        return h

    def _set_status(self, text, color=T.ACCENT):
        self.status_dot.setVisible(bool(text))
        self.status_text.setVisible(bool(text))
        if text:
            self.status_text.setText(text)
            self.status_dot.setStyleSheet(f"background: {color}; border-radius: 5px;")

    def _set_folder_text(self):
        p = self.out_dir
        self.btn_folder.setText("  " + (p if len(p) < 38 else "…" + p[-36:]))

    def pick_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Save finished videos to", self.out_dir)
        if d:
            self.out_dir = d
            self._set_folder_text()

    def _login_menu(self):
        m = QMenu(self)
        g = QActionGroup(self)
        opts = [("Not signed in", ""), ("Use Microsoft Edge login", "edge"),
                ("Use Chrome login", "chrome"), ("Use Firefox login", "firefox")]
        for text, val in opts:
            a = QAction(text, self, checkable=True)
            a.setData(val)
            a.setChecked(val == "")
            g.addAction(a)
            m.addAction(a)
            a.triggered.connect(lambda _=False, v=val: self._set_login(v, ""))
        m.addSeparator()
        m.addAction("Load cookies.txt…", self._pick_cookies)
        self.setup.login.setMenu(m)
        self._set_login("", "")

    def _set_login(self, browser, cookie_file):
        self.cookies_browser, self.cookies_file = browser, cookie_file
        s = self.setup.login
        if cookie_file:
            s.setText("Signed in via cookies.txt")
        elif browser:
            s.setText(f"Signed in via {browser.capitalize()}")
        else:
            s.setText("Not signed in")
        s.setIcon(dot_icon(T.GREEN if (browser or cookie_file) else "#5C6578"))
        s.setToolTip("Bilibili needs a login for 1080p+ and members-only videos.\n"
                     "Pick the browser where you are signed in to bilibili.com.")

    def _pick_cookies(self):
        p, _ = QFileDialog.getOpenFileName(self, "Cookies file", "", "Cookies (*.txt)")
        if p:
            self._set_login("", p)

    # -------------------------------------------------------------- logo
    def _init_logo(self):
        st, s = self.settings, self.setup
        path = st.value("logo/path", "", str)
        enabled = st.value("logo/enabled", None)
        if not path or not Path(path).exists():
            found = sorted((ROOT / "branding").glob("logo.*")) if (ROOT / "branding").is_dir() else []
            path = str(found[0]) if found else ""
            if enabled is None:
                enabled = bool(path)
        i = s.logo_corner.findData(st.value("logo/corner", "top-right", str))
        s.logo_corner.setCurrentIndex(max(0, i))
        s.logo_size.set_value(st.value("logo/size", "medium", str))
        s.logo_opacity.setValue(int(st.value("logo/opacity", 90)))
        s.logo_edge.setChecked(str(st.value("logo/edge", True)).lower() in ("true", "1"))
        self._logo_img = None
        self._logo_imgs = {}
        if path:
            self._set_logo_file(path)
        s.logo_on.setChecked(str(enabled).lower() in ("true", "1") and bool(self.logo_path))
        self._logo_changed()

    def _set_logo_file(self, path):
        from .render import add_white_edge, load_logo

        try:
            im = load_logo(path)
        except Exception as e:
            QMessageBox.warning(self, "Logo", f"Could not open this image:\n{e}")
            return False

        def qimg(pil):
            return QImage(pil.tobytes("raw", "RGBA"), pil.width, pil.height, pil.width * 4,
                          QImage.Format_RGBA8888).copy()

        self._logo_imgs = {False: qimg(im), True: qimg(add_white_edge(im))}
        self._logo_img = self._logo_imgs[False]
        self.logo_path = path
        s = self.setup
        s.logo_thumb.setPixmap(QPixmap.fromImage(self._logo_img).scaled(
            36, 36, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        name = Path(path).name
        s.logo_name.setText(name if len(name) < 26 else name[:23] + "…")
        s.logo_name.setToolTip(path)
        return True

    def on_pick_logo(self):
        p, _ = QFileDialog.getOpenFileName(self, "Choose your logo", self.logo_path or str(ROOT),
                                           "Images (*.png *.webp *.jpg *.jpeg *.bmp *.gif)")
        if p and self._set_logo_file(p):
            self.setup.logo_on.setChecked(True)
            self._logo_changed()

    def _logo_changed(self):
        s = self.setup
        on = s.logo_on.isChecked() and self._logo_img is not None
        for w in (s.logo_corner, s.logo_size, s.logo_opacity, s.logo_edge):
            w.setEnabled(s.logo_on.isChecked())
        s.logo_sub.setText("Drawn sharp on every frame" if self.logo_path else "Choose a PNG or WEBP image")
        s.preview.set_logo((self._logo_imgs.get(s.logo_edge.isChecked(), self._logo_img), s.logo_corner.currentData(), s.logo_size.value(),
                            s.logo_opacity.value() / 100) if on else None)
        st = self.settings
        st.setValue("logo/path", self.logo_path)
        st.setValue("logo/enabled", s.logo_on.isChecked())
        st.setValue("logo/corner", s.logo_corner.currentData())
        st.setValue("logo/size", s.logo_size.value())
        st.setValue("logo/opacity", s.logo_opacity.value())
        st.setValue("logo/edge", s.logo_edge.isChecked())

    # ------------------------------------------------------------ wiring
    def _wire(self):
        s = self.setup
        s.btn_paste.clicked.connect(lambda: s.url.setText(QGuiApplication.clipboard().text().strip()))
        s.btn_download.clicked.connect(self.on_download)
        s.url.returnPressed.connect(self.on_download)
        s.btn_open.clicked.connect(self.on_open)
        self.btn_folder.clicked.connect(self.pick_folder)
        s.view.changed.connect(self.on_view)
        s.t_draw.toggled.connect(self.on_draw_mode)
        s.t_detect.clicked.connect(self.on_detect)
        s.t_test.clicked.connect(self.on_test)
        s.t_clear.clicked.connect(self.on_clear)
        s.seek.sliderReleased.connect(self._load_preview)
        s.seek.valueChanged.connect(self._update_time)
        s.preview.regions_changed.connect(self._regions_changed)
        s.preview.band_changed.connect(lambda v: self._invalidate_clean())
        s.btn_sample.clicked.connect(self.on_sample)
        s.music.valueChanged.connect(lambda v: s.music_val.setText(f"{v}%"))
        s.cta.clicked.connect(self.on_start)
        for w in (s.wm_on, s.burn_on, s.soft_on, s.dub_on):
            w.toggled.connect(self._update_estimate)
        s.wm_on.toggled.connect(s.engine.setEnabled)
        s.dub_on.toggled.connect(lambda on: (s.voice.setEnabled(on), s.btn_sample.setEnabled(on), s.music.setEnabled(on)))
        for seg in (s.engine, s.accuracy, s.translator):
            seg.changed.connect(lambda _: self._update_estimate())
        s.btn_mark.clicked.connect(self.on_mark_start)
        s.btn_cut.clicked.connect(self.on_cut)
        s.btn_undo_cut.clicked.connect(lambda: self.cuts and self._remove_cut(len(self.cuts) - 1))
        s.tracks.cut_clicked.connect(self._remove_cut)
        s.speed.changed.connect(lambda _: self._cuts_changed())
        s.music_speed.set_value(self.settings.value("speed/music", "normal", str))
        s.music_speed.changed.connect(lambda v: self.settings.setValue("speed/music", v))
        for sig in (s.speed.changed, s.dub_on.toggled, s.music.valueChanged):
            sig.connect(lambda *_: self._music_speed_enabled())
        self._music_speed_enabled()
        s.btn_logo.clicked.connect(self.on_pick_logo)
        s.logo_on.toggled.connect(lambda _: (self._logo_changed(), self._update_estimate()))
        s.short_on.setChecked(str(self.settings.value("short/enabled", False)).lower() in ("true", "1"))
        s.short_on.toggled.connect(lambda on: (self.settings.setValue("short/enabled", on), self._update_estimate()))
        s.short_fill.set_value(self.settings.value("short/fill", "black", str))
        s.short_fill.changed.connect(lambda v: self.settings.setValue("short/fill", v))
        s.logo_corner.currentIndexChanged.connect(lambda _: self._logo_changed())
        s.logo_size.changed.connect(lambda _: self._logo_changed())
        s.logo_edge.toggled.connect(lambda _: self._logo_changed())
        s.logo_opacity.valueChanged.connect(lambda v: (s.logo_op_val.setText(f"{v}%"), self._logo_changed()))

        p = self.proc
        p.view.changed.connect(p.preview.set_mode)
        p.btn_cancel.clicked.connect(self.on_cancel)
        p.btn_pause.clicked.connect(self.on_pause)
        p.btn_watch.clicked.connect(self.on_watch_so_far)
        p.btn_open_video.clicked.connect(lambda: self.result_path and os.startfile(str(self.result_path)))
        p.btn_show.clicked.connect(self.on_show_in_folder)
        p.btn_again.clicked.connect(self.on_again)

    # ----------------------------------------------------------- helpers
    def _set_band(self, v):
        self.setup.preview.caption_top = v
        self.setup.preview.update()

    def _invalidate_clean(self):
        if self.setup.preview.cleaned is not None:
            self.setup.preview.set_cleaned(None)

    def _regions_changed(self):
        self._invalidate_clean()
        n = len(self.setup.preview.regions) + len(self.setup.preview.auto_boxes)
        self.setup.wm_sub.setText(f"{n} area{'s' if n != 1 else ''} marked · AI fill, no blur")
        self._update_estimate()

    def _update_time(self):
        if self.info:
            t = self._seek_time()
            self.setup.time_label.setText(f"{fmt_time(t)} / {fmt_time(self.info.duration)}")
            inside = any(a <= t <= b for a, b in self.cuts)
            self.setup.time_label.setStyleSheet(f"color: {T.RED if inside else T.TEXT_2};")
            self.setup.time_label.setToolTip("This part will be removed" if inside else "")
            self.setup.tracks.pos = t
            self.setup.tracks.update()

    def _busy(self, busy, text=""):
        s = self.setup
        for w in (s.cta, s.btn_download, s.btn_open, s.t_detect, s.t_test):
            w.setEnabled(not busy)
        if busy:
            s.est.setText(text)
            s.est_sub.setText("Working…")
        else:
            self._update_estimate()

    def _run_bg(self, fn, on_done, on_fail=None, progress=None, log=None, preview=None):
        if self.thread is not None:
            return False
        self.cancel_event.clear()
        self.pause_event.clear()
        self.thread = QThread()
        self.worker = Worker(fn)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        # Callbacks are stored and reached through bound methods of this window: PySide only
        # queues a cross-thread signal onto the UI thread when the receiver is a QObject method.
        self._cb = {"done": on_done, "fail": on_fail, "progress": progress, "log": log, "preview": preview}
        self.worker.progress.connect(self._bg_progress)
        self.worker.log.connect(self._bg_log)
        self.worker.preview.connect(self._bg_preview)
        self.worker.finished.connect(self._bg_done)
        self.worker.failed.connect(self._bg_fail)
        self.thread.start()
        return True

    def _bg_finish(self):
        self.thread.quit()
        self.thread.wait()
        self.thread = None

    def _bg_progress(self, stage, f):
        if self._cb.get("progress"):
            self._cb["progress"](stage, f)

    def _bg_log(self, msg):
        if self._cb.get("log"):
            self._cb["log"](msg)

    def _bg_preview(self, orig, cleaned, idx, total):
        if self._cb.get("preview"):
            self._cb["preview"](orig, cleaned, idx, total)

    def _bg_done(self, result):
        self._bg_finish()
        self._cb["done"](result)

    def _bg_fail(self, msg):
        self._bg_finish()
        if self._cb.get("fail"):
            self._cb["fail"](msg)
        elif msg != "Cancelled":
            QMessageBox.warning(self, "Something went wrong", msg[:1500])

    def _options(self) -> Options:
        s = self.setup
        engine, voice = s.voice.currentData()
        return Options(
            url=s.url.text().strip(), local_file=self.video_path, out_dir=self.out_dir,
            cuts=list(self.cuts) if self.video_path else [],
            cookies_file=self.cookies_file, cookies_browser=self.cookies_browser,
            remove_watermark=s.wm_on.isChecked(), watermark_regions=list(s.preview.regions),
            inpaint_engine=s.engine.value(), remove_captions=True,  # always: never keep the original captions
            caption_band_top=s.preview.caption_top, burn_subs=s.burn_on.isChecked(),
            soft_subs=s.soft_on.isChecked(), dub_audio=s.dub_on.isChecked(),
            whisper_model=s.accuracy.value(), translator=s.translator.value(),
            tts_engine=engine or "edge", voice=voice or "en-US-AriaNeural",
            original_volume=s.music.value() / 100,
            logo_path=self.logo_path if (s.logo_on.isChecked() and self.logo_path) else None,
            logo_corner=s.logo_corner.currentData(), logo_size=s.logo_size.value(),
            logo_opacity=s.logo_opacity.value() / 100, logo_edge=s.logo_edge.isChecked(),
            short_format=s.short_on.isChecked(), short_fill=s.short_fill.value(), speed=s.speed.value(),
            music_follows_speed=s.music_speed.value() == "video",
        )

    def _music_speed_enabled(self):
        """The music speed choice only matters when the speed changes and English voice + music are on."""
        s = self.setup
        s.music_speed.setEnabled(s.speed.value() != 1.0 and s.dub_on.isChecked() and s.music.value() > 0)

    def _estimate(self, o: Options) -> dict:
        """Rough per-step seconds, calibrated on a 2-core laptop CPU."""
        info = self.info
        if not info:
            return {}
        kept = sum(b - a for a, b in keep_ranges(info.duration, o.cuts)) if o.cuts else info.duration
        frames = info.frames * kept / max(0.1, info.duration)
        dur = max(1.0, kept)
        px = info.width * info.height / (854 * 480)
        lines = dur / 4
        est = {"download": 0 if o.local_file else dur * 0.15}
        speechy = o.burn_subs or o.soft_subs or o.dub_audio
        est["speech"] = dur * {"base": 0.15, "small": 0.4, "medium": 1.1}[o.whisper_model] + 10 + dur * 3.0 if speechy else 0  # + voice/music split
        est["translate"] = (3 + lines * 0.05 if o.translator == "google" else dur * 0.3) if speechy else 0
        est["voice"] = lines * 1.2 if o.dub_audio else 0  # the music was split off before recognising speech
        areas = (1 if o.remove_watermark else 0) + (0.7 if o.remove_captions else 0)
        per = {"migan": 1.4, "lama": 11.0, "opencv": 0.03}[o.inpaint_engine]
        rendering = areas > 0 or o.burn_subs or bool(o.logo_path) or o.short_format or o.speed != 1.0
        frames /= max(1.0, o.speed)  # frames dropped when speeding up are skipped
        enc_px = (1080 * 1920 / (854 * 480)) if o.short_format else px
        est["clean"] = (frames * (0.03 * enc_px + areas * per) + (dur * 0.05 if o.remove_captions else 0)) if rendering else 0
        if o.cuts:
            est["clean"] += info.duration * 0.3 * info.width * info.height / (1280 * 720)  # cutting re-encodes once
        est["export"] = 2 + dur * 0.01
        return est

    def _update_estimate(self, *_):
        s = self.setup
        if self.thread is not None:
            return
        if not self.info:
            s.est.setText("Estimated time appears after you load a video")
            s.est_sub.setText("Saves as “… [EN].mp4” with .srt")
            return
        total = sum(self._estimate(self._options()).values())
        s.est.setText(f"Estimated time on this PC: <b>{fmt_duration(total)}</b>")
        s.est_sub.setText("Saves as “… [EN].mp4” with .srt")

    # ------------------------------------------------------------ video
    def _set_video(self, path):
        from .ffmpeg_utils import probe

        self.video_path = str(path)
        self.info = probe(path)
        s = self.setup
        s.video_title.setText(Path(path).stem)
        i = self.info
        s.video_meta.setText(f"{i.width}×{i.height} · {i.fps:.0f} fps · {fmt_time(i.duration)}"
                             + ("" if i.has_audio else " · no audio"))
        s.preview.regions.clear()
        s.preview.auto_boxes.clear()
        s.tracks.set_data(i.duration, [], [])
        self.cuts, self.cut_mark = [], None
        s.speed.set_value(1.0)
        self._cuts_changed()
        s.chips["download"].set_state("done")
        s.chips["download"].text.setText("Downloaded" if "downloads" in str(path) else "Video loaded")
        self._load_preview()
        self._update_time()
        self._update_estimate()

    def _load_preview(self):
        if not self.video_path:
            return
        from .ffmpeg_utils import read_frame

        t = self._seek_time()
        self.setup.preview.set_frame(read_frame(self.video_path, t))

    # ------------------------------------------------------------- cuts
    def _seek_time(self):
        return self.info.duration * self.setup.seek.value() / 10000 if self.info else 0.0

    def on_mark_start(self):
        if self.info:
            self.cut_mark = self._seek_time()
            self._cuts_changed()

    def on_cut(self):
        if not self.info or self.cut_mark is None:
            return
        a, b = sorted((self.cut_mark, self._seek_time()))
        self.cut_mark = None
        if b - a >= 0.1:
            self.cuts.append((a, b))
        self._cuts_changed()

    def _remove_cut(self, i):
        if 0 <= i < len(self.cuts):
            self.cuts.pop(i)
            self._cuts_changed()

    def _cuts_changed(self):
        from .pipeline import keep_ranges

        s = self.setup
        has = self.info is not None
        s.btn_mark.setEnabled(has)
        s.btn_cut.setEnabled(has and self.cut_mark is not None)
        s.btn_undo_cut.setEnabled(bool(self.cuts))
        s.btn_mark.setText("Move start here" if self.cut_mark is not None else "Mark start")
        if has:
            keep = keep_ranges(self.info.duration, self.cuts)
            s.tracks.set_cuts(self.cuts, self.cut_mark)
            left = sum(b - a for a, b in keep)
        if self.cut_mark is not None:
            s.cut_info.setText(f"Start marked at {fmt_time(self.cut_mark)} · move to the end of the part, then Cut to here")
        elif self.cuts:
            gone = self.info.duration - left
            s.cut_info.setText(f"{len(self.cuts)} part{'s' if len(self.cuts) != 1 else ''} removed "
                               f"({fmt_time(gone)}) · new length {fmt_time(left / s.speed.value())}")
        else:
            s.cut_info.setText("Mark a part of the video to remove it")
        sp = s.speed.value()
        if sp == 1.0:
            s.speed_sub.setText("Normal speed")
        elif has:
            s.speed_sub.setText(f"{'Faster' if sp > 1 else 'Slower'} · result is {fmt_time(left / sp)} long")
        else:
            s.speed_sub.setText("Faster" if sp > 1 else "Slower")
        self._update_time()
        self._update_estimate()

    # ------------------------------------------------------------ actions
    def on_open(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open video", "", "Video (*.mp4 *.mkv *.flv *.webm *.mov *.avi)")
        if p:
            self._set_video(p)

    def on_download(self):
        url = self.setup.url.text().strip()
        if not url:
            self.setup.url.setFocus()
            return
        out = Path(self.out_dir) / "downloads"
        cf, cb = self.cookies_file, self.cookies_browser
        self.setup.chips["download"].set_state("active")

        def job(w):
            from .downloader import download

            return download(url, out, w.log.emit, lambda f: w.progress.emit("Downloading", f),
                            self.cancel_event, cf or None, cb or None)

        def prog(_, f):
            self.setup.est.setText(f"Downloading… {int(f * 100)}%")

        def done(p):
            self._busy(False)
            self._set_video(p)

        def fail(msg):
            self._busy(False)
            self.setup.chips["download"].set_state("pending")
            if msg != "Cancelled":
                from .downloader import _is_network_error
                tip = ("Tip: the video server couldn't be reached even after trying other servers. "
                       "Check your internet connection (or VPN / DNS) and press Download again."
                       if _is_network_error(msg) else
                       "Tip: for 1080p or members-only videos pick your browser "
                       "login next to the Download button.")
                QMessageBox.warning(self, "Download failed", msg[:1200] + "\n\n" + tip)

        if self._run_bg(job, done, fail, progress=prog):
            self._busy(True, "Downloading…")

    def on_view(self, mode):
        pv = self.setup.preview
        if mode != "original" and pv.cleaned is None and pv.frame is not None:
            self.on_test()
        pv.set_mode(mode)

    def on_draw_mode(self, on):
        self.setup.preview.draw_mode = on
        self.setup.preview.setCursor(Qt.CrossCursor if on else Qt.ArrowCursor)

    def on_clear(self):
        pv = self.setup.preview
        pv.regions.clear()
        pv.auto_boxes.clear()
        pv.set_cleaned(None)
        self.setup.view.set_value("original")
        pv.set_mode("original")
        self._regions_changed()

    def on_detect(self):
        if not self.video_path:
            return
        path, info, regions = self.video_path, self.info, list(self.setup.preview.regions)

        def job(w):
            from .masks import detect_watermark, mask_to_boxes

            m = detect_watermark(path, info, regions=regions or None, log=w.log.emit)
            return mask_to_boxes(m)

        def done(boxes):
            self._busy(False)
            self.setup.preview.auto_boxes = boxes if not regions else []
            if not boxes:
                QMessageBox.information(self, "No watermark found",
                                        "Nothing stays fixed on screen near the edges.\n"
                                        "Use the box tool to mark the watermark yourself.")
            self._regions_changed()
            self.setup.preview.update()

        def fail(msg):
            self._busy(False)
            QMessageBox.warning(self, "Detection failed", msg[:1200])

        if self._run_bg(job, done, fail):
            self._busy(True, "Looking for the watermark…")

    def on_test(self):
        pv = self.setup.preview
        if pv.frame is None:
            return
        frame, path, info = pv.frame.copy(), self.video_path, self.info
        regions = list(pv.regions)
        auto = list(pv.auto_boxes)
        o = self._options()

        def job(w):
            from .inpaint import Inpainter
            from .masks import detect_watermark

            mask = np.zeros(frame.shape[:2], np.uint8)
            if o.remove_watermark:
                if auto and not regions:
                    for x, y, bw, bh in auto:
                        mask[y:y + bh, x:x + bw] = 255
                else:
                    mask |= detect_watermark(path, info, samples=20, regions=regions or None, log=w.log.emit)
            if o.remove_captions:
                from rapidocr_onnxruntime import RapidOCR

                y0 = int(info.height * o.caption_band_top)
                try:
                    res, _ = RapidOCR()(frame[y0:])
                except Exception:
                    res = None
                for box, text, score in res or []:
                    if float(score) >= 0.5:
                        cv2.fillPoly(mask, [(np.array(box, np.float32) + [0, y0]).astype(np.int32)], 255)
                mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
            if not mask.any():
                return frame
            return Inpainter(o.inpaint_engine, w.log.emit).inpaint(frame, mask)

        def done(cleaned):
            self._busy(False)
            pv.set_cleaned(cleaned)
            if pv.mode == "original":
                self.setup.view.set_value("split")
                pv.set_mode("split")

        def fail(msg):
            self._busy(False)
            QMessageBox.warning(self, "Preview failed", msg[:1200])

        if self._run_bg(job, done, fail):
            self._busy(True, "Cleaning this frame…")

    def on_sample(self):
        engine, voice = self.setup.voice.currentData()
        text = "Hello! This is how your video will sound in English."

        def play():
            try:
                if engine == "offline":
                    import pyttsx3

                    e = pyttsx3.init()
                    e.say(text)
                    e.runAndWait()
                    return
                import asyncio
                import winsound

                import edge_tts

                from .ffmpeg_utils import run

                d = Path(tempfile.mkdtemp(prefix="voice_"))
                asyncio.run(edge_tts.Communicate(text, voice).save(str(d / "s.mp3")))
                run(["-i", str(d / "s.mp3"), str(d / "s.wav")])
                winsound.PlaySound(str(d / "s.wav"), winsound.SND_FILENAME)
            except Exception:
                pass

        threading.Thread(target=play, daemon=True).start()

    # -------------------------------------------------------- processing
    def on_start(self):
        s = self.setup
        if not self.video_path and not s.url.text().strip():
            s.url.setFocus()
            return
        if self.logo_path and not s.logo_on.isChecked():
            # a logo is chosen but switched off: easy to miss, and the whole render would go without it
            box = QMessageBox(QMessageBox.Question, "Channel logo is off",
                              f"Your logo ({Path(self.logo_path).name}) is chosen but switched off,\n"
                              "so it won't be on this video.", parent=self)
            add = box.addButton("Add my logo", QMessageBox.AcceptRole)
            box.addButton("No logo this time", QMessageBox.RejectRole)
            box.setDefaultButton(add)
            box.exec()
            if box.clickedButton() is add:
                s.logo_on.setChecked(True)
        o = self._options()
        self._est = self._estimate(o) if self.info else {}
        p = self.proc
        p.title.setText(s.video_title.text() if self.video_path else s.url.text().strip())
        p.sub.setText("Live preview appears while the video is being cleaned")
        p.preview.set_frame(None)
        p.log.clear()
        p.last_line.setText("")
        p.percent.setText("0%")
        p.eta_title.setText("Time left")
        p.eta.setText(fmt_duration(sum(self._est.values())) if self._est else "—")
        p.bar.setValue(0)
        p.render_bar.setValue(0)
        p.render_label.setText("")
        p.btn_watch.setEnabled(False)
        p.btn_pause.setText("Pause")
        p.set_finished(False)
        self._stage_state = {k: "pending" for k, _ in STAGES}
        self._cur = None
        self._frac = 0.0
        self._render_eta = None
        self._opts = o
        details = {"translate": "Google · free" if o.translator == "google" else "Offline",
                   "voice": s.voice.currentText().split(" · ")[0] if o.dub_audio else "Off"}
        for k, row in p.steps.items():
            row.set_state("pending", details.get(k, ""))
        if self.video_path:
            self._set_stage("download", "done", "Local file")
        if not o.dub_audio:
            self._set_stage("voice", "done", "Off")
        self.pages.setCurrentWidget(p)
        self._set_status("Working — you can minimise this window", T.ACCENT)
        self._t0 = time.time()
        self._pipe = Pipeline(o, lambda m: None, lambda a, b: None, self.cancel_event, self.pause_event)

        def job(w):
            self._pipe.log = w.log.emit
            self._pipe.progress = w.progress.emit
            self._pipe.preview = w.preview.emit
            return self._pipe.run()

        self._run_bg(job, self._on_done, self._on_fail, progress=self._on_progress,
                     log=self._on_log, preview=self._on_preview)

    def _set_stage(self, key, state, detail=None):
        self._stage_state[key] = state
        self.proc.steps[key].set_state(state, detail)
        self.setup.chips[key].set_state(state)

    def _activate(self, key):
        order = [k for k, _ in STAGES]
        for k in order[:order.index(key)]:
            if self._stage_state[k] in ("pending", "active"):
                self._set_stage(k, "done")
        if self._stage_state[key] != "active":
            self._set_stage(key, "active")
        self._cur = key

    def _on_log(self, msg):
        p = self.proc
        p.log.appendPlainText(msg)
        if "\n" not in msg:
            short = msg if len(msg) <= 70 else msg[:28] + " … " + msg[-38:]
            if msg.startswith("Finished: "):
                short = "Saved: " + Path(msg[10:]).name
            p.last_line.setText(short)
        m = re.search(r"Detected language: (\w+)", msg)
        if m:
            lang = m.group(1)
            self._set_stage("speech", "done", f"{LANG_NAMES.get(lang, lang)} detected")
            if lang == "en":
                self._set_stage("translate", "done", "Already English")
        if msg.startswith("No clear speech") or msg.startswith("No speech found"):
            # only music/singing: the language Whisper named was a guess, not speech it found
            self._set_stage("speech", "done", "No speech (music)")
            self._set_stage("translate", "done", "Nothing to translate")
        if msg.startswith("Translating"):
            self._activate("translate")
        if msg.startswith("Wrote") and "English captions" in msg:
            self._set_stage("translate", "done", msg.replace("Wrote ", "").replace(" English captions", " lines"))
        if "keeping original audio" in msg:
            self._set_stage("voice", "done", "Not needed")

    def _on_progress(self, stage, f):
        key = None
        if stage.startswith("Downloading"):
            key = "download"
        elif stage.startswith(("Separating", "Recognising")):
            key = "speech" if self._stage_state["speech"] != "done" else "translate"
        elif stage.startswith("Generating English voice"):
            key = "voice"
        elif stage.startswith(("Finding", "Rendering")):
            key = "clean"
        elif stage.startswith("Saving"):
            key = "export"
        if key is None:
            return
        self._activate(key)
        if key == "clean":
            if stage.startswith("Rendering"):
                m = re.search(r"ETA (\d+)m(\d+)s", stage)
                if m and f > 0.02:
                    self._render_eta = int(m.group(1)) * 60 + int(m.group(2))
                self.proc.steps["clean"].detail.setText(f"{int(f * 100)}%")
                self.proc.render_bar.setValue(int(f * 1000))
                self.proc.btn_watch.setEnabled(f >= 0.01)
                if self.info:
                    self.proc.render_label.setText(f"{fmt_time(self.info.duration * f)} / {fmt_time(self.info.duration)} rendered")
            else:
                self.proc.steps["clean"].detail.setText("Scanning…")
                f = 0.0
        elif key in ("download", "speech", "voice"):
            self.proc.steps[key].detail.setText(f"{int(f * 100)}%")
        self._frac = f
        self._update_overall()

    def _update_overall(self):
        est = self._est or {k: 1 for k, _ in STAGES}
        total = sum(est.values()) or 1
        done = sum(est.get(k, 0) for k, st in self._stage_state.items() if st == "done")
        cur = est.get(self._cur, 0) * self._frac if self._cur and self._stage_state[self._cur] == "active" else 0
        frac = min(0.99, (done + cur) / total)
        self.proc.percent.setText(f"{int(frac * 100)}%")
        self.proc.bar.setValue(int(frac * 1000))
        remaining = sum(est.get(k, 0) for k, st in self._stage_state.items() if st == "pending")
        if self._cur == "clean" and self._render_eta is not None:
            remaining += self._render_eta
        elif self._cur:
            remaining += est.get(self._cur, 0) * (1 - self._frac)
        self.proc.eta.setText(fmt_duration(remaining))

    def _on_preview(self, orig, cleaned, idx, total):
        p = self.proc
        p.preview.set_frame(orig, cleaned)
        p.sub.setText(f"Live preview · frame {idx + 1:,} of {total:,}")

    def _on_done(self, path):
        self.result_path = Path(path)
        for k, _ in STAGES:
            if self._stage_state[k] != "done":
                self._set_stage(k, "done")
        self._set_stage("export", "done", self.result_path.suffix.upper()[1:])
        self._set_stage("clean", "done", "Done")
        if self._opts.dub_audio and self.proc.steps["voice"].detail.text().endswith("%"):
            self._set_stage("voice", "done", self.setup.voice.currentText().split(" · ")[0])
        p = self.proc
        p.percent.setText("100%")
        p.bar.setValue(1000)
        p.eta_title.setText("Total time")
        p.eta.setText(fmt_duration(time.time() - self._t0).replace("≈ ", ""))
        p.render_bar.setValue(1000)
        p.set_finished(True)
        self._set_status("Finished", T.GREEN)
        if self._pipe.eng_segs and self.info:
            from .pipeline import to_source_time

            keep = self._pipe.keep
            m = (lambda t: to_source_time(t, keep)) if keep else (lambda t: t)
            self.setup.tracks.set_data(self.info.duration, [(m(s.start), m(s.end)) for s in self._pipe.eng_segs])
        QApplication.alert(self)

    def _on_fail(self, msg):
        p = self.proc
        if self._cur:
            self._set_stage(self._cur, "error", "Cancelled" if msg == "Cancelled" else "Failed")
        self._set_status("Cancelled" if msg == "Cancelled" else "Stopped by an error", T.RED)
        p.set_finished(True)
        p.btn_open_video.setVisible(False)
        p.btn_show.setVisible(False)
        p.btn_again.setText("Back")
        if msg != "Cancelled":
            p.last_line.setText(msg[:300])
            QMessageBox.warning(self, "Something went wrong", msg[:1500])

    def on_watch_so_far(self):
        """Open the part of the video rendered so far in the video player."""
        p = self.proc
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            pipe = getattr(self, "_pipe", None)
            path = pipe.watch_so_far() if pipe else None
        except Exception as e:  # never let a preview stop the real job
            path = None
            p.log.appendPlainText(f"Could not prepare the part rendered so far: {e}")
        finally:
            QApplication.restoreOverrideCursor()
        if path is None:
            p.last_line.setText("Not enough is rendered yet to watch - try again in a few seconds")
            return
        p.last_line.setText(f"Opened the first {p.render_label.text().split(' / ')[0]} of the translated video")
        os.startfile(str(path))

    def on_cancel(self):
        self.pause_event.clear()
        self.cancel_event.set()
        self._set_status("Cancelling…", T.AMBER)

    def on_pause(self):
        p = self.proc
        if self.pause_event.is_set():
            self.pause_event.clear()
            p.btn_pause.setText("Pause")
            self._set_status("Working — you can minimise this window", T.ACCENT)
        else:
            self.pause_event.set()
            p.btn_pause.setText("Resume")
            self._set_status("Paused", T.AMBER)

    def on_show_in_folder(self):
        import subprocess

        if self.result_path:
            subprocess.Popen(["explorer", "/select,", str(self.result_path)])

    def on_again(self):
        self.proc.btn_again.setText("New video")
        self._set_status(None)
        src = getattr(self, "_pipe", None) and self._pipe.source
        if src and not self.video_path:
            self._set_video(src)  # a URL run: keep the downloaded file loaded for re-runs
        for k, chip in self.setup.chips.items():
            chip.set_state("done" if k == "download" and self.video_path else "pending")
        self.pages.setCurrentWidget(self.setup)
        self._update_estimate()

    def closeEvent(self, e):
        if self.thread is not None:
            r = QMessageBox.question(self, "Stop processing?", "A video is still being processed. Stop it and quit?")
            if r != QMessageBox.Yes:
                e.ignore()
                return
            self.pause_event.clear()
            self.cancel_event.set()
            self.thread.quit()
            self.thread.wait(3000)
        e.accept()


def main():
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication([])
    app.setStyle("Fusion")
    app.setFont(T.font(10))
    app.setStyleSheet(T.stylesheet())
    w = MainWindow()
    w.show()
    app.exec()
