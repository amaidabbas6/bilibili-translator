"""Custom widgets for the redesigned UI."""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import (QEasingCurve, QPointF, QRect, QRectF, QSize, Qt, QTimer,
                            QVariantAnimation, Signal)
from PySide6.QtGui import QColor, QCursor, QFont, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QAbstractButton, QButtonGroup, QFrame, QHBoxLayout, QLabel,
                               QPushButton, QSizePolicy, QToolButton, QVBoxLayout, QWidget)

from . import theme as T


# ------------------------------------------------------------------ switch
class Toggle(QAbstractButton):
    """iOS-style switch (accessible: checkable button)."""

    def __init__(self, checked=True, label=""):
        super().__init__()
        self.setCheckable(True)
        self.setChecked(checked)
        self.setCursor(Qt.PointingHandCursor)
        self.setAccessibleName(label)
        self._pos = 1.0 if checked else 0.0
        self._anim = QVariantAnimation(self, duration=140, easingCurve=QEasingCurve.OutCubic)
        self._anim.valueChanged.connect(self._set_pos)
        self.toggled.connect(self._animate)

    def _set_pos(self, v):
        self._pos = float(v)
        self.update()

    def _animate(self, on):
        self._anim.stop()
        self._anim.setStartValue(self._pos)
        self._anim.setEndValue(1.0 if on else 0.0)
        self._anim.start()

    def sizeHint(self):
        return QSize(42, 24)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        off, on = QColor("#2A303D"), QColor(T.ACCENT)
        c = QColor(
            int(off.red() + (on.red() - off.red()) * self._pos),
            int(off.green() + (on.green() - off.green()) * self._pos),
            int(off.blue() + (on.blue() - off.blue()) * self._pos),
        )
        if not self.isEnabled():
            c = QColor("#20242E")
        p.setPen(Qt.NoPen)
        p.setBrush(c)
        p.drawRoundedRect(QRectF(0, 0, 42, 24), 12, 12)
        knob = QColor("#FFFFFF") if self._pos > 0.5 else QColor(T.MUTED)
        p.setBrush(knob)
        x = 3 + self._pos * 18
        p.drawEllipse(QRectF(x, 3, 18, 18))


# --------------------------------------------------------------- segmented
class Segmented(QFrame):
    changed = Signal(object)

    def __init__(self, options: list[tuple[str, object]], current=None, compact=False):
        super().__init__()
        self.setObjectName("segWrap")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(3, 3, 3, 3)
        lay.setSpacing(4)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self._values = {}
        for i, (label, value) in enumerate(options):
            b = QPushButton(label)
            b.setObjectName("seg")
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            if compact:
                b.setMinimumHeight(28)
            self.group.addButton(b, i)
            self._values[i] = value
            lay.addWidget(b)
            if value == current or (current is None and i == 0):
                b.setChecked(True)
        self.group.idClicked.connect(lambda i: self.changed.emit(self._values[i]))

    def value(self):
        return self._values[self.group.checkedId()]

    def set_value(self, value):
        for i, v in self._values.items():
            if v == value:
                self.group.button(i).setChecked(True)


# ------------------------------------------------------------------- cards
def card(margins=(16, 16, 16, 16), spacing=14) -> tuple[QFrame, QVBoxLayout]:
    f = QFrame()
    f.setObjectName("card")
    lay = QVBoxLayout(f)
    lay.setContentsMargins(*margins)
    lay.setSpacing(spacing)
    return f, lay


def icon_tile(name: str, color: str) -> QLabel:
    lab = QLabel()
    lab.setFixedSize(34, 34)
    lab.setAlignment(Qt.AlignCenter)
    lab.setPixmap(T.icon_pixmap(name, color, 17))
    lab.setStyleSheet(f"background: {T.rgba(color, 0.14)}; border-radius: 9px;")
    return lab


def label(text: str, obj: str = "", wrap=False) -> QLabel:
    lab = QLabel(text)
    if obj:
        lab.setObjectName(obj)
    lab.setWordWrap(wrap)
    return lab


def card_header(icon_name, color, title, subtitle, toggle: Toggle | None = None):
    row = QHBoxLayout()
    row.setSpacing(10)
    row.addWidget(icon_tile(icon_name, color))
    col = QVBoxLayout()
    col.setSpacing(0)
    col.addWidget(label(title, "h2"))
    sub = label(subtitle, "muted")
    col.addWidget(sub)
    row.addLayout(col, 1)
    if toggle:
        row.addWidget(toggle, 0, Qt.AlignVCenter)
    return row, sub


def setting_row(text: str, widget: QWidget) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setSpacing(12)
    row.addWidget(QLabel(text), 1)
    row.addWidget(widget, 0, Qt.AlignVCenter)
    return row


def inset_row(text: str, widget: QWidget) -> QFrame:
    f = QFrame()
    f.setObjectName("inset")
    lay = QHBoxLayout(f)
    lay.setContentsMargins(12, 8, 8, 8)
    lay.addWidget(label(text, "muted"), 1)
    lay.addWidget(widget)
    return f


def tool_button(icon_name: str, tip: str, checkable=False) -> QToolButton:
    b = QToolButton()
    b.setIcon(T.icon(icon_name, T.TEXT, 18))
    b.setIconSize(QSize(18, 18))
    b.setFixedSize(36, 36)
    b.setToolTip(tip)
    b.setAccessibleName(tip)
    b.setCheckable(checkable)
    b.setCursor(Qt.PointingHandCursor)
    return b


# ------------------------------------------------------------- stage chips
class StageChip(QFrame):
    """Small pill in the footer: pending / active / done."""

    def __init__(self, text):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 4, 10, 4)
        lay.setSpacing(6)
        self.dot = QLabel()
        self.dot.setFixedSize(6, 6)
        self.text = QLabel(text)
        lay.addWidget(self.dot)
        lay.addWidget(self.text)
        self.set_state("pending")

    def set_state(self, state):
        color = {"done": T.GREEN, "active": T.ACCENT}.get(state)
        self.dot.setVisible(color is not None)
        if color:
            self.dot.setStyleSheet(f"background:{color}; border-radius:3px;")
        border = T.ACCENT if state == "active" else T.LINE_2
        self.setStyleSheet(f"StageChip {{ border: 1px solid {border}; border-radius: 13px; }}"
                           f"QLabel {{ color: {T.TEXT if state != 'pending' else T.MUTED}; font-size: 9pt; }}")


# --------------------------------------------------------------- step list
class StageIcon(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(24, 24)
        self.state = "pending"
        self._angle = 0
        self._timer = QTimer(self, interval=40)
        self._timer.timeout.connect(self._spin)

    def _spin(self):
        self._angle = (self._angle + 12) % 360
        self.update()

    def set_state(self, state):
        self.state = state
        self._timer.start() if state == "active" else self._timer.stop()
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(2, 2, 20, 20)
        if self.state == "done":
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(61, 214, 140, 40))
            p.drawEllipse(QRectF(0, 0, 24, 24))
            p.drawPixmap(5, 5, T.icon_pixmap("check", T.GREEN, 14))
        elif self.state == "active":
            p.setPen(QPen(QColor(T.LINE_2), 3))
            p.drawEllipse(r)
            p.setPen(QPen(QColor(T.ACCENT), 3, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(r, -self._angle * 16, 100 * 16)
        elif self.state == "error":
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(255, 138, 148, 50))
            p.drawEllipse(QRectF(0, 0, 24, 24))
            p.setPen(QPen(QColor(T.RED), 2.4, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(QPointF(8, 8), QPointF(16, 16))
            p.drawLine(QPointF(16, 8), QPointF(8, 16))
        else:
            p.setPen(QPen(QColor(T.LINE_3), 2))
            p.drawEllipse(r)


class StepRow(QFrame):
    def __init__(self, title):
        super().__init__()
        self.setMinimumHeight(42)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 4, 10, 4)
        lay.setSpacing(12)
        self.icon = StageIcon()
        self.title = QLabel(title)
        self.detail = label("", "muted")
        lay.addWidget(self.icon)
        lay.addWidget(self.title, 1)
        lay.addWidget(self.detail)
        self.set_state("pending")

    def set_state(self, state, detail=None):
        self.icon.set_state(state)
        if detail is not None:
            self.detail.setText(detail)
        if state == "active":
            self.setStyleSheet(f"StepRow {{ background: {T.rgba(T.ACCENT, 0.10)}; border-radius: 10px; }}")
            self.title.setStyleSheet("font-weight: 600;")
            self.detail.setStyleSheet(f"color: {T.ACCENT_TEXT};")
        else:
            self.setStyleSheet("StepRow { background: transparent; }")
            self.title.setStyleSheet(f"color: {T.MUTED};" if state == "pending" else "")
            self.detail.setStyleSheet("")


# ------------------------------------------------------------------ preview
def _qimage(bgr: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()


def _pill(p: QPainter, x, y, text, bg, fg, anchor_right=False):
    f = T.font(9, QFont.DemiBold)
    p.setFont(f)
    w = p.fontMetrics().horizontalAdvance(text) + 16
    h = 24
    if anchor_right:
        x -= w
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(bg))
    p.drawRoundedRect(QRectF(x, y, w, h), 6, 6)
    p.setPen(QColor(fg))
    p.drawText(QRectF(x, y, w, h), Qt.AlignCenter, text)


class Preview(QWidget):
    """Video frame with watermark boxes, draggable caption line, box drawing and split compare."""
    regions_changed = Signal()
    band_changed = Signal(float)

    def __init__(self, interactive=True):
        super().__init__()
        self.interactive = interactive
        self.setMinimumSize(480, 270)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self.frame: np.ndarray | None = None
        self.cleaned: np.ndarray | None = None
        self._img = self._img_clean = None
        self.mode = "original"  # original | cleaned | split
        self.split = 0.5
        self.regions: list[tuple[int, int, int, int]] = []
        self.auto_boxes: list[tuple[int, int, int, int]] = []
        self.caption_top = 0.62
        self.show_band = True
        self.draw_mode = False
        self.empty_text = "Paste a video address above, or open a file from this PC"
        self._drag = None  # ("box", p0, p1) | ("band",) | ("split",)
        self.logo = None  # (QImage, corner, size, opacity) drawn on the output picture

    def heightForWidth(self, w):
        return int(w * 9 / 16)

    def hasHeightForWidth(self):
        return True

    def sizeHint(self):
        return QSize(960, 540)

    # data
    def set_frame(self, bgr, cleaned=None):
        self.frame = bgr
        self._img = _qimage(bgr) if bgr is not None else None
        self.set_cleaned(cleaned)

    def set_cleaned(self, bgr):
        self.cleaned = bgr
        self._img_clean = _qimage(bgr) if bgr is not None else None
        self.update()

    def set_mode(self, mode):
        self.mode = mode
        self.update()

    def set_logo(self, logo):
        self.logo = logo
        self.update()

    def _paint_logo(self, p, ox, oy, dw, dh, s):
        from ..render import logo_height, logo_position

        img, corner, size, opacity = self.logo
        H, W = self.frame.shape[:2]
        lh = logo_height(W, H, size)
        lw = max(8, round(img.width() * lh / img.height()))
        x, y = logo_position(W, H, lw, lh, corner)
        p.save()
        if self.mode == "split" and self._img_clean is not None:
            cx = ox + dw * self.split
            p.setClipRect(QRectF(cx, oy, ox + dw - cx, dh))
        p.setOpacity(opacity)
        p.drawImage(QRectF(ox + x * s, oy + y * s, lw * s, lh * s), img)
        p.restore()

    # geometry
    def _geom(self):
        h, w = self.frame.shape[:2]
        s = min(self.width() / w, self.height() / h)
        dw, dh = w * s, h * s
        return s, (self.width() - dw) / 2, (self.height() - dh) / 2, dw, dh

    def _band_y(self):
        s, ox, oy, dw, dh = self._geom()
        return oy + dh * self.caption_top

    # painting
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor(T.INSET))
        if self._img is None:
            p.drawPixmap(self.width() // 2 - 20, self.height() // 2 - 44, T.icon_pixmap("film", T.MUTED, 40))
            p.setPen(QColor(T.MUTED))
            p.setFont(T.font(10.5))
            p.drawText(QRectF(0, self.height() / 2 + 8, self.width(), 30), Qt.AlignHCenter, self.empty_text)
            return
        s, ox, oy, dw, dh = self._geom()
        target = QRectF(ox, oy, dw, dh)
        clean = self._img_clean
        if self.mode == "cleaned" and clean is not None:
            p.drawImage(target, clean)
        elif self.mode == "split" and clean is not None:
            p.drawImage(target, self._img)
            cx = ox + dw * self.split
            p.save()
            p.setClipRect(QRectF(cx, oy, ox + dw - cx, dh))
            p.drawImage(target, clean)
            p.restore()
        else:
            p.drawImage(target, self._img)

        if self.logo is not None:
            self._paint_logo(p, ox, oy, dw, dh, s)

        showing_original = self.mode == "original" or clean is None
        if self.interactive and showing_original:
            for i, (x, y, w, h) in enumerate(self.auto_boxes + self.regions):
                r = QRectF(ox + x * s, oy + y * s, w * s, h * s)
                p.setPen(QPen(QColor(T.AMBER), 2))
                p.setBrush(QColor(255, 181, 71, 22))
                p.drawRoundedRect(r, 5, 5)
            boxes = self.auto_boxes + self.regions
            if boxes:
                x, y, w, h = boxes[0]
                tag = "Watermark · auto-detected" if self.auto_boxes else "Watermark"
                _pill(p, ox + (x + w) * s, min(oy + (y + h) * s + 6, oy + dh - 30), tag, T.AMBER, "#1A1206", True)
            if self.show_band:
                by = self._band_y()
                p.setPen(QPen(QColor(110, 139, 255, 230), 2, Qt.DashLine))
                p.drawLine(QPointF(ox, by), QPointF(ox + dw, by))
                _pill(p, ox + 12, by - 30, "Caption area · drag to adjust", T.ACCENT, T.BG)
        if self._drag and self._drag[0] == "box":
            p.setPen(QPen(QColor(T.AMBER), 1.5, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            p.drawRect(QRectF(self._drag[1], self._drag[2]).normalized())

        if self.mode == "split" and clean is not None:
            cx = ox + dw * self.split
            p.setPen(QPen(QColor("#FFFFFF"), 2))
            p.drawLine(QPointF(cx, oy), QPointF(cx, oy + dh))
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#FFFFFF"))
            p.drawEllipse(QPointF(cx, oy + dh / 2), 20, 20)
            p.drawPixmap(int(cx - 9), int(oy + dh / 2 - 9), T.icon_pixmap("compare", T.BG, 18))
            _pill(p, ox + 12, oy + 12, "Before", "#CC0B0D12", T.TEXT)
            _pill(p, ox + dw - 12, oy + 12, "After", T.ACCENT, T.BG, True)

    # mouse
    def _near_band(self, pos):
        return (self.interactive and self.show_band and self.frame is not None
                and abs(pos.y() - self._band_y()) < 8 and self.mode == "original")

    def _near_split(self, pos):
        if self.frame is None or self.mode != "split" or self.cleaned is None:
            return False
        s, ox, oy, dw, dh = self._geom()
        return abs(pos.x() - (ox + dw * self.split)) < 22

    def mousePressEvent(self, e):
        if self.frame is None or e.button() != Qt.LeftButton:
            return
        pos = e.position()
        if self._near_split(pos):
            self._drag = ("split",)
        elif self._near_band(pos) and not self.draw_mode:
            self._drag = ("band",)
        elif self.draw_mode and self.interactive:
            self._drag = ("box", pos, pos)

    def mouseMoveEvent(self, e):
        pos = e.position()
        if self._drag is None:
            if self._near_split(pos):
                self.setCursor(Qt.SizeHorCursor)
            elif self._near_band(pos) and not self.draw_mode:
                self.setCursor(Qt.SizeVerCursor)
            else:
                self.setCursor(Qt.CrossCursor if self.draw_mode else Qt.ArrowCursor)
            return
        s, ox, oy, dw, dh = self._geom()
        if self._drag[0] == "split":
            self.split = min(1.0, max(0.0, (pos.x() - ox) / dw))
        elif self._drag[0] == "band":
            # up only: below the default the line would hide captions from the search
            self.caption_top = min(0.62, max(0.2, (pos.y() - oy) / dh))
            self.band_changed.emit(self.caption_top)
        else:
            self._drag = ("box", self._drag[1], pos)
        self.update()

    def mouseReleaseEvent(self, e):
        d, self._drag = self._drag, None
        if not d or d[0] != "box":
            self.update()
            return
        r = QRectF(d[1], d[2]).normalized()
        s, ox, oy, _, _ = self._geom()
        H, W = self.frame.shape[:2]
        x, y = max(0, int((r.x() - ox) / s)), max(0, int((r.y() - oy) / s))
        w, h = min(int(r.width() / s), W - x), min(int(r.height() / s), H - y)
        if w > 4 and h > 4:
            self.regions.append((x, y, w, h))
            self.regions_changed.emit()
        self.update()


# ---------------------------------------------------------------- timeline
class Tracks(QWidget):
    """Speech, caption and edit lanes under the preview.

    The "Removed" lane shows the parts cut out of the video in red; clicking one
    puts that part back (``cut_clicked`` with its index).
    """

    cut_clicked = Signal(int)
    LANE_X = 86

    def __init__(self):
        super().__init__()
        self.setFixedHeight(88)
        self.duration = 0.0
        self.speech: list[tuple[float, float]] = []
        self.captions: list[tuple[float, float]] = []
        self.cuts: list[tuple[float, float]] = []
        self.mark: float | None = None  # start of a cut being marked
        self.pos = 0.0
        self.setMouseTracking(True)

    def set_data(self, duration, speech=None, captions=None):
        self.duration = duration
        if speech is not None:
            self.speech = speech
        if captions is not None:
            self.captions = captions
        self.update()

    def set_cuts(self, cuts, mark=None):
        self.cuts, self.mark = list(cuts), mark
        self.update()

    def _x(self, t):
        return self.LANE_X + (self.width() - self.LANE_X) * t / self.duration

    def _cut_at(self, pos):
        if self.duration <= 0 or not 60 <= pos.y() <= 84:
            return None
        for i, (a, b) in enumerate(self.cuts):
            if self._x(a) - 3 <= pos.x() <= self._x(b) + 3:
                return i
        return None

    def mouseMoveEvent(self, e):
        i = self._cut_at(e.position())
        self.setCursor(Qt.PointingHandCursor if i is not None else Qt.ArrowCursor)
        self.setToolTip("Click to put this part back" if i is not None else "")

    def mousePressEvent(self, e):
        i = self._cut_at(e.position())
        if i is not None and e.button() == Qt.LeftButton:
            self.cut_clicked.emit(i)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setFont(T.font(9))
        red = QColor(T.RED)
        lanes = [("Speech", self.speech, QColor("#2C3757"), QColor(T.ACCENT)),
                 ("Captions", self.captions, QColor("#3A2E1A"), QColor(T.AMBER)),
                 ("Removed", self.cuts, QColor(255, 138, 148, 150), red)]
        x0 = self.LANE_X
        for i, (name, segs, col, hi) in enumerate(lanes):
            y = i * 30
            p.setPen(QColor(T.MUTED))
            p.drawText(QRectF(0, y, 80, 24), Qt.AlignVCenter, name)
            lane = QRectF(x0, y, self.width() - x0, 24)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(T.INSET))
            p.drawRoundedRect(lane, 6, 6)
            if name == "Removed" and self.mark is not None and self.duration > 0:
                xm = self._x(self.mark)
                xp = self._x(self.pos)
                p.setBrush(QColor(255, 138, 148, 60))
                p.drawRect(QRectF(min(xm, xp), y + 3, abs(xp - xm), 18))
                p.setPen(QPen(red, 2))
                p.drawLine(QPointF(xm, y), QPointF(xm, y + 24))
                p.setPen(Qt.NoPen)
            if not segs or self.duration <= 0:
                if name == "Removed" and self.mark is not None:
                    continue
                p.setPen(QColor("#5C6578"))
                p.drawText(lane.adjusted(10, 0, 0, 0), Qt.AlignVCenter,
                           {"Speech": "appears after processing", "Captions": "appears after scanning",
                            "Removed": "nothing cut · use Mark start / Cut to here"}[name])
                continue
            for a, b in segs:
                xa, xb = self._x(a), self._x(b)
                active = a <= self.pos <= b
                p.setBrush(hi if active else col)
                p.drawRoundedRect(QRectF(xa, y + 3, max(2.0, xb - xa), 18), 4, 4)
        if self.duration > 0:  # playhead
            xp = self._x(self.pos)
            p.setPen(QPen(QColor(255, 255, 255, 140), 1))
            p.drawLine(QPointF(xp, 0), QPointF(xp, self.height()))
