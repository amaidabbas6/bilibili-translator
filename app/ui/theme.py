"""Colours, fonts, the Qt stylesheet and line icons (dark 'studio' look from the mockup)."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

# ------------------------------------------------------------------ palette
BG = "#0B0D12"
INSET = "#0E1117"
SURFACE = "#12151C"
RAISED = "#1C212C"
SELECTED = "#252B38"
LINE = "#1E232E"
LINE_2 = "#252A36"
LINE_3 = "#2E3546"
TEXT = "#E8EAF0"
TEXT_2 = "#C9CFDB"
MUTED = "#9AA3B5"
ACCENT = "#6E8BFF"
ACCENT_HI = "#859CFF"
ACCENT_TEXT = "#B9C8FF"
AMBER = "#FFB547"
GREEN = "#3DD68C"
RED = "#FF8A94"

BODY_FONT = "Segoe UI Variable Text"
HEAD_FONT = "Segoe UI Variable Display"
MONO_FONT = "Cascadia Mono"

ASSETS = Path(__file__).resolve().parent / "assets"


def font(size: float = 10, weight=QFont.Normal, head: bool = False) -> QFont:
    f = QFont(HEAD_FONT if head else BODY_FONT)
    f.setFamilies([HEAD_FONT if head else BODY_FONT, "Segoe UI", "Arial"])
    f.setPointSizeF(size)
    f.setWeight(weight)
    return f


# -------------------------------------------------------------------- icons
# 24x24 stroke icons (drawn for this app); "{c}" is replaced by the colour.
_ICONS = {
    "link": '<path d="M10 13a5 5 0 0 0 7.5.5l3-3a5 5 0 0 0-7-7l-1.7 1.7"/><path d="M14 11a5 5 0 0 0-7.5-.5l-3 3a5 5 0 0 0 7 7l1.7-1.7"/>',
    "download": '<path d="M12 4v11M7 10l5 5 5-5M5 20h14"/>',
    "folder": '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
    "file": '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5M10 12l5 3-5 3z"/>',
    "settings": '<circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M4.9 4.9l2.1 2.1M17 17l2.1 2.1M2 12h3M19 12h3M4.9 19.1L7 17M17 7l2.1-2.1"/>',
    "draw": '<rect x="4" y="4" width="16" height="16" rx="2" stroke-dasharray="3 3"/><path d="M12 9v6M9 12h6"/>',
    "sparkle": '<path d="M12 3l1.8 4.6L18.5 9l-4.7 1.4L12 15l-1.8-4.6L5.5 9l4.7-1.4z"/><path d="M18 15l.9 2.1L21 18l-2.1.9L18 21l-.9-2.1L15 18l2.1-.9z"/>',
    "eye": '<path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
    "trash": '<path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/>',
    "eraser": '<path d="M15 4l5 5L9 20H4v-5z"/><path d="M12.5 6.5l5 5"/>',
    "captions": '<rect x="3" y="5" width="18" height="14" rx="2"/><path d="M7 15h4M13 15h4M7 11h10"/>',
    "mic": '<path d="M12 3a3 3 0 0 0-3 3v6a3 3 0 0 0 6 0V6a3 3 0 0 0-3-3z"/><path d="M19 11a7 7 0 0 1-14 0M12 18v3"/>',
    "play": '<path d="M7 4.5v15l13-7.5z" fill="{c}"/>',
    "pause": '<path d="M8 5v14M16 5v14" stroke-width="3"/>',
    "check": '<path d="M5 12l5 5 9-10" stroke-width="3"/>',
    "arrow": '<path d="M5 12h14M13 6l6 6-6 6"/>',
    "compare": '<path d="M9 6l-6 6 6 6M15 6l6 6-6 6"/>',
    "chevron_down": '<path d="M6 9l6 6 6-6"/>',
    "chevron_up": '<path d="M6 15l6-6 6 6"/>',
    "image": '<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="9" cy="10" r="2"/><path d="M21 16l-5-5-9 9"/>',
    "film": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 4v16M17 4v16M3 9h4M3 15h4M17 9h4M17 15h4"/>',
}


def icon_pixmap(name: str, color: str = TEXT_2, size: int = 18, dpr: float = 2.0) -> QPixmap:
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{c}" '
           'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">' + _ICONS[name] + "</svg>")
    r = QSvgRenderer(QByteArray(svg.replace("{c}", color).encode()))
    pm = QPixmap(int(size * dpr), int(size * dpr))
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    r.render(p, QRectF(0, 0, size * dpr, size * dpr))
    p.end()
    pm.setDevicePixelRatio(dpr)
    return pm


def icon(name: str, color: str = TEXT_2, size: int = 18) -> QIcon:
    return QIcon(icon_pixmap(name, color, size))


def logo_pixmap(size: int = 28, dpr: float = 2.0) -> QPixmap:
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 28 28"><rect width="28" height="28" rx="8" fill="{ACCENT}"/>'
           f'<path d="M9 9.5h6.5M12.2 9.5c0 4-1.6 7-4 8.5M11 13.5c1.4 2 3.2 3.4 5 4M15.5 19l3-8 3 8M16.4 16.8h4.2" '
           f'stroke="{BG}" stroke-width="1.8" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>')
    r = QSvgRenderer(QByteArray(svg.encode()))
    pm = QPixmap(int(size * dpr), int(size * dpr))
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    r.render(p, QRectF(0, 0, size * dpr, size * dpr))
    p.end()
    pm.setDevicePixelRatio(dpr)
    return pm


def _chevron_file() -> str:
    ASSETS.mkdir(exist_ok=True)
    f = ASSETS / "chevron.png"
    if not f.exists():
        icon_pixmap("chevron_down", MUTED, 14, 2.0).save(str(f))
    return f.as_posix()


def rgba(hex_color: str, alpha: float) -> str:
    c = QColor(hex_color)
    return f"rgba({c.red()},{c.green()},{c.blue()},{int(alpha * 255)})"


def stylesheet() -> str:
    return f"""
* {{ font-family: "{BODY_FONT}", "Segoe UI"; font-size: 10pt; color: {TEXT}; }}
QMainWindow, #root, #page {{ background: {BG}; }}
QWidget#transparent {{ background: transparent; }}
#header {{ border-bottom: 1px solid {LINE}; }}
#footer {{ background: {INSET}; border-top: 1px solid {LINE}; }}
#card {{ background: {SURFACE}; border: 1px solid {LINE}; border-radius: 16px; }}
#cardHead {{ border-bottom: 1px solid {LINE}; }}
#inset {{ background: {INSET}; border-radius: 10px; }}
#urlBox {{ background: {SURFACE}; border: 1px solid {LINE_3}; border-radius: 12px; }}
#urlBox[focus="true"] {{ border-color: {ACCENT}; }}
QLineEdit#url {{ background: transparent; border: 0; font-size: 11pt; selection-background-color: {ACCENT}; }}
QLabel {{ background: transparent; }}
QLabel#muted {{ color: {MUTED}; font-size: 9pt; }}
QLabel#title {{ font-family: "{HEAD_FONT}"; font-size: 12pt; font-weight: 600; }}
QLabel#h2 {{ font-family: "{HEAD_FONT}"; font-size: 11pt; font-weight: 600; }}
QLabel#pill {{ color: {MUTED}; border: 1px solid {LINE_2}; border-radius: 10px; padding: 2px 9px; font-size: 9pt; }}
QLabel#big {{ font-family: "{HEAD_FONT}"; font-size: 40pt; font-weight: 600; }}
QLabel#mono {{ font-family: "{MONO_FONT}", Consolas; font-size: 9pt; color: {MUTED}; }}

QPushButton {{ min-height: 36px; padding: 0 14px; border: 1px solid {LINE_3}; border-radius: 10px;
              color: {TEXT_2}; background: transparent; }}
QPushButton:hover {{ background: #161A22; border-color: #3A4257; }}
QPushButton:pressed {{ background: {RAISED}; }}
QPushButton:disabled {{ color: #5C6578; border-color: {LINE_2}; }}
QPushButton#primary {{ background: {ACCENT}; color: {BG}; border: 0; font-weight: 600; }}
QPushButton#primary:hover {{ background: {ACCENT_HI}; }}
QPushButton#primary:disabled {{ background: #2A3350; color: #6B7590; }}
QPushButton#cta {{ background: {ACCENT}; color: {BG}; border: 0; font-family: "{HEAD_FONT}";
                  font-size: 12pt; font-weight: 600; padding: 0 26px; min-height: 50px; border-radius: 12px; }}
QPushButton#cta:hover {{ background: {ACCENT_HI}; }}
QPushButton#cta:disabled {{ background: #2A3350; color: #6B7590; }}
QPushButton#danger {{ border-color: #5A2A30; color: {RED}; }}
QPushButton#danger:hover {{ background: #22151A; }}
QPushButton#ghost {{ border: 0; background: {RAISED}; border-radius: 8px; min-height: 32px; }}
QPushButton#flat {{ border: 0; text-align: left; padding: 0 16px; min-height: 44px; border-radius: 0; }}
QPushButton#flat:hover {{ background: #161A22; }}
QPushButton#seg {{ border: 0; border-radius: 7px; min-height: 30px; padding: 0 10px; color: {MUTED}; font-weight: 500; }}
QPushButton#seg:hover {{ color: {TEXT}; background: transparent; }}
QPushButton#seg:checked {{ background: {SELECTED}; color: {TEXT}; }}
QFrame#segWrap {{ background: {INSET}; border: 1px solid {LINE}; border-radius: 10px; }}
QToolButton {{ background: transparent; border: 0; border-radius: 8px; padding: 0; }}
QToolButton:hover {{ background: {RAISED}; }}
QToolButton:checked {{ background: {SELECTED}; }}
QToolButton::menu-indicator {{ image: none; width: 0; }}
QToolButton#chip {{ border: 1px solid {LINE_3}; border-radius: 12px; padding: 0 14px; color: {TEXT_2}; min-height: 46px; }}
QToolButton#chip::menu-indicator {{ image: none; width: 0; }}
QFrame#toolbar {{ background: rgba(11,13,18,205); border: 1px solid rgba(255,255,255,22); border-radius: 12px; }}

QSlider::groove:horizontal {{ height: 6px; background: {LINE_2}; border-radius: 3px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 3px; }}
QSlider::handle:horizontal {{ background: #FFFFFF; width: 16px; height: 16px; margin: -5px 0; border-radius: 8px; }}
QSlider#green::sub-page:horizontal {{ background: {GREEN}; }}

QComboBox {{ min-height: 40px; padding: 0 12px; background: {INSET}; border: 1px solid {LINE_2};
            border-radius: 10px; color: {TEXT}; }}
QComboBox:hover {{ border-color: {LINE_3}; }}
QComboBox::drop-down {{ border: 0; width: 30px; }}
QComboBox::down-arrow {{ image: url({_chevron_file()}); width: 14px; height: 14px; }}
QComboBox QAbstractItemView {{ background: #161A22; border: 1px solid {LINE_2}; selection-background-color: {SELECTED};
                              outline: 0; padding: 4px; }}

QProgressBar {{ background: {LINE_2}; border: 0; border-radius: 4px; max-height: 8px; min-height: 8px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 4px; }}
QPlainTextEdit {{ background: {INSET}; border: 0; border-radius: 10px; color: {MUTED};
                 font-family: "{MONO_FONT}", Consolas; font-size: 9pt; padding: 8px; }}
QScrollArea {{ border: 0; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {LINE_2}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QMenu {{ background: #161A22; border: 1px solid {LINE_2}; border-radius: 10px; padding: 6px; }}
QMenu::item {{ padding: 8px 16px; border-radius: 6px; color: {TEXT}; }}
QMenu::item:selected {{ background: {SELECTED}; }}
QMenu::separator {{ height: 1px; background: {LINE_2}; margin: 4px 8px; }}
QToolTip {{ background: #161A22; color: {TEXT}; border: 1px solid {LINE_2}; padding: 6px; }}
QMessageBox, QDialog {{ background: {SURFACE}; }}
QMessageBox QLabel {{ color: {TEXT}; }}
"""
