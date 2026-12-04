"""Draw English captions directly onto full-resolution frames (crisp, no re-scaling)."""
from __future__ import annotations

import math
from bisect import bisect_right
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONTS = [
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
]


def _font(size: int):
    for f in _FONTS:
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size)


# ----------------------------------------------------------------------- logo
LOGO_SIZES = {"small": 0.10, "medium": 0.14, "large": 0.20}  # logo height as a share of the frame's shorter side
LOGO_CORNERS = ("top-left", "top-right", "bottom-left", "bottom-right")


def load_logo(path) -> Image.Image:
    """Logo as RGBA, trimmed to its visible part.

    A logo saved without transparency (e.g. a JPG on a plain white card) gets its
    flat background colour made transparent, so only the mark itself is drawn.
    """
    img = Image.open(path).convert("RGBA")
    a = np.asarray(img).copy()
    if a[..., 3].min() == 255:
        border = np.concatenate([a[0, :, :3], a[-1, :, :3], a[:, 0, :3], a[:, -1, :3]]).astype(np.int16)
        bg = np.median(border, axis=0)
        if np.abs(border - bg).max(axis=1).mean() < 12:  # a plain, single-colour background
            dist = np.abs(a[..., :3].astype(np.int16) - bg).max(axis=2)
            a[..., 3] = np.clip((dist - 12) * 12, 0, 255).astype(np.uint8)
            img = Image.fromarray(a, "RGBA")
    box = img.getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox()
    return img.crop(box) if box else img


def add_white_edge(img: Image.Image) -> Image.Image:
    """Thin white 'sticker' border around the logo so it stands out on any colour
    (dark scenes, or backgrounds that match the logo's own colours)."""
    import cv2

    k = max(2, int(round(img.height * 0.035)))
    pad = k + 2
    a = np.pad(np.asarray(img).astype(np.float32), ((pad, pad), (pad, pad), (0, 0)))
    A = a[..., 3:4] / 255.0
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    edge = cv2.dilate((A[..., 0] > 0.5).astype(np.uint8), disk).astype(np.float32)
    edge = cv2.GaussianBlur(edge, (3, 3), 0)[..., None]  # smooth outer rim
    rgb = 255.0 * (1 - A) + a[..., :3] * A
    alpha = np.maximum(edge, A) * 255.0
    return Image.fromarray(np.dstack([rgb, alpha]).clip(0, 255).astype(np.uint8), "RGBA")


def logo_height(W: int, H: int, size: str) -> int:
    """Measured from the shorter side, so a vertical (phone) video gets the same-sized logo."""
    return max(8, int(round(min(W, H) * LOGO_SIZES.get(size, 0.14))))


def logo_position(W: int, H: int, w: int, h: int, corner: str) -> tuple[int, int]:
    m = int(round(min(W, H) * 0.05))  # 5%: inside the safe area on screens that crop edges
    x = m if corner.endswith("left") else W - w - m
    y = m if corner.startswith("top") else H - h - m
    return x, y


class LogoOverlay:
    """Draws the channel logo on every frame at full resolution."""

    def __init__(self, path, width: int, height: int, corner: str = "top-right",
                 size: str = "medium", opacity: float = 0.9, edge: bool = True):
        img = load_logo(path)
        if edge:
            img = add_white_edge(img)
        th = logo_height(width, height, size)
        tw = max(8, int(round(img.width * th / img.height)))
        img = img.resize((tw, th), Image.LANCZOS)
        arr = np.asarray(img).astype(np.float32)
        self.rgb = arr[..., 2::-1]
        self.alpha = arr[..., 3:4] / 255.0 * float(np.clip(opacity, 0, 1))
        self.x, self.y = logo_position(width, height, tw, th, corner)

    def draw(self, frame: np.ndarray) -> np.ndarray:
        h, w = self.alpha.shape[:2]
        x, y = self.x, self.y
        roi = frame[y:y + h, x:x + w].astype(np.float32)
        frame[y:y + h, x:x + w] = (roi * (1 - self.alpha) + self.rgb * self.alpha).astype(np.uint8)
        return frame


# --------------------------------------------------------------- short video
SHORT_W, SHORT_H = 1080, 1920


class ShortCanvas:
    """Lays any video out on a vertical 1080x1920 (9:16) frame.

    The whole picture is kept, sharp and uncropped, in the middle; the space above and
    below is black (``fill="black"``) or a blurred, darkened, zoomed copy of the frame (``"blur"``).
    """

    def __init__(self, width: int, height: int, out_w: int = SHORT_W, out_h: int = SHORT_H,
                 fill: str = "black"):
        self.W, self.H = out_w, out_h
        self.fill = fill
        s = min(out_w / width, out_h / height)
        self.w = min(out_w, int(round(width * s / 2)) * 2)
        self.h = min(out_h, int(round(height * s / 2)) * 2)
        self.x, self.y = (out_w - self.w) // 2, (out_h - self.h) // 2
        self.interp = 3 if s < 1 else 2  # cv2.INTER_AREA when shrinking, INTER_CUBIC when enlarging
        # background: cover the canvas, worked out at 1/8 size so the blur stays fast
        c = max(out_w / width, out_h / height) / 8
        self.small = (max(2, int(width * c)), max(2, int(height * c)))
        self.fills = self.w < out_w or self.h < out_h

    @property
    def below(self) -> int:
        """Free space under the picture, in pixels."""
        return self.H - (self.y + self.h)

    def compose(self, frame: np.ndarray) -> np.ndarray:
        import cv2

        fg = cv2.resize(frame, (self.w, self.h), interpolation=self.interp)
        if not self.fills:
            return fg
        if self.fill != "blur":
            out = np.zeros((self.H, self.W, 3), np.uint8)
            out[self.y:self.y + self.h, self.x:self.x + self.w] = fg
            return out
        sw, sh = self.small
        bg = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
        bx, by = (sw - self.W // 8) // 2, (sh - self.H // 8) // 2
        bg = bg[max(0, by):max(0, by) + self.H // 8, max(0, bx):max(0, bx) + self.W // 8]
        bg = cv2.GaussianBlur(bg, (0, 0), 5)
        bg = (bg.astype(np.uint16) * 155 >> 8).astype(np.uint8)  # darken to ~60% so the picture stands out
        out = cv2.resize(bg, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        out[self.y:self.y + self.h, self.x:self.x + self.w] = fg
        return out


class CaptionRenderer:
    def __init__(self, segs, width: int, height: int, size_ratio: float = 0.05, bottom_ratio: float = 0.07,
                 top: int | None = None):
        """``top``: put the captions' top edge at this y (used for the space under a Short's picture)."""
        self.segs = segs
        self.starts = [s.start for s in segs]
        self.W, self.H = width, height
        side = min(width, height)  # same text size on wide and vertical frames
        self.font = _font(max(18, int(side * size_ratio)))
        self.stroke = max(2, int(side * size_ratio * 0.09))
        self.bottom = int(height * bottom_ratio)
        self.top = top
        self._cache: dict[int, tuple] = {}

    def _wrap(self, text: str, draw: ImageDraw.ImageDraw):
        maxw = self.W * 0.86
        words, lines, cur = text.split(), [], ""
        for w in words:
            t = (cur + " " + w).strip()
            if draw.textlength(t, font=self.font) <= maxw or not cur:
                cur = t
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return "\n".join(lines[:3])

    def _image(self, i: int):
        if i in self._cache:
            return self._cache[i]
        dummy = ImageDraw.Draw(Image.new("L", (1, 1)))
        text = self._wrap(self.segs[i].text, dummy)
        l, t, r, b = dummy.multiline_textbbox((0, 0), text, font=self.font, stroke_width=self.stroke, align="center")
        # Pillow 12+ measures in fractional pixels; image sizes must be whole pixels
        l, t = math.floor(l), math.floor(t)
        r, b = math.ceil(r), math.ceil(b)
        img = Image.new("RGBA", (r - l + 4, b - t + 4), (0, 0, 0, 0))
        ImageDraw.Draw(img).multiline_text(
            (2 - l, 2 - t), text, font=self.font, fill=(255, 255, 255, 255),
            stroke_width=self.stroke, stroke_fill=(0, 0, 0, 255), align="center",
        )
        arr = np.asarray(img).astype(np.float32)
        rgb = arr[..., 2::-1]  # RGBA -> BGR
        alpha = arr[..., 3:4] / 255.0
        self._cache = {i: (rgb, alpha)}  # only keep the current line
        return rgb, alpha

    def draw(self, frame: np.ndarray, t: float) -> np.ndarray:
        i = bisect_right(self.starts, t) - 1
        if i < 0 or t > self.segs[i].end:
            return frame
        rgb, alpha = self._image(i)
        h, w = alpha.shape[:2]
        x = max(0, (self.W - w) // 2)
        y = self.top if self.top is not None else max(0, self.H - self.bottom - h)
        h, w = min(h, self.H - y), min(w, self.W - x)
        roi = frame[y:y + h, x:x + w].astype(np.float32)
        a = alpha[:h, :w]
        frame[y:y + h, x:x + w] = (roi * (1 - a) + rgb[:h, :w] * a).astype(np.uint8)
        return frame
