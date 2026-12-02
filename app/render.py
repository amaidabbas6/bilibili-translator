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


class CaptionRenderer:
    def __init__(self, segs, width: int, height: int, size_ratio: float = 0.05, bottom_ratio: float = 0.07):
        self.segs = segs
        self.starts = [s.start for s in segs]
        self.W, self.H = width, height
        self.font = _font(max(18, int(height * size_ratio)))
        self.stroke = max(2, int(height * size_ratio * 0.09))
        self.bottom = int(height * bottom_ratio)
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
        y = max(0, self.H - self.bottom - h)
        h, w = min(h, self.H - y), min(w, self.W - x)
        roi = frame[y:y + h, x:x + w].astype(np.float32)
        a = alpha[:h, :w]
        frame[y:y + h, x:x + w] = (roi * (1 - a) + rgb[:h, :w] * a).astype(np.uint8)
        return frame
