"""Find what to remove: static watermarks and burned-in captions."""
from __future__ import annotations

from bisect import bisect_right

import cv2
import numpy as np

from .ffmpeg_utils import VideoInfo, iter_frames, read_frame


# ----------------------------------------------------------------- watermark
def detect_watermark(path, info: VideoInfo, samples: int = 40, regions=None, log=print) -> np.ndarray:
    """Return a uint8 mask (0/255) covering logos/text drawn in a fixed place on the video.

    A watermark is drawn on top of every frame, so its edges are present in
    (almost) every sampled frame while real content moves. ``regions`` is an
    optional list of (x, y, w, h) rectangles to restrict the search; without it we
    search the borders (top/bottom bands and side strips), where logos live.
    """
    H, W = info.height, info.width
    dur = max(info.duration, 1.0)
    times = np.linspace(dur * 0.03, dur * 0.97, samples)
    edge_count = np.zeros((H, W), np.float32)
    for t in times:
        g = cv2.cvtColor(read_frame(path, float(t)), cv2.COLOR_BGR2GRAY)
        # low thresholds: thin, semi-transparent white text on bright scenes has faint edges
        edge_count += (cv2.Canny(g, 30, 90) > 0)
    # An edge found in the same place in most samples (taken from different scenes) is
    # drawn on top of the video. No "pixel stays the same" test: a see-through logo
    # lets the scene show through, so its pixels change even though its outline doesn't.
    freq = edge_count / len(times)
    static = (freq > 0.5).astype(np.uint8) * 255
    strong = freq > 0.8  # a logo is there nearly all the time; a caption only for a while

    allowed = np.zeros((H, W), np.uint8)
    if regions:
        for x, y, w, h in regions:
            allowed[max(0, y):y + h, max(0, x):x + w] = 255
    else:
        bh, bw = int(H * 0.22), int(W * 0.30)
        allowed[:bh, :] = 255
        allowed[-bh:, :] = 255
        allowed[:, :bw // 2] = 255
        allowed[:, -bw // 2:] = 255
    static &= allowed

    # join letters into whole words/logos, then cover each with a padded solid box:
    # edge detection misses the soft outline/shadow of a logo, which would leave a ghost.
    k = max(9, H // 60)
    blob = cv2.morphologyEx(static, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(blob, 8)
    clean = np.zeros_like(static)
    pad = max(6, H // 90)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        part = lab == i
        edges = int((static[part] > 0).sum())
        seeds = int(strong[part].sum())
        if edges < 60 or seeds < 40 or seeds < edges * 0.35:
            continue  # specks, or text that is only on screen part of the time (captions)
        if (w > W * 0.5 and h < H * 0.02) or (h > H * 0.5 and w < W * 0.02):
            continue  # a long straight line: the edge of black bars, not a logo
        clean[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad] = 255
    # a user-drawn box with nothing detected inside -> remove the whole box
    if regions:
        for x, y, w, h in regions:
            if not clean[max(0, y):y + h, max(0, x):x + w].any():
                clean[max(0, y):y + h, max(0, x):x + w] = 255
    log(f"Watermark mask covers {100.0 * (clean > 0).mean():.2f}% of the frame")
    return clean


def mask_to_boxes(mask: np.ndarray):
    n, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    return [tuple(int(v) for v in stats[i, :4]) for i in range(1, n)]


# ---------------------------------------------------------- burned captions
class CaptionTrack:
    """Caption text polygons sampled over time; turned into a mask per frame.

    ``masks[i]`` is a list of polygons (or None) - polygons, not full-frame
    images, so long videos don't eat gigabytes of RAM.
    """

    def __init__(self, times, masks, shape):
        self.times = times
        self.masks = masks
        self.shape = shape
        self._key = None
        self._mask = None

    def mask_at(self, t: float) -> np.ndarray | None:
        if not self.times:
            return None
        i = bisect_right(self.times, t) - 1
        # union with the next sample: the caption may change between samples
        key = tuple(j for j in (i, i + 1) if 0 <= j < len(self.masks) and self.masks[j])
        if not key:
            return None
        if key != self._key:
            m = np.zeros(self.shape, np.uint8)
            for j in key:
                cv2.fillPoly(m, self.masks[j], 255)
            # pad to cover text outlines and shadows
            self._mask = cv2.dilate(m, np.ones((9, 9), np.uint8))
            self._key = key
        return self._mask


def detect_captions(path, info: VideoInfo, band=(0.62, 1.0), sample_fps: float = 4.0,
                    log=print, progress=None, cancel_event=None) -> CaptionTrack:
    """OCR the caption band a few times per second and build tight text masks."""
    from rapidocr_onnxruntime import RapidOCR

    ocr = RapidOCR()
    H, W = info.height, info.width
    y0, y1 = int(H * band[0]), int(H * band[1])
    bh = y1 - y0
    # decode a cropped, half-res, low-fps stream: very fast
    scale = 0.5 if W > 1000 else 1.0
    sw, sh = int(W * scale) // 2 * 2, int(bh * scale) // 2 * 2
    vf = f"fps={sample_fps},crop={W}:{bh}:0:{y0},scale={sw}:{sh}"
    total = max(1, int(info.duration * sample_fps))
    times, masks = [], []
    found = 0
    for k, small in enumerate(iter_frames(path, info, vf=vf, size=(sw, sh))):
        if cancel_event is not None and cancel_event.is_set():
            break
        res, _ = ocr(small)
        polys = []
        for box, text, score in res or []:
            if float(score) < 0.3 or len(str(text).strip()) == 0:
                continue
            pts = np.array(box, np.float32) / scale + [0, y0]
            # Widen each line by ~1 character per side: short leading/trailing pieces such as
            # "ä¸€ã€" are often read as separate low-confidence boxes and would be left behind.
            x0, y0b = pts.min(axis=0)
            x1, y1b = pts.max(axis=0)
            pad = (y1b - y0b) * 2.5
            x0, x1 = max(0, x0 - pad), min(W - 1, x1 + pad)
            polys.append(np.array([[x0, y0b], [x1, y0b], [x1, y1b], [x0, y1b]], np.int32))
        if polys:
            found += 1
        times.append(k / sample_fps)
        masks.append(polys or None)
        if progress:
            progress(min(1.0, (k + 1) / total))
    log(f"Burned-in captions found in {found}/{len(times)} samples")
    return CaptionTrack(times, masks, (H, W))
