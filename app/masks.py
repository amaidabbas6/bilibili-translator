"""Find what to remove: static watermarks and burned-in captions."""
from __future__ import annotations

import re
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
    # A logo's outline is there nearly all the time (most of it in >70% of samples, even when
    # bright scenes hide a white logo now and then); a caption's only while that line is up
    # (measured: logos 77-95% of their outline above 0.7, captions 0-6%).
    strong = freq > 0.7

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
        if edges < 60 or seeds < 40 or seeds < edges * 0.5:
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

    def __init__(self, times, masks, shape, texts=None, fps: float = 4.0):
        self.times = times
        self.masks = masks
        self.shape = shape
        self.texts = texts or [None] * len(times)  # per sample: [(x0, y0, x1, y1, text, score)]
        self.fps = fps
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
                for poly in self.masks[j]:  # one at a time: fillPoly leaves overlaps of a list empty
                    cv2.fillPoly(m, [poly], 255)
            # pad to cover text outlines and shadows
            self._mask = cv2.dilate(m, np.ones((9, 9), np.uint8))
            self._key = key
        return self._mask


def _caption_box(img, x0, y0, x1, y1, lh=None):
    """The solid background box behind a caption line (e.g. black text on a white card), or None.

    Erasing only the letters would leave the box behind as a smudge. Works in ``img`` pixels.
    """
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1))
    lh = max(4, int(lh or (y1 - y0)))  # one text line's height (the block may hold several)
    roi = img[y0:y1, x0:x1].reshape(-1, 3).astype(np.int16)
    if len(roi) < 16:
        return None
    lum = roi.sum(axis=1)
    bg = np.median(roi[lum >= np.median(lum)], axis=0) if lum.mean() > 380 else np.median(roi[lum <= np.median(lum)], axis=0)
    wx0, wy0 = max(0, x0 - 2 * lh), max(0, y0 - lh)
    wx1, wy1 = min(W, x1 + 2 * lh), min(H, y1 + lh)
    win = img[wy0:wy1, wx0:wx1].astype(np.int16)
    close = (np.abs(win - bg).max(axis=2) < 28).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(close, 8)
    inside = lab[y0 - wy0:y1 - wy0, x0 - wx0:x1 - wx0]
    ids, counts = np.unique(inside[inside > 0], return_counts=True)
    if not len(ids):
        return None
    i = int(ids[counts.argmax()])
    if counts.max() < inside.size * 0.4:
        return None  # behind the letters is not one flat colour: plain outlined text, no box
    bx, by, bw, bhh = stats[i, :4]
    if bx == 0 or by == 0 or bx + bw >= wx1 - wx0 or by + bhh >= wy1 - wy0:
        return None  # flat colour runs on past the window: a plain wall or sky, not a caption card
    return wx0 + bx, wy0 + by, wx0 + bx + bw, wy0 + by + bhh


def detect_captions(path, info: VideoInfo, band=(0.62, 1.0), sample_fps: float = 4.0,
                    log=print, progress=None, cancel_event=None) -> CaptionTrack:
    """OCR the caption band a few times per second and build masks for the caption text
    (and the solid box behind it, if there is one)."""
    from rapidocr_onnxruntime import RapidOCR

    ocr = RapidOCR()
    H, W = info.height, info.width
    band_y = int(H * band[0])
    # look a little above the caption line too: a two-line caption may start above it
    y0, y1 = int(H * max(0.0, band[0] - 0.15)), int(H * band[1])
    bh = y1 - y0
    # decode a cropped, half-res, low-fps stream: very fast
    scale = 0.5 if W > 1000 else 1.0
    sw, sh = int(W * scale) // 2 * 2, int(bh * scale) // 2 * 2
    vf = f"fps={sample_fps},crop={W}:{bh}:0:{y0},scale={sw}:{sh}"
    total = max(1, int(info.duration * sample_fps))
    times, masks, texts = [], [], []
    blocks_at = []  # per sample: [(text block rect in frame pixels, its box polygon or None)]
    found = boxed = 0
    for k, small in enumerate(iter_frames(path, info, vf=vf, size=(sw, sh))):
        if cancel_event is not None and cancel_event.is_set():
            break
        res, _ = ocr(small)
        items = []
        for box, text, score in res or []:
            if float(score) < 0.3 or len(str(text).strip()) == 0:
                continue
            p = np.array(box, np.float32)
            sx0, sy0 = p.min(axis=0)
            sx1, sy1 = p.max(axis=0)
            items.append([sx0, sy0, sx1, sy1, str(text).strip(), float(score)])
        # lines inside the caption area, plus lines directly above them that belong to the same caption
        in_band = [it for it in items if (it[1] + it[3]) / 2 / scale + y0 >= band_y]
        above = [it for it in items if it not in in_band]
        grew = True
        while grew and above:
            grew = False
            for a in list(above):
                for c in in_band:
                    lh = max(a[3] - a[1], c[3] - c[1])
                    gap = c[1] - a[3]
                    overlap = min(a[2], c[2]) - max(a[0], c[0])
                    if -0.3 * lh <= gap <= 1.0 * lh and overlap > 0:
                        in_band.append(a)
                        above.remove(a)
                        grew = True
                        break
        polys, lines = [], []
        # lines stacked on top of each other form one caption; its background box holds them all
        blocks = []
        for it in sorted(in_band, key=lambda it: it[1]):
            for b in blocks:
                last = b[-1]
                lh = max(it[3] - it[1], last[3] - last[1])
                if -0.3 * lh <= it[1] - last[3] <= 1.0 * lh and min(it[2], last[2]) - max(it[0], last[0]) > 0:
                    b.append(it)
                    break
            else:
                blocks.append([it])
        here = []
        for b in blocks:
            lh = max(it[3] - it[1] for it in b)
            rect = (min(it[0] for it in b) / scale, min(it[1] for it in b) / scale + y0,
                    max(it[2] for it in b) / scale, max(it[3] for it in b) / scale + y0)
            card = _caption_box(small, min(it[0] for it in b), min(it[1] for it in b),
                                max(it[2] for it in b), max(it[3] for it in b), lh)
            if card is not None:
                bx0, by0, bx1, by1 = card
                bx0, bx1 = bx0 / scale, bx1 / scale
                by0, by1 = by0 / scale + y0, by1 / scale + y0
                pad = 3 / scale
                card = np.array([[bx0 - pad, by0 - pad], [bx1 + pad, by0 - pad],
                                 [bx1 + pad, by1 + pad], [bx0 - pad, by1 + pad]], np.int32)
                polys.append(card)
                boxed += 1
            here.append((rect, card))
        for sx0, sy0, sx1, sy1, text, score in in_band:
            fx0, fy0, fx1, fy1 = sx0 / scale, sy0 / scale + y0, sx1 / scale, sy1 / scale + y0
            lines.append((float(fx0), float(fy0), float(fx1), float(fy1), text, score))
            # Widen each line by ~1 character per side: short leading/trailing pieces are often
            # read as separate low-confidence boxes and would be left behind.
            pad = (fy1 - fy0) * 2.5
            x0, x1 = max(0, fx0 - pad), min(W - 1, fx1 + pad)
            polys.append(np.array([[x0, fy0], [x1, fy0], [x1, fy1], [x0, fy1]], np.int32))
        if polys:
            found += 1
        times.append(k / sample_fps)
        masks.append(polys or None)
        texts.append(lines or None)
        blocks_at.append(here)
        if progress:
            progress(min(1.0, (k + 1) / total))
    # A caption stays up for seconds. Where its box wasn't recognised in one sample (e.g. a white
    # cup rim touching a white box), reuse the box found for the same caption a moment before/after.
    def same(r, q):
        ix = max(0.0, min(r[2], q[2]) - max(r[0], q[0]))
        iy = max(0.0, min(r[3], q[3]) - max(r[1], q[1]))
        a = (r[2] - r[0]) * (r[3] - r[1]) + (q[2] - q[0]) * (q[3] - q[1]) - ix * iy
        return a > 0 and ix * iy / a > 0.7
    for k, here in enumerate(blocks_at):
        for rect, card in here:
            if card is not None:
                continue
            for d in (1, -1, 2, -2, 3, -3, 4, -4, 6, -6, 8, -8):
                j = k + d
                if 0 <= j < len(blocks_at):
                    match = next((c for r, c in blocks_at[j] if c is not None and same(rect, r)), None)
                    if match is not None:
                        masks[k] = (masks[k] or []) + [match]
                        boxed += 1
                        break
    log(f"Burned-in captions found in {found}/{len(times)} samples"
        + (f" ({boxed} on a background box, erased with the box)" if boxed else ""))
    return CaptionTrack(times, masks, (H, W), texts, sample_fps)


# ------------------------------------------------- on-screen text -> captions
# Japanese, Chinese and Korean characters plus full-width punctuation (no spaces between them)
_CJK = re.compile("[" + "".join(f"{chr(a)}-{chr(b)}" for a, b in (
    (0x3000, 0x30FF), (0x3400, 0x9FFF), (0xAC00, 0xD7AF), (0xFF00, 0xFFEF))) + "]")


def _join(parts):
    out = ""
    for t in parts:
        if out and not (_CJK.search(out[-1]) and _CJK.search(t[0])):
            out += " "
        out += t
    return out


def screen_text_segments(track: CaptionTrack, wm_mask=None, min_score: float = 0.6):
    """Turn the burned-in captions read by OCR into timed segments [(start, end, text)].

    For videos with no narration (music + on-screen text). Text sitting on a watermark,
    or shown in the same place for much of the video (channel names, logos), is skipped.
    """
    from collections import Counter
    from difflib import SequenceMatcher

    H, W = track.shape
    wm = None
    if wm_mask is not None and wm_mask.any():
        wm = cv2.dilate(wm_mask, np.ones((15, 15), np.uint8)) > 0

    def similar(a, b):
        return SequenceMatcher(None, a, b).ratio() >= 0.6

    lines_per_sample = []
    for lines in track.texts:
        keep = []
        for x0, y0, x1, y1, text, score in lines or []:
            cx, cy = int((x0 + x1) / 2), int((y0 + y1) / 2)
            if score < min_score or (wm is not None and wm[min(cy, H - 1), min(cx, W - 1)]):
                continue
            keep.append((y0, x0, text, (round(cx / 80), round(cy / 40))))
        lines_per_sample.append(keep)

    # Fixed text: the same words in the same place for a long time (channel names, logos
    # the watermark finder missed). Captions change every few seconds, so they never qualify.
    n = len(lines_per_sample)
    # long video: 30s+ in one place; short clip: most of the clip (a caption is up a few seconds)
    long_time = min(max(n * 0.3, 30 * track.fps), n * 0.6)
    by_place = {}
    for keep in lines_per_sample:
        for _, _, text, place in keep:
            by_place.setdefault(place, []).append(text)
    fixed = {}
    for place, texts in by_place.items():
        if len(texts) <= long_time:
            continue
        common = Counter(texts).most_common(1)[0][0]
        if sum(similar(t, common) for t in texts) > long_time:
            fixed[place] = common

    def is_fixed(text, place):
        px, py = place
        return any(abs(px - fx) <= 1 and abs(py - fy) <= 1 and similar(text, c) for (fx, fy), c in fixed.items())

    per_sample = []
    for keep in lines_per_sample:
        keep = sorted((y, x, t) for y, x, t, place in keep if not is_fixed(t, place))
        per_sample.append(_join([t for _, _, t in keep]) if keep else "")

    segs, cur, gap = [], None, 0
    step = 1.0 / track.fps
    for i, text in enumerate(per_sample):
        if cur is not None and text and similar(text, cur["variants"][-1]):
            cur["variants"].append(text)
            cur["end"] = track.times[i] + step
            gap = 0
            continue
        if cur is not None and not text and gap < 1:  # one missed read: OCR flicker
            gap += 1
            continue
        if cur is not None:
            segs.append(cur)
            cur = None
        gap = 0
        if text:
            cur = {"start": track.times[i], "end": track.times[i] + step, "variants": [text]}
    if cur is not None:
        segs.append(cur)
    out = []
    for c in segs:
        if len(c["variants"]) < 2:
            continue  # a single read: a passing sign or a misread
        best = max(Counter(c["variants"]).items(), key=lambda kv: (kv[1], len(kv[0])))[0]
        out.append((c["start"], c["end"], best))
    return out
