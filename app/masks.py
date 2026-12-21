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
    # join letters into whole words/logos, then cover each with a padded solid box:
    # edge detection misses the soft outline/shadow of a logo, which would leave a ghost.
    k = max(9, H // 60)
    full = static.copy()  # before cutting to the border: to see what a piece belongs to
    static &= allowed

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
        if not regions and bh <= y + h / 2 < H - bh:
            # In a side strip, halfway up the picture. If static text carries on past the strip's
            # inner edge on the same rows, this is the start of a word that belongs to the picture
            # (a product card such as "26 inch" that stays up for most of the video), not a logo:
            # erasing it would cut one letter off the word.
            # (looked for within about a letter's height of this piece, past the strip's edge)
            reach = max(h, 2 * k)
            beyond = None
            if x < bw // 2 and x + w + reach > bw // 2:  # left strip
                beyond = full[y:y + h, bw // 2:x + w + reach]
            elif x + w > W - bw // 2 and x - reach < W - bw // 2:  # right strip
                beyond = full[y:y + h, max(0, x - reach):W - bw // 2]
            if beyond is not None and int((beyond > 0).sum()) >= 0.15 * edges:
                continue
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
    if not (bx == 0 or by == 0 or bx + bw >= wx1 - wx0 or by + bhh >= wy1 - wy0
            or bw > (x1 - x0) + 3 * lh or bhh > (y1 - y0) + 1.5 * lh):
        return wx0 + bx, wy0 + by, wx0 + bx + bw, wy0 + by + bhh
    # The flat colour reaches past the window or is much bigger than its text: a plain wall or a
    # pale object - or a card touching something of its own colour (a white watermark's letters
    # right under a white caption card) that the fill ran into. A card is a rectangle: grow one
    # out from the text row by row and column by column while each is (nearly) all box colour.
    # A neighbour touching it at a few points doesn't fill a whole row, so it can't pull the edge.
    tx0, ty0, tx1, ty1 = x0 - wx0, y0 - wy0, x1 - wx0, y1 - wy0
    full = 0.9
    top, bot = ty0, ty1
    while top > 0 and close[top - 1, tx0:tx1].mean() >= full:
        top -= 1
    while bot < close.shape[0] and close[bot, tx0:tx1].mean() >= full:
        bot += 1
    left, right = tx0, tx1
    while left > 0 and close[top:bot, left - 1].mean() >= full:
        left -= 1
    while right < close.shape[1] and close[top:bot, right].mean() >= full:
        right += 1
    if top == 0 or left == 0 or bot >= close.shape[0] or right >= close.shape[1]:
        return None  # one flat colour all round: a plain wall or sky, not a caption card
    if top == ty0 or bot == ty1 or left == tx0 or right == tx1:
        return None  # no margin of box colour on every side of the text: no card
    if right - left > (x1 - x0) + 3 * lh or bot - top > (y1 - y0) + 1.5 * lh:
        return None  # much bigger than its text: a pale object, not a caption card
    return wx0 + left, wy0 + top, wx0 + right, wy0 + bot


def _popup_badges(img, frame_h: float):
    """Promotional pop-ups in ``img`` (BGR): Bilibili's like / coin / favourite / share pill,
    follow buttons and similar badges. They are drawn on the video as a pure white rounded
    badge (pill or circle) holding icons or an avatar - mostly pictures, so OCR misses them.

    ``frame_h``: the video frame's height in ``img`` pixels (sizes are relative to it).
    Returns [(x, y, w, h)] in ``img`` pixels.
    """
    H, W = img.shape[:2]
    mn, mx = img.min(axis=2), img.max(axis=2)
    white = ((mn >= 232) & ((mx.astype(np.int16) - mn) <= 28)).astype(np.uint8) * 255
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    lum = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    found = []
    for c in cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        # badge-sized (letters and small logos are smaller) and pill- or circle-shaped
        if not (0.06 * frame_h <= h <= 0.2 * frame_h) or not (0.8 <= w / h <= 7.5):
            continue
        filled = np.zeros((h, w), np.uint8)
        cv2.drawContours(filled, [c - [x, y]], -1, 255, -1)
        inside = filled > 0
        if inside.mean() < 0.55:
            continue
        k = max(2, int(h * 0.18))  # rounded: the corners of its box are not white (walls, screens are)
        if np.mean([q.mean() for q in (inside[:k, :k], inside[:k, -k:], inside[-k:, :k], inside[-k:, -k:])]) > 0.45:
            continue
        wpart = white[y:y + h, x:x + w] > 0
        detail = (inside & ~wpart).sum() / inside.sum()  # icons / avatar inside the white
        if not (0.02 <= detail <= 0.6):
            continue
        pad = max(3, h // 6)  # clearly brighter than the picture right around it
        X0, Y0, X1, Y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
        ring = np.ones((Y1 - Y0, X1 - X0), bool)
        ring[y - Y0:y - Y0 + h, x - X0:x - X0 + w] = ~inside
        around = lum[Y0:Y1, X0:X1][ring]
        if not len(around) or np.median(lum[y:y + h, x:x + w][inside & wpart]) - np.percentile(around, 75) < 12:
            continue
        found.append((x, y, w, h))
    return found


def _keep_steady_popups(popups, masks, log):
    """Keep pop-ups seen in at least 3 of 5 neighbouring samples (a pop-up stays up for
    seconds; a white object passing by does not), add them to ``masks`` two samples longer
    on each side (the dot it grows from and shrinks to), and say how many there were."""
    def overlaps(a, b):
        ix = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
        iy = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
        return ix > 0 and iy > 0 and ix * iy >= 0.3 * min(a[2] * a[3], b[2] * b[3])

    n = len(popups)
    steady = [[r for r in popups[k]
               if sum(any(overlaps(r, q) for q in popups[j]) for j in range(max(0, k - 2), min(n, k + 3))) >= 3]
              for k in range(n)]

    def poly(r):
        x, y, w, h = r
        pad = max(4, int(h * 0.12))  # anti-aliased edge and drop shadow
        return np.array([[x - pad, y - pad], [x + w + pad, y - pad],
                         [x + w + pad, y + h + pad], [x - pad, y + h + pad]], np.int32)

    kept = sum(len(rs) for rs in steady)
    for k in range(n):
        # a pop-up grows and shrinks faster than the samples: also cover where it was a sample
        # before and after (a white end left outside the area grows into a white blob)
        add = [poly(r) for j in (k - 1, k, k + 1) if 0 <= j < n for r in steady[j]]
        if not add:  # the dot it grows from / shrinks to: the nearest box up to two samples away
            for j in (k - 2, k + 2):
                if 0 <= j < n:
                    add += [poly(r) for r in steady[j]]
        if add and k < len(masks):
            masks[k] = (masks[k] or []) + add
    if kept:
        log(f"Promotional pop-ups (like/subscribe badges) found in {kept} samples, erased")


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
    popups = []  # per sample: promotional badges [(x, y, w, h)] in frame pixels
    found = boxed = 0
    for k, small in enumerate(iter_frames(path, info, vf=vf, size=(sw, sh))):
        if cancel_event is not None and cancel_event.is_set():
            break
        popups.append([(int(px / scale), int(py / scale) + y0, int(pw / scale), int(ph / scale))
                       for px, py, pw, ph in _popup_badges(small, H * scale)])
        try:
            res, _ = ocr(small)
        except Exception:
            res = None
        items = []
        for box, text, score in res or []:
            if float(score) < 0.3 or len(str(text).strip()) == 0:
                continue
            p = np.array(box, np.float32)
            # burned-in captions are level; tilted text is printed on something in the scene
            # (a pillow, a box, a sign): leave it, erasing it leaves a smear for nothing
            dx, dy = p[1] - p[0]
            if dx <= 0 or abs(np.degrees(np.arctan2(dy, dx))) > 8:
                continue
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
        # lines stacked on top of each other form one caption; its background box holds them all.
        # The lines of one caption are centred on each other: the shorter lies mostly within the
        # longer. A channel name or logo just below one end of a caption only touches its corner;
        # taken in, the block has no single flat background and the caption's box is left behind.
        def stacked(a, b):
            overlap = min(a[2], b[2]) - max(a[0], b[0])
            return overlap > 0.5 * min(a[2] - a[0], b[2] - b[0])
        blocks = []
        for it in sorted(in_band, key=lambda it: it[1]):
            for b in blocks:
                last = b[-1]
                lh = max(it[3] - it[1], last[3] - last[1])
                if -0.3 * lh <= it[1] - last[3] <= 1.0 * lh and stacked(it, last):
                    b.append(it)
                    break
            else:
                blocks.append([it])
        # A spoken caption is one block of text. Separate blocks side by side on the same row
        # ("16 inch", "22 inch", "26 inch" under three suitcases) are labels in the scene: keep them.
        def span(b):
            return (min(it[0] for it in b), min(it[1] for it in b), max(it[2] for it in b),
                    max(it[3] for it in b), min(it[3] - it[1] for it in b))
        labels = set()
        for i, a in enumerate(blocks):
            for j in range(i + 1, len(blocks)):
                ra, rb = span(a), span(blocks[j])
                lh = max(ra[4], rb[4])
                gap = max(ra[0], rb[0]) - min(ra[2], rb[2])
                # alike in size and lined up: a caption next to a channel name isn't
                alike = (min(ra[4], rb[4]) > 0.8 * lh and abs(ra[1] - rb[1]) < 0.5 * lh
                         and abs(ra[3] - rb[3]) < 0.5 * lh)
                if alike and gap > 2.0 * lh:
                    labels.update((i, j))
        if labels:
            drop = [it for i in labels for it in blocks[i]]
            in_band = [it for it in in_band if not any(it is d for d in drop)]
            blocks = [b for i, b in enumerate(blocks) if i not in labels]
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
    _keep_steady_popups(popups, masks, log)
    log(f"Burned-in captions found in {found}/{len(times)} samples"
        + (f" ({boxed} on a background box, erased with the box)" if boxed else ""))
    return CaptionTrack(times, masks, (H, W), texts, sample_fps)
