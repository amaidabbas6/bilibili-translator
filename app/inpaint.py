"""Blur-free object removal.

Classic watermark removers (ffmpeg ``delogo``, box blur, OpenCV Telea) smear the
surrounding pixels into the hole, which is why the area looks blurred. Here we use
LaMa (Large Mask inpainting, free / Apache-2.0) which *synthesises* texture that
continues the background, and we only paste back the masked pixels, so the rest
of the frame stays bit-identical to the original.

Extra tricks to keep the result sharp and stable in video:
* fill in square windows of at most 512 px (the models' working size) at full
  resolution: a bigger crop would be shrunk for the model and stretched back,
  which blurs the fill; neighbouring windows overlap and cross-fade, so no seam;
* the fine detail of the picture around the hole (texture, grain) is mirrored
  into the fill, which models draw smoother than a real video frame;
* the mask is tight (follows the logo/text strokes) so less is invented;
* a temporal cache re-uses the previous frame's fill while the background around
  the hole has not changed, which removes flicker and saves a lot of time.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import LAMA_FILE, LAMA_REPO, MIGAN_FILE, MIGAN_REPO, MODELS_DIR

LAMA_SIZE = 512


MODELS = {
    # engine: (repo, file, size note)
    "migan": (MIGAN_REPO, MIGAN_FILE, "~28 MB"),
    "lama": (LAMA_REPO, LAMA_FILE, "~208 MB"),
}


def model_path(engine: str, log=print) -> str:
    repo, fname, size = MODELS[engine]
    local = MODELS_DIR / fname
    if local.exists():
        return str(local)
    log(f"Downloading {engine.upper()} inpainting model ({size}, one time)...")
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, fname, local_dir=str(MODELS_DIR))


@dataclass
class _CacheEntry:
    ring: np.ndarray
    mask_sig: int
    patch: np.ndarray


@dataclass
class TemporalCache:
    """Per-video cache keyed by crop rectangle."""
    threshold: float = 3.0  # mean abs difference (0-255) of the context ring
    entries: dict = field(default_factory=dict)


class Inpainter:
    def __init__(self, engine: str = "migan", log=print):
        self.engine = engine
        self.sess = None
        if engine in MODELS:
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.intra_op_num_threads = max(1, (os.cpu_count() or 4))
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            providers = [p for p in ("DmlExecutionProvider", "CUDAExecutionProvider")
                         if p in ort.get_available_providers()] + ["CPUExecutionProvider"]
            self.sess = ort.InferenceSession(model_path(engine, log), so, providers=providers)
            self._in_names = [i.name for i in self.sess.get_inputs()]

    def _fill(self, crop_bgr: np.ndarray, crop_mask: np.ndarray) -> np.ndarray:
        return self._migan(crop_bgr, crop_mask) if self.engine == "migan" else self._lama(crop_bgr, crop_mask)

    # ---------------------------------------------------------------- MI-GAN
    def _migan(self, crop_bgr: np.ndarray, crop_mask: np.ndarray) -> np.ndarray:
        """MI-GAN pipeline: uint8 NCHW RGB in/out; mask 255 = keep, 0 = fill."""
        img = np.ascontiguousarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None])
        keep = np.where(crop_mask > 0, 0, 255).astype(np.uint8)[None, None]
        feeds = {}
        for name in self._in_names:
            feeds[name] = keep if "mask" in name.lower() else img
        out = self.sess.run(None, feeds)[0][0].transpose(1, 2, 0)
        return cv2.cvtColor(np.ascontiguousarray(out.astype(np.uint8)), cv2.COLOR_RGB2BGR)

    # ------------------------------------------------------------------ LaMa
    def _lama(self, crop_bgr: np.ndarray, crop_mask: np.ndarray) -> np.ndarray:
        h, w = crop_mask.shape
        img = cv2.resize(crop_bgr, (LAMA_SIZE, LAMA_SIZE), interpolation=cv2.INTER_CUBIC if w < LAMA_SIZE else cv2.INTER_AREA)
        m = cv2.resize(crop_mask, (LAMA_SIZE, LAMA_SIZE), interpolation=cv2.INTER_NEAREST)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = img.transpose(2, 0, 1)[None]
        m = (m > 0).astype(np.float32)[None, None]
        feeds = {}
        for name in self._in_names:
            feeds[name] = m if "mask" in name.lower() else img
        out = self.sess.run(None, feeds)[0][0].transpose(1, 2, 0)
        if out.max() <= 1.5:  # some exports return 0-1
            out = out * 255.0
        out = np.clip(out, 0, 255).astype(np.uint8)
        out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        return cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA if w < LAMA_SIZE else cv2.INTER_CUBIC)

    # --------------------------------------------------------------- regions
    @staticmethod
    def _areas(mask: np.ndarray, gap: int = 24):
        """Bounding boxes [x, y, w, h] of the mask, with nearby pieces (letters of one line) merged."""
        n, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
        boxes = [list(map(int, stats[i, :4])) for i in range(1, n) if stats[i, 4] > 0]
        merged = True
        while merged:
            merged = False
            out = []
            while boxes:
                x, y, w, h = boxes.pop()
                i = 0
                while i < len(boxes):
                    bx, by, bw, bh = boxes[i]
                    if bx <= x + w + gap and x <= bx + bw + gap and by <= y + h + gap and y <= by + bh + gap:
                        nx, ny = min(x, bx), min(y, by)
                        w, h = max(x + w, bx + bw) - nx, max(y + h, by + bh) - ny
                        x, y = nx, ny
                        boxes.pop(i)
                        merged = True
                    else:
                        i += 1
                out.append([x, y, w, h])
            boxes = out
        return boxes

    @classmethod
    def _windows(cls, mask: np.ndarray):
        """Square model windows (x0, y0, side, core) at full resolution, never bigger than
        the model's 512 px: a bigger crop would be shrunk for the model and stretched back,
        which is what made the fill look blurred. ``core`` = (x, y, w, h), the part of the
        hole this window is responsible for; the rest of the window is real picture or
        already filled hole, used as context. ``fade`` = (left, top) px by which the core
        reaches back over the previous window's fill, to cross-fade the two fills."""
        H, W = mask.shape
        out = []
        for x, y, w, h in cls._areas(mask):
            side = int(min(LAMA_SIZE, H, W, max(192, h * 3, min(w, h * 6) + 2 * max(h, 32))))
            ctx = min(max(h // 2, 32), 64, side // 4)  # picture kept left/right of a core (above/below: the square)
            core = max(16, side - 2 * ctx)
            fade = min(32, ctx // 2, core // 4)
            for cy in range(y, y + h, core):
                for cx in range(x, x + w, core):
                    cw, ch = min(core, x + w - cx), min(core, y + h - cy)
                    fl, ft = (fade if cx > x else 0), (fade if cy > y else 0)
                    x0 = int(np.clip(cx + cw // 2 - side // 2, 0, W - side))
                    y0 = int(np.clip(cy + ch // 2 - side // 2, 0, H - side))
                    out.append((x0, y0, side, (cx - fl, cy - ft, cw + fl, ch + ft), (fl, ft)))
        return out

    # ------------------------------------------------------------------ main
    def inpaint(self, frame: np.ndarray, mask: np.ndarray, cache: TemporalCache | None = None) -> np.ndarray:
        """Return a copy of ``frame`` with ``mask`` (uint8, >0 = remove) filled in."""
        if mask is None or not mask.any():
            return frame
        out = frame.copy()
        if self.engine not in MODELS:
            return cv2.inpaint(out, (mask > 0).astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)

        hole_all = (mask > 0).astype(np.uint8) * 255
        left = hole_all.copy()  # hole pixels not filled yet
        for x0, y0, side, (cx, cy, cw, ch), (fl, ft) in self._windows(mask):
            sl = np.s_[y0:y0 + side, x0:x0 + side]
            core = np.zeros((side, side), np.uint8)
            core[cy - y0:cy - y0 + ch, cx - x0:cx - x0 + cw] = 255
            # every unfilled hole pixel in the window is filled (the model never sees half-erased
            # text), plus the strip shared with the previous window, which is filled again and
            # cross-faded so the two fills meet without a visible line
            sub_mask = np.ascontiguousarray(left[sl] | (hole_all[sl] & core))
            if not (sub_mask & core).any():
                continue
            crop = out[sl]

            # context ring = pixels just outside the hole; if unchanged, reuse the old fill
            ring_mask = cv2.dilate(sub_mask, np.ones((15, 15), np.uint8)) & ~cv2.dilate(sub_mask, np.ones((5, 5), np.uint8))
            ring = crop[ring_mask > 0].astype(np.int16)
            key = (x0, y0, side, cx, cy)
            sig = hash(sub_mask.tobytes())
            patch = None
            if cache is not None:
                e = cache.entries.get(key)
                if e is not None and e.mask_sig == sig and e.ring.shape == ring.shape:
                    if float(np.abs(e.ring - ring).mean()) < cache.threshold:
                        patch = e.patch
            if patch is None:
                patch = self._fill(crop, sub_mask)
                if cache is not None:
                    cache.entries[key] = _CacheEntry(ring, sig, patch)

            # paste this window's part of the hole: ramps over the shared strips, and a 1 px
            # feather on the hole's outer edge - nothing is blurred
            mine = sub_mask & core
            ramp = np.ones((side, side), np.float32)
            if fl:
                ramp[:, cx - x0:cx - x0 + fl] *= (np.arange(1, fl + 1, dtype=np.float32) / (fl + 1))[None, :]
            if ft:
                ramp[cy - y0:cy - y0 + ft, :] *= (np.arange(1, ft + 1, dtype=np.float32) / (ft + 1))[:, None]
            edge = cv2.GaussianBlur(cv2.dilate(mine, np.ones((3, 3), np.uint8)).astype(np.float32) / 255.0, (3, 3), 0)
            edge[hole_all[sl] > 0] = 0  # inside the hole only the ramps decide
            alpha = np.maximum(edge * (core > 0), (mine > 0) * ramp)[..., None]
            out[sl] = (crop.astype(np.float32) * (1 - alpha) + patch.astype(np.float32) * alpha + 0.5).astype(np.uint8)
            left[sl][mine > 0] = 0

        # one pass over each whole erased area: the fill gets the texture of the picture around it
        H, W = mask.shape
        for x, y, w, h in self._areas(mask):
            ya, yb = max(0, y - h - 24), min(H, y + 2 * h + 24)
            xa, xb = max(0, x - 40), min(W, x + w + 40)
            sl = np.s_[ya:yb, xa:xb]
            out[sl] = _restore_detail(out[sl], out[sl], hole_all[sl])
        return out


def _detail(img: np.ndarray) -> np.ndarray:
    """The fine detail of an image (texture, grain): the image minus a blurred copy."""
    f = img.astype(np.float32)
    return f - cv2.GaussianBlur(f, (0, 0), 1.5)


def _restore_detail(crop: np.ndarray, patch: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """Give the filled hole the same fine texture as the picture around it.

    Fill models draw the right colours and shapes but smoother than a real video frame,
    so the erased area looks blurred. The fine detail just outside the hole is mirrored
    into it (the closest real texture: wood grain, fabric, film grain) and scaled to the
    same strength as around the hole; the fill's own smooth detail is replaced.
    """
    h_, w_ = hole.shape
    ys, xs = np.nonzero(hole)
    if not len(ys):
        return patch
    y0, y1 = ys.min(), ys.max() + 1
    hh = y1 - y0
    src = _detail(crop)
    # mirror rows across the hole's top edge (or bottom edge when there is no room above)
    rows = np.arange(y0, y1)
    if y0 >= hh:
        mirror = y0 - 1 - (rows - y0)
    elif h_ - y1 >= hh:
        mirror = y1 + (y1 - 1 - rows)
    else:
        mirror = np.abs(rows - (y0 - 1)) % h_  # little room either way: best effort
    mirror = np.clip(mirror, 0, h_ - 1)
    copied = np.zeros_like(src)
    copied[y0:y1] = src[mirror]
    ring = (cv2.dilate(hole, np.ones((31, 31), np.uint8)) > 0) & (hole == 0)
    near = src[ring]
    if not len(near):
        return patch
    # Texture only. Its normal strength is measured robustly (a few letters or an edge nearby
    # must not raise it); anything much stronger in the mirrored detail - letters printed on a
    # pillow, a pan handle's edge - is dropped, or it shows as an upside-down ghost.
    sigma = 1.4826 * float(np.median(np.abs(near))) + 0.5
    strong = (np.abs(copied).max(axis=2) > 6 * sigma).astype(np.uint8)
    # grain and wood specks are strong too, but small and separate: only connected strokes
    # (letters, edges) are dropped
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(strong, np.ones((3, 3), np.uint8)), 8)
    big = np.zeros(n, bool)
    big[1:] = stats[1:, cv2.CC_STAT_AREA] > 25
    strong = cv2.dilate(big[lab].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    copied[strong] = 0
    from_ = copied[(hole > 0) & ~strong]
    if not len(from_):
        return patch
    # same strength as the texture around the hole (its letters and edges left out)
    target = float(near[np.abs(near) <= 6 * sigma].std())
    gain = float(np.clip(target / (float(from_.std()) + 1e-6), 0.0, 1.5))
    base = cv2.GaussianBlur(patch.astype(np.float32), (0, 0), 1.5)  # the fill without its own detail
    out = patch.astype(np.float32)
    sel = hole > 0
    out[sel] = base[sel] + copied[sel] * gain
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)
