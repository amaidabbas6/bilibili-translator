"""Blur-free object removal.

Classic watermark removers (ffmpeg ``delogo``, box blur, OpenCV Telea) smear the
surrounding pixels into the hole, which is why the area looks blurred. Here we use
LaMa (Large Mask inpainting, free / Apache-2.0) which *synthesises* texture that
continues the background, and we only paste back the masked pixels, so the rest
of the frame stays bit-identical to the original.

Extra tricks to keep the result sharp and stable in video:
* inpaint only a small crop around the mask (LaMa works at 512x512, so a crop
  keeps the full pixel resolution instead of shrinking the whole frame);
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
    def _crop_rects(mask: np.ndarray, square: bool = True):
        """Crops (x0, y0, w, h, mask_part) covering every mask area with context.

        ``square`` tiles areas into squares (LaMa needs ~square input); otherwise one
        rectangle per area is returned.
        """
        H, W = mask.shape
        n, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
        boxes = [stats[i, :4] for i in range(1, n) if stats[i, 4] > 0]
        if not boxes:
            return []
        # merge nearby boxes (letters of one word / one subtitle line)
        boxes = [list(map(int, b)) for b in boxes]
        merged = True
        while merged:
            merged = False
            out = []
            while boxes:
                x, y, w, h = boxes.pop()
                i = 0
                while i < len(boxes):
                    bx, by, bw, bh = boxes[i]
                    gap = 24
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
        rects = []
        for x, y, w, h in boxes:
            if not square:
                # One crop per area (1 model call). MI-GAN resizes its input to 512x512, so a
                # thin strip around a caption line would be squashed and fill as pale stripes:
                # give it tall context above/below so the crop is close to square.
                cw = min(W, w + 2 * max(h, 32))
                ch = min(H, max(h + 64, int(w * 0.8)))
                x0 = int(np.clip(x + w // 2 - cw // 2, 0, W - cw))
                y0 = int(np.clip(y + h // 2 - ch // 2, 0, H - ch))
                rects.append((x0, y0, cw, ch, None))
                continue
            side = int(min(max(h * 3, 192, min(w, h * 6)), H, W))
            core = max(1, int(side * 0.6))  # mask part handled per tile
            xs = list(range(x, x + w, core)) or [x]
            ys = list(range(y, y + h, core)) or [y]
            for ty in ys:
                for tx in xs:
                    cw, ch = min(core, x + w - tx), min(core, y + h - ty)
                    cx, cy = tx + cw // 2, ty + ch // 2
                    x0 = int(np.clip(cx - side // 2, 0, W - side))
                    y0 = int(np.clip(cy - side // 2, 0, H - side))
                    rects.append((x0, y0, side, side, (tx, ty, cw, ch)))
        return rects

    # ------------------------------------------------------------------ main
    def inpaint(self, frame: np.ndarray, mask: np.ndarray, cache: TemporalCache | None = None) -> np.ndarray:
        """Return a copy of ``frame`` with ``mask`` (uint8, >0 = remove) filled in."""
        if mask is None or not mask.any():
            return frame
        out = frame.copy()
        if self.engine not in MODELS:
            return cv2.inpaint(out, (mask > 0).astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)

        for x0, y0, cw, ch, part in self._crop_rects(mask, square=self.engine == "lama"):
            if part is None:
                # every hole inside the crop: the model must never see half-erased text
                sub_mask = np.ascontiguousarray(mask[y0:y0 + ch, x0:x0 + cw])
                tx, ty = x0, y0
            else:
                tx, ty, tw, th = part
                sub_mask = np.zeros((ch, cw), np.uint8)
                sub_mask[ty - y0:ty - y0 + th, tx - x0:tx - x0 + tw] = mask[ty:ty + th, tx:tx + tw]
            if not sub_mask.any():
                continue
            crop = out[y0:y0 + ch, x0:x0 + cw]

            # context ring = pixels just outside the hole; if unchanged, reuse the old fill
            ring_mask = cv2.dilate(sub_mask, np.ones((15, 15), np.uint8)) & ~cv2.dilate(sub_mask, np.ones((5, 5), np.uint8))
            ring = crop[ring_mask > 0].astype(np.int16)
            key = (x0, y0, cw, ch, tx, ty)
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

            # feathered paste: only the hole (+4px) changes, edges blend seamlessly
            alpha = cv2.dilate(sub_mask, np.ones((9, 9), np.uint8)).astype(np.float32) / 255.0
            alpha = cv2.GaussianBlur(alpha, (9, 9), 0)
            alpha = np.maximum(alpha, (sub_mask > 0).astype(np.float32))[..., None]
            blended = crop.astype(np.float32) * (1 - alpha) + patch.astype(np.float32) * alpha
            out[y0:y0 + ch, x0:x0 + cw] = blended.astype(np.uint8)
        return out
