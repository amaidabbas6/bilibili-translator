"""Remove the original speaker's voice, keeping music and ambience.

Uses the free UVR MDX-Net "Kim_Vocal_2" ONNX model (runs on CPU). The model
predicts the vocal part of each chunk's spectrogram; music = mix - vocals.
STFT/iSTFT are done in numpy so no PyTorch is needed.
"""
from __future__ import annotations

import os

import numpy as np

from .config import MODELS_DIR

REPO, FILE = "seanghay/uvr_models", "Kim_Vocal_2.onnx"
SR = 44100  # the model was trained on 44.1 kHz stereo
N_FFT, HOP, DIM_F, DIM_T = 7680, 1024, 3072, 256
COMPENSATE = 1.009
CHUNK = HOP * (DIM_T - 1)
TRIM = N_FFT // 2
GEN = CHUNK - 2 * TRIM
_WIN = np.hanning(N_FFT + 1)[:-1].astype(np.float32)  # periodic Hann


def _model(log):
    local = MODELS_DIR / FILE
    if local.exists():
        return str(local)
    log("Downloading voice-separation model (~66 MB, one time)...")
    from huggingface_hub import hf_hub_download

    return hf_hub_download(REPO, FILE, local_dir=str(MODELS_DIR))


def _stft(x: np.ndarray) -> np.ndarray:
    """x [2, CHUNK] -> [4, DIM_F, DIM_T] (ch0 re, ch0 im, ch1 re, ch1 im)."""
    xp = np.pad(x, ((0, 0), (N_FFT // 2, N_FFT // 2)), mode="reflect")
    idx = np.arange(DIM_T)[:, None] * HOP + np.arange(N_FFT)[None]
    spec = np.fft.rfft(xp[:, idx] * _WIN, axis=-1)  # [2, T, F]
    spec = spec.transpose(0, 2, 1)[:, :DIM_F]  # [2, F, T]
    return np.stack([spec.real, spec.imag], 1).reshape(4, DIM_F, DIM_T).astype(np.float32)


def _istft(s: np.ndarray) -> np.ndarray:
    """[4, DIM_F, DIM_T] -> [2, CHUNK]."""
    s = s.reshape(2, 2, DIM_F, DIM_T)
    full = np.zeros((2, N_FFT // 2 + 1, DIM_T), np.complex64)
    full[:, :DIM_F] = s[:, 0] + 1j * s[:, 1]
    frames = np.fft.irfft(full.transpose(0, 2, 1), n=N_FFT, axis=-1) * _WIN  # [2, T, N_FFT]
    L = N_FFT + HOP * (DIM_T - 1)
    out = np.zeros((2, L), np.float32)
    norm = np.zeros(L, np.float32)
    for t in range(DIM_T):
        out[:, t * HOP:t * HOP + N_FFT] += frames[:, t]
        norm[t * HOP:t * HOP + N_FFT] += _WIN ** 2
    out /= np.maximum(norm, 1e-8)
    return out[:, N_FFT // 2:N_FFT // 2 + CHUNK]


def remove_vocals(mix: np.ndarray, log=print, progress=None, cancel_event=None) -> np.ndarray:
    """mix: float32 [n, 2] at 44.1 kHz. Returns the same audio without the voice."""
    return split_vocals(mix, log, progress, cancel_event)[1]


def split_vocals(mix: np.ndarray, log=print, progress=None, cancel_event=None):
    """mix: float32 [n, 2] at 44.1 kHz. Returns (voice, everything else), both [n, 2]."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, os.cpu_count() or 4)
    sess = ort.InferenceSession(_model(log), so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name

    x = mix.T.astype(np.float32)  # [2, n]
    n = x.shape[1]
    pad = GEN - n % GEN
    xp = np.concatenate([np.zeros((2, TRIM), np.float32), x, np.zeros((2, pad + TRIM), np.float32)], 1)
    starts = range(0, n + pad, GEN)
    vocals = []
    try:
        for k, i in enumerate(starts):
            if cancel_event is not None and cancel_event.is_set():
                break
            seg = xp[:, i:i + CHUNK]
            if seg.shape[1] < CHUNK:
                seg = np.pad(seg, ((0, 0), (0, CHUNK - seg.shape[1])))
            spec = sess.run(None, {name: _stft(seg)[None]})[0][0]
            vocals.append(_istft(spec)[:, TRIM:-TRIM])
            if progress:
                progress((k + 1) / len(starts))
    except Exception as exc:
        log(f"Vocal separation failed ({exc}); continuing with original audio.")
        return x.T, x.T
    voc = np.concatenate(vocals, 1)[:, :n] * COMPENSATE
    if voc.shape[1] < n:
        voc = np.pad(voc, ((0, 0), (0, n - voc.shape[1])))
    return voc.T, (x - voc).T
