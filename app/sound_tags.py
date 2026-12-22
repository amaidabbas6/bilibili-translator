"""Tell talking from singing: so song lyrics in the background music never become captions.

Whisper writes down sung lyrics as confidently as speech, and separating the voice from the
music keeps the singer. A free sound-tagging model (CED-mini, trained on Google's AudioSet,
~10 MB, CPU) tells, for a few seconds of the separated voice, how much it sounds like
"Speech" and how much like "Singing".
"""
from __future__ import annotations

import numpy as np

from .config import MODELS_DIR

REPO, FILE = "k2-fsa/sherpa-onnx-ced-mini-audio-tagging-2024-04-19", "model.int8.onnx"
SR = 16000
_SPEECH = (0, 1, 2, 3)  # Speech, Male / Female / Child speech
_SINGING = (27, 32, 33, 34, 35)  # Singing, Male / Female / Child / Synthetic singing
_MUSIC = 137
_CHUNK = 10 * SR  # longest piece given to the model at once


def _model_path(log):
    local = MODELS_DIR / "ced" / FILE
    if local.exists():
        return str(local)
    log("Downloading the speech/singing model (~10 MB, one time)...")
    from huggingface_hub import hf_hub_download

    return hf_hub_download(REPO, FILE, local_dir=str(MODELS_DIR / "ced"))


def _mel_filters(n_fft=512, n_mels=64, fmax=8000.0):
    """HTK mel filterbank, as torchaudio's MelSpectrogram (what CED was trained with)."""
    def mel(f):
        return 2595 * np.log10(1 + f / 700)

    def hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    freqs = np.linspace(0, SR / 2, n_fft // 2 + 1)
    pts = hz(np.linspace(0, mel(fmax), n_mels + 2))
    fb = np.zeros((n_mels, len(freqs)), np.float32)
    for i in range(n_mels):
        lo, c, hi = pts[i:i + 3]
        fb[i] = np.maximum(0, np.minimum((freqs - lo) / (c - lo), (hi - freqs) / (hi - c)))
    return fb


_FB = _mel_filters()
_WIN = np.hanning(513)[:-1].astype(np.float32)  # periodic Hann, 32 ms


def _features(x):
    """Log-mel (dB) [64, frames]: 512-point FFT, 10 ms hop, centred."""
    x = np.pad(np.asarray(x, np.float32), 256, mode="reflect")
    n = 1 + (len(x) - 512) // 160
    frames = x[np.arange(n)[:, None] * 160 + np.arange(512)] * _WIN
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    db = 10 * np.log10(np.maximum(power @ _FB.T, 1e-10))
    return np.maximum(db, db.max() - 120).T.astype(np.float32)


class SongCheck:
    """Asks the tagging model whether the voice in a stretch of time talks or sings."""

    def __init__(self, voice, log=print):
        import onnxruntime as ort

        self.voice = np.asarray(voice, np.float32)  # the separated voice, mono 16 kHz
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self.sess = ort.InferenceSession(_model_path(log), so, providers=["CPUExecutionProvider"])
        self.name = self.sess.get_inputs()[0].name
        self.cache: dict = {}

    def scores(self, start: float, end: float):
        """(speech, singing, music) probabilities for the voice from start to end (seconds)."""
        mid, half = (start + end) / 2, max((end - start) / 2, 1.5)  # at least 3 s to judge by
        a, b = max(0, int((mid - half) * SR)), min(len(self.voice), int((mid + half) * SR))
        key = (a // 1600, b // 1600)
        if key not in self.cache:
            x = self.voice[a:b]
            if len(x) < SR // 2:
                self.cache[key] = (1.0, 0.0, 0.0)  # too short to tell: don't judge
            else:
                rms = float(np.sqrt((x * x).mean()))
                x = x * (0.05 / rms) if rms > 1e-5 else x  # same loudness for quiet and loud voices
                # The model takes at most ~30 s at once (it fails past that), and it was
                # trained on 10 s clips: judge long stretches 10 s at a time and average.
                parts = [x[i:i + _CHUNK] for i in range(0, len(x), _CHUNK)]
                parts = [c for c in parts if len(c) >= SR // 2] or parts[:1]
                p = np.mean([self.sess.run(None, {self.name: _features(c)[None]})[0][0]
                             for c in parts], axis=0)
                self.cache[key] = (float(max(p[i] for i in _SPEECH)),
                                   float(max(p[i] for i in _SINGING)), float(p[_MUSIC]))
        return self.cache[key]

    def sung(self, start: float, end: float) -> bool:
        """True when this is singing (song lyrics), not someone talking."""
        speech, singing, music = self.scores(start, end)
        if speech < NOT_SPEECH:
            return True  # no talking at all; soft singing can score low on "Singing" and "Music" too
        return speech < SPEECH_MIN and (singing > speech or music > 2 * speech)


# Talking scores ~0.7-0.9 "Speech" on the separated voice; sung lyrics score below 0.25, mostly below 0.15.
NOT_SPEECH = 0.2
SPEECH_MIN = 0.3
