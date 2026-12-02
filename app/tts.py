"""English dubbing: free text-to-speech, timed to the original speech.

* "edge"    -> Microsoft Edge neural voices via edge-tts (free, no key, needs internet)
* "offline" -> Windows built-in SAPI voices via pyttsx3 (free, fully offline)
"""
from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

import numpy as np

from .ffmpeg_utils import decode_audio, run

SR = 48000


def _edge(text: str, voice: str, out: Path):
    import edge_tts

    async def go():
        await edge_tts.Communicate(text, voice).save(str(out))

    asyncio.run(go())


def _offline(text: str, out: Path):
    import pyttsx3

    eng = pyttsx3.init()
    eng.setProperty("rate", 175)
    eng.save_to_file(text, str(out))
    eng.runAndWait()
    eng.stop()


def _atempo_chain(f: float) -> str:
    parts = []
    while f > 2.0:
        parts.append("atempo=2.0")
        f /= 2.0
    parts.append(f"atempo={f:.4f}")
    return ",".join(parts)


def _trim_silence(a: np.ndarray, thr=0.01) -> np.ndarray:
    idx = np.where(np.abs(a) > thr)[0]
    return a[idx[0]: idx[-1] + 1] if len(idx) else a


def synthesize_track(segs, total_duration: float, engine: str, voice: str, log,
                     progress=None, cancel_event=None) -> np.ndarray:
    """Build a mono float32 track (SR Hz) with each English line placed at its timestamp.

    Lines that are longer than the time available are sped up (max 1.5x) so the
    dub stays in sync with the picture.
    """
    track = np.zeros(int((total_duration + 5) * SR), np.float32)
    tmp = Path(tempfile.mkdtemp(prefix="dub_"))
    use_edge = engine == "edge"
    for i, s in enumerate(segs):
        if cancel_event is not None and cancel_event.is_set():
            break
        raw = tmp / f"{i}.{'mp3' if use_edge else 'wav'}"
        try:
            if use_edge:
                _edge(s.text, voice, raw)
            else:
                _offline(s.text, raw)
        except Exception as e:
            if use_edge:
                log(f"Edge TTS unavailable ({e}); switching to offline Windows voice")
                use_edge = False
                raw = tmp / f"{i}.wav"
                _offline(s.text, raw)
            else:
                raise
        a = _trim_silence(decode_audio(raw, SR, 1)[:, 0])
        nxt = segs[i + 1].start if i + 1 < len(segs) else total_duration
        slot = max(0.3, max(s.end, min(nxt, s.end + 0.6)) - s.start)
        need = len(a) / SR
        if need > slot * 1.02:
            f = min(1.5, need / slot)
            sped = tmp / f"{i}_fast.wav"
            run(["-i", str(raw), "-af", _atempo_chain(f), "-ar", str(SR), "-ac", "1", str(sped)])
            a = _trim_silence(decode_audio(sped, SR, 1)[:, 0])
        st = int(s.start * SR)
        end = min(len(track), st + len(a))
        track[st:end] += a[: end - st]
        if progress:
            progress((i + 1) / max(1, len(segs)))
    return track[: int(total_duration * SR)]
