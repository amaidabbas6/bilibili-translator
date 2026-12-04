"""Speech recognition + translation to English (free models only).

* Recognition: faster-whisper (OpenAI Whisper weights, MIT licence) running locally.
* Translation:  "google"  -> free Google Translate web endpoint (no key)
                            (no key, no cost; falls back to Whisper if it fails)
                "whisper" -> Whisper's own built-in X->English translation, fully offline.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import MODELS_DIR


@dataclass
class Segment:
    start: float
    end: float
    text: str


def _load_model(size: str, log):
    from faster_whisper import WhisperModel

    log(f"Loading Whisper '{size}' model (downloads once)...")
    return WhisperModel(size, device="cpu", compute_type="int8",
                        download_root=str(MODELS_DIR / "whisper"))


def _run(model, audio, task, language, progress, cancel_event, duration):
    segs, info = model.transcribe(
        audio, task=task, language=language, vad_filter=True, beam_size=5,
        condition_on_previous_text=False, word_timestamps=True,
    )
    out = []
    for s in segs:
        if cancel_event is not None and cancel_event.is_set():
            break
        t = s.text.strip()
        if t:
            # word timings are much tighter than segment timings -> captions/dub in sync
            words = [w for w in (s.words or []) if w.word.strip()]
            start = float(words[0].start) if words else float(s.start)
            end = float(words[-1].end) if words else float(s.end)
            out.append(Segment(start, max(end, start + 0.3), t))
        if progress and duration:
            progress(min(1.0, s.end / duration))
    return out, info


def transcribe_and_translate(wav: Path, model_size: str, translator: str, log, progress=None,
                             cancel_event=None, duration: float = 0.0, stats: dict | None = None):
    """Return (source_language, original_segments, english_segments).

    ``stats`` (optional) receives ``language_probability`` - how sure Whisper is that
    there is real speech in that language (low for music-only videos).
    """
    from .ffmpeg_utils import decode_audio

    # decode with our ffmpeg (faster-whisper's own loader breaks with newer PyAV)
    wav = decode_audio(wav, 16000, 1)[:, 0]
    model = _load_model(model_size, log)
    log("Recognising speech...")
    orig, info = _run(model, wav, "transcribe", None, progress, cancel_event, duration)
    lang = info.language
    if stats is not None:
        stats["language_probability"] = float(info.language_probability)
    log(f"Detected language: {lang} ({info.language_probability:.0%})")
    if lang == "en":
        return lang, orig, orig

    if translator == "google":
        try:
            eng = _google_translate(orig, lang, log)
            return lang, orig, eng
        except Exception as e:  # network down / rate limited
            log(f"Google translate failed ({e}); using offline Whisper translation")

    log("Translating speech to English with Whisper (offline)...")
    eng, _ = _run(model, wav, "translate", lang, progress, cancel_event, duration)
    return lang, orig, eng


class _Google:
    """Google Translate's free public endpoint (the one browser extensions use). No key, no cost."""

    URL = "https://translate.googleapis.com/translate_a/single"

    def __init__(self, source: str):
        self.source = source

    def translate(self, text: str) -> str:
        import json
        import urllib.error
        import urllib.parse
        import urllib.request

        data = urllib.parse.urlencode(
            {"client": "gtx", "sl": self.source, "tl": "en", "dt": "t", "q": text}).encode()
        req = urllib.request.Request(self.URL, data=data, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                js = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code != 400 or self.source == "auto":
                raise
            self.source = "auto"  # a language code Google doesn't know (e.g. Whisper's "nn"): let it detect
            return self.translate(text)
        return "".join(part[0] for part in js[0] if part and part[0])


def _google_translate(segs, lang, log):
    import time

    tr = _Google({"zh": "zh-CN"}.get(lang, lang))
    log(f"Translating {len(segs)} captions to English (Google, free)...")
    # Send many lines per request (one per line); keeps us far below the free rate limit.
    texts = [s.text.replace("\n", " ") for s in segs]
    results: list[str] = []
    i = 0
    while i < len(texts):
        chunk = []
        size = 0
        while i + len(chunk) < len(texts) and size + len(texts[i + len(chunk)]) + 1 < 4000:
            size += len(texts[i + len(chunk)]) + 1
            chunk.append(texts[i + len(chunk)])
        if not chunk:  # a single very long line
            chunk = [texts[i][:4000]]
        for attempt in range(4):
            try:
                res = (tr.translate("\n".join(chunk)) or "").split("\n")
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
        if len(res) != len(chunk):  # line breaks merged by the translator: go line by line
            res = []
            for t in chunk:
                res.append(tr.translate(t) or t)
                time.sleep(0.3)
        results += res
        i += len(chunk)
        time.sleep(0.5)
    return [Segment(s.start, s.end, (r or s.text).strip()) for s, r in zip(segs, results)]


def translate_lines(segs, lang: str, log):
    """Translate on-screen caption text (no audio involved) with the free Google endpoint."""
    return _google_translate(segs, lang, log)


# ------------------------------------------------------------------ SRT
def _ts(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(segs, path: Path) -> None:
    lines = []
    for i, s in enumerate(segs, 1):
        lines += [str(i), f"{_ts(s.start)} --> {_ts(s.end)}", s.text, ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")
