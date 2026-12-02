"""Speech recognition + translation to English (free models only).

* Recognition: faster-whisper (OpenAI Whisper weights, MIT licence) running locally.
* Translation:  "google"  -> free Google Translate web endpoint via deep-translator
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


def _run(model, wav, task, language, progress, cancel_event, duration):
    segs, info = model.transcribe(
        str(wav), task=task, language=language, vad_filter=True, beam_size=5,
        condition_on_previous_text=False,
    )
    out = []
    for s in segs:
        if cancel_event is not None and cancel_event.is_set():
            break
        t = s.text.strip()
        if t:
            out.append(Segment(float(s.start), float(s.end), t))
        if progress and duration:
            progress(min(1.0, s.end / duration))
    return out, info


def transcribe_and_translate(wav: Path, model_size: str, translator: str, log, progress=None,
                             cancel_event=None, duration: float = 0.0):
    """Return (source_language, original_segments, english_segments)."""
    model = _load_model(model_size, log)
    log("Recognising speech...")
    orig, info = _run(model, wav, "transcribe", None, progress, cancel_event, duration)
    lang = info.language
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


def _google_translate(segs, lang, log):
    from deep_translator import GoogleTranslator

    src = {"zh": "zh-CN"}.get(lang, lang)
    try:
        tr = GoogleTranslator(source=src, target="en")
    except Exception:
        tr = GoogleTranslator(source="auto", target="en")
    log(f"Translating {len(segs)} captions to English (Google, free)...")
    out = []
    batch = 40
    for i in range(0, len(segs), batch):
        chunk = segs[i:i + batch]
        results = tr.translate_batch([s.text for s in chunk])
        for s, r in zip(chunk, results):
            out.append(Segment(s.start, s.end, (r or s.text).strip()))
    return out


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
