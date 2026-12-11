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


# Lines Whisper is known to invent over music, noise or silence (learned from subtitle credits
# and video outros in its training data). A caption containing one of these is never real speech.
_INVENTED = (
    "thanks for watching", "thank you for watching", "thanks for listening", "please subscribe",
    "like and subscribe", "subscribe to my channel", "don't forget to subscribe", "subtitles by",
    "subtitled by", "captions by", "transcribed by", "transcription by", "translated by",
    "amara.org", "www.", ".com", "http",
    "请不吝点赞", "請不吝點贊", "订阅", "訂閱", "点赞", "點贊", "打赏", "打賞", "字幕由", "字幕提供",
    "字幕组", "字幕組", "明镜与点点", "明鏡與點點", "谢谢观看", "謝謝觀看", "感谢观看", "感謝觀看",
    "ご視聴ありがとうございました", "チャンネル登録", "시청해주셔서 감사합니다", "구독과 좋아요",
    "untertitel", "sous-titres", "sous-titrage", "продолжение следует", "субтитры",
)
# Very short lines that are real when someone says them, but are also Whisper's favourite
# inventions: kept only when Whisper is clearly sure it heard them.
_STOCK = {"you", "thank you", "thanks", "thank you very much", "bye", "bye bye", "okay", "ok", "so",
          "oh", "the end", "谢谢", "謝謝", "谢谢大家", "ありがとうございました", "감사합니다"}


# Languages Whisper "hears" in music, humming and noise (rare in real videos). When it picks
# one of these without being very sure, there is no real speech to caption.
_MUSIC_LANGS = {"nn", "haw", "la", "ln", "jw", "su", "sn", "yo", "br", "mi", "ba", "tt", "bo",
                "lb", "fo", "sa", "oc", "mt", "tk", "ht", "sd", "ps", "my", "si", "lo"}


def speech_is_clear(lang: str, probability: float) -> bool:
    """False when Whisper can't tell which language it hears: music, humming, singing, noise.

    Real speech gives a confident language (Chinese speech: usually 90%+). On music Whisper
    guesses (e.g. Norwegian Nynorsk at 44%) and then invents lines in another language.
    """
    if probability < 0.5:
        return False
    return not (lang in _MUSIC_LANGS and probability < 0.9)


def _plain(text: str) -> str:
    import re

    return re.sub(r"[\s\W_]+", " ", text.lower(), flags=re.UNICODE).strip()


def _voice_activity(voice, mix, sr: int = 16000, hop: int = 320):
    """Per 20 ms: True where there is a real voice (loud enough, and a big part of the sound).

    ``voice`` is the voice separated from the soundtrack, ``mix`` the whole soundtrack.
    Music leaks a little into the separated voice, but far below the music itself.
    """
    import numpy as np

    n = min(len(voice), len(mix)) // hop
    if n == 0:
        return np.zeros(0, bool)

    def rms(x):
        x = np.asarray(x[: n * hop], np.float32).reshape(n, hop)
        return np.sqrt((x * x).mean(1))

    v, m = rms(voice), rms(mix)
    return (v > 0.005) & (v > 0.3 * m)  # -46 dBFS, and at least about a third of the sound


def _run(model, audio, task, language, progress, cancel_event, duration, voiced=None, log=None,
         strict=None, song=None):
    """``strict``: check every line harder (Whisper was only fairly sure of the language).
    None -> decide from the language Whisper detects. Returns ([], info) when there is
    no clear speech at all."""
    segs, info = model.transcribe(
        audio, task=task, language=language, vad_filter=True, beam_size=5,
        condition_on_previous_text=False, word_timestamps=True,
        hallucination_silence_threshold=2.0,  # skip invented text in long quiet parts
    )
    if language is None:
        if not speech_is_clear(info.language, info.language_probability):
            return [], info  # nothing is decoded: whatever Whisper wrote would be invented
        if strict is None:
            strict = info.language_probability < 0.8
    out, dropped = [], {}
    for s in segs:
        if cancel_event is not None and cancel_event.is_set():
            break
        t = s.text.strip()
        if t:
            # word timings are much tighter than segment timings -> captions/dub in sync
            words = [w for w in (s.words or []) if w.word.strip()]
            start = float(words[0].start) if words else float(s.start)
            end = float(words[-1].end) if words else float(s.end)
            why = _invented(s, t, words, start, end, voiced, bool(strict), song)
            if why:
                dropped[why] = dropped.get(why, 0) + 1
            else:
                out.append(Segment(start, max(end, start + 0.3), t))
        if progress and duration:
            progress(min(1.0, s.end / duration))
    if dropped and log:
        log(f"Removed {sum(dropped.values())} invented captions ("
            + ", ".join(f"{n} {w}" for w, n in dropped.items()) + ")")
    return out, info


def _invented(s, text, words, start, end, voiced, strict=False, song=None):
    """Why this caption is not real speech, or "" when it is."""
    plain = _plain(text)
    if not any(ch.isalnum() for ch in plain):
        return "with no words"  # "...", music notes
    sure = sum(w.probability for w in words) / len(words) if words else 1.0
    if s.compression_ratio > 2.4:
        return "repeating"  # Whisper stuck in a loop
    if s.avg_logprob < -1.0 or sure < 0.4:
        return "unsure"
    # no_speech_prob is given per 30 s of audio, not per line: real speech can score 0.6
    if s.no_speech_prob > 0.6 and s.avg_logprob < -0.5:
        return "with no speech"
    if strict and (s.avg_logprob < -0.5 or sure < 0.7):
        return "unsure"
    if any(p in text.lower() for p in _INVENTED):
        return "stock phrases"
    if plain in _STOCK and (sure < 0.75 or s.no_speech_prob > 0.3):
        return "stock phrases"
    if voiced is not None and len(voiced):
        a, b = int(start / 0.02), max(int(end / 0.02), int(start / 0.02) + 1)
        part = voiced[a:b]
        if not len(part) or part.mean() < 0.25:
            return "with no voice under them"
    if song is not None and song.sung(start, end):
        return "sung (song lyrics in the music)"
    return ""


def _song_check(audio, log):
    """Tells singing from talking, so song lyrics in the music are not captioned (None if unavailable)."""
    try:
        from .sound_tags import SongCheck

        return SongCheck(audio, log)
    except Exception as e:  # e.g. offline on the first run: the model can't be downloaded
        log(f"Could not load the speech/singing check ({e}); song lyrics may be captioned")
        return None


def transcribe_and_translate(wav: Path, model_size: str, translator: str, log, progress=None,
                             cancel_event=None, duration: float = 0.0, stats: dict | None = None,
                             voice: Path | None = None):
    """Return (source_language, original_segments, english_segments).

    ``wav`` is the soundtrack. ``voice`` (optional) is the voice separated from it: Whisper
    then listens to the voice only, and captions with no voice under them are dropped.
    ``stats`` (optional) receives ``language_probability`` - how sure Whisper is that
    there is real speech in that language (low for music-only videos).
    """
    from .ffmpeg_utils import decode_audio

    # decode with our ffmpeg (faster-whisper's own loader breaks with newer PyAV)
    mix = decode_audio(wav, 16000, 1)[:, 0]
    audio, voiced = mix, None
    if voice is not None:
        audio = decode_audio(voice, 16000, 1)[:, 0]
        voiced = _voice_activity(audio, mix)
        log(f"Voice heard in {voiced.mean() * len(voiced) * 0.02:.0f}s of the video")
    song = _song_check(audio, log)
    model = _load_model(model_size, log)
    log("Recognising speech...")
    orig, info = _run(model, audio, "transcribe", None, progress, cancel_event, duration, voiced, log,
                      song=song)
    lang, sure = info.language, float(info.language_probability)
    if stats is not None:
        stats["language_probability"] = sure
    log(f"Detected language: {lang} ({sure:.0%})")
    if not speech_is_clear(lang, sure):
        log(f"No clear speech: Whisper could not tell the language ({lang}, only {sure:.0%} sure) - "
            "this is music, humming or noise, so no captions are made")
        return lang, [], []
    if not orig:
        return lang, orig, []
    if lang == "en":
        return lang, orig, orig

    if translator == "google":
        try:
            eng = _google_translate(orig, lang, log)
            return lang, orig, eng
        except Exception as e:  # network down / rate limited
            log(f"Google translate failed ({e}); using offline Whisper translation")

    log("Translating speech to English with Whisper (offline)...")
    eng, _ = _run(model, audio, "translate", lang, progress, cancel_event, duration, voiced, log,
                  strict=sure < 0.8, song=song)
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
