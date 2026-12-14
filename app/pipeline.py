"""End-to-end processing: download -> speech -> English captions/dub -> clean video -> final MP4."""
from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import ffmpeg_utils as ff
from .downloader import Cancelled, download


def keep_ranges(duration: float, cuts) -> list[tuple[float, float]]:
    """The parts of the video left after removing ``cuts`` [(start, end)] in seconds."""
    merged = []
    for a, b in sorted((max(0.0, min(a, b)), min(duration, max(a, b))) for a, b in cuts):
        if b - a < 0.05:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    keep, t = [], 0.0
    for a, b in merged:
        if a - t >= 0.05:
            keep.append((t, a))
        t = b
    if duration - t >= 0.05:
        keep.append((t, duration))
    return keep


SPEEDS = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)


def atempo(speed: float) -> str:
    """Audio speed change that keeps the voice's pitch (ffmpeg's atempo works in 0.5-2.0 steps)."""
    parts = []
    while speed > 2.0:
        parts.append("atempo=2.0")
        speed /= 2.0
    while speed < 0.5:
        parts.append("atempo=0.5")
        speed /= 0.5
    parts.append(f"atempo={speed:.6g}")
    return ",".join(parts)


def _retimed(segs, speed: float):
    from types import SimpleNamespace

    return [SimpleNamespace(start=x.start / speed, end=x.end / speed, text=x.text) for x in segs]


def to_source_time(t: float, keep) -> float:
    """Map a time in the cut video back to the original video's timeline."""
    for a, b in keep:
        if t <= b - a:
            return a + t
        t -= b - a
    return keep[-1][1] if keep else t


# Captions are always looked for at least from here down. The caption area can be moved up
# (captions placed higher) but never below this: a line dragged under the captions made the
# app skip them, and the original captions stayed on the video.
CAPTION_BAND_LOWEST = 0.62


@dataclass
class Options:
    url: str = ""
    local_file: str = ""
    out_dir: str = ""
    cuts: list = field(default_factory=list)  # [(start, end)] seconds removed from the video
    speed: float = 1.0  # playback speed of the result, 0.5-2.0 (like YouTube's speed setting)
    cookies_file: str = ""
    cookies_browser: str = ""
    # watermark
    remove_watermark: bool = True
    watermark_regions: list = field(default_factory=list)  # [(x, y, w, h)] in video pixels
    inpaint_engine: str = "migan"  # "migan" (sharp AI fill) | "lama" (best, slow) | "opencv" (fast)
    # burned-in (original language) captions
    remove_captions: bool = True  # the original captions written on the video are always erased
    caption_band_top: float = 0.62  # captions searched from this height ratio to the bottom
    # English captions + audio
    burn_subs: bool = True
    soft_subs: bool = True
    dub_audio: bool = True
    whisper_model: str = "small"
    translator: str = "google"  # "google" (free) | "whisper" (offline)
    tts_engine: str = "edge"  # "edge" (free) | "offline"
    voice: str = "en-US-AriaNeural"
    original_volume: float = 0.5  # music/ambience (original voice removed) kept under the dub
    music_follows_speed: bool = False  # sped-up/slowed video: False = music at normal speed, True = music at video speed
    # channel logo drawn on every frame
    logo_path: str | None = None
    logo_corner: str = "top-right"  # top-left | top-right | bottom-left | bottom-right
    logo_size: str = "medium"  # small | medium | large
    logo_opacity: float = 0.9
    logo_edge: bool = True  # thin white sticker border, readable on any colour
    # vertical short (YouTube Shorts / Reels / TikTok)
    short_format: bool = False  # 1080x1920 with the full picture in the middle
    short_fill: str = "black"  # space above/below the picture: "black" bars or "blur" (blurred copy)
    crf: int = 16  # x264 quality: 16 is visually lossless


class Pipeline:
    def __init__(self, opts: Options, log: Callable[[str], None],
                 progress: Callable[[str, float], None], cancel_event,
                 pause_event=None, preview: Callable | None = None):
        """``preview(original, cleaned, frame_index, total)`` is called now and then while rendering."""
        self.o = opts
        self.log = log
        self.progress = progress
        self.cancel = cancel_event
        self.pause = pause_event
        self.preview = preview
        self.lang = None
        self.eng_segs = []
        self.cap_track = None
        self.source = None
        self.keep = None  # kept (start, end) ranges of the original when parts were cut
        self.partial = None  # the video being rendered: playable while it grows (watch_so_far)
        self._snaps = 0
        self.audio_at_speed = None  # the English mix: voice already sped up, music at normal speed

    def _check(self):
        while self.pause is not None and self.pause.is_set() and not self.cancel.is_set():
            time.sleep(0.2)
        if self.cancel.is_set():
            raise Cancelled()

    # ------------------------------------------------------------------ run
    def run(self) -> Path:
        o = self.o
        out_dir = Path(o.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. source video
        if o.local_file:
            src = Path(o.local_file)
        else:
            self.progress("Downloading", 0)
            src = download(o.url, out_dir / "downloads", self.log,
                           lambda f: self.progress("Downloading", f), self.cancel,
                           o.cookies_file or None, o.cookies_browser or None)
        self._check()
        self.source = src
        info = ff.probe(src)
        self.log(f"Video: {info.width}x{info.height} @ {info.fps:.2f} fps, {info.duration:.1f}s")
        work = out_dir / "work" / src.stem[:60]
        work.mkdir(parents=True, exist_ok=True)
        name = src.stem

        # 1b. remove the parts the user cut out; everything after works on the shorter video
        if o.cuts:
            keep = keep_ranges(info.duration, o.cuts)
            if not keep:
                raise RuntimeError("All of the video is marked to be removed.")
            if keep != [(0.0, info.duration)]:
                src, info = self._cut(src, info, keep, work)
                self.keep = keep

        # 2. English text: only from the speech (text written on screen is erased, never translated)
        need_eng = o.burn_subs or o.soft_subs or o.dub_audio
        eng_segs, lang, orig = [], None, []
        if need_eng and info.has_audio:
            from .speech import transcribe_and_translate

            wav16 = work / "speech16k.wav"
            ff.run(["-i", str(src), "-vn", "-ac", "1", "-ar", "16000", str(wav16)])
            voice = self._split_voice(src, work)  # Whisper hears only the voice, not the music
            self.progress("Recognising speech", 0)
            lang, orig, eng_segs = transcribe_and_translate(
                wav16, o.whisper_model, o.translator, self.log,
                lambda f: self.progress("Recognising speech", f), self.cancel, info.duration,
                voice=voice)
            self._check()
            if not eng_segs:
                self.log("No speech found - no English captions or voice will be added")
        elif need_eng:
            self.log("The video has no sound - no English captions or voice will be added")
        if eng_segs:
            from .speech import write_srt

            self.lang, self.eng_segs = lang, eng_segs
            sp = o.speed if o.speed > 0 else 1.0
            write_srt(_retimed(orig, sp), out_dir / f"{name}.{lang}.srt")  # timed for the result's speed
            write_srt(_retimed(eng_segs, sp), out_dir / f"{name}.en.srt")
            self.log(f"Wrote {len(eng_segs)} English captions")

        # 3. English audio
        audio_path = None  # None -> keep original audio stream
        if o.dub_audio and eng_segs and lang != "en":
            from .tts import SR, synthesize_track

            self.progress("Generating English voice", 0)
            self.log("Generating English voice-over...")
            keep_music = o.original_volume > 0
            share = 0.35 if keep_music else 1.0  # progress share of the voice synthesis
            dub = synthesize_track(eng_segs, info.duration, o.tts_engine, o.voice, self.log,
                                   lambda f: self.progress("Generating English voice", f * share), self.cancel)
            self._check()
            # music at video speed: mix at 1x here; the whole mix gets the speed change when saving
            speed = 1.0 if o.music_follows_speed else self._speed()
            if speed != 1.0:
                # Only the English voice follows the playback speed; the background music
                # stays at its normal speed (this mix is already timed for the result).
                raw, fast = work / "dub_1x.wav", work / "dub_speed.wav"
                ff.write_wav(raw, dub, SR)
                ff.run(["-i", str(raw), "-af", atempo(speed), "-ar", str(SR), "-ac", "1", str(fast)])
                dub = ff.decode_audio(fast, SR, 1)[:, 0]
            n = len(dub)
            mix = np.zeros((n, 2), np.float32)
            if keep_music:
                # keep the music/ambience but not the original speaker's voice
                music_wav = work / "music.wav"
                if not music_wav.exists():  # made with the voice before recognising speech
                    from .separate import SR as SEP_SR, remove_vocals

                    self.log("Removing the original voice from the soundtrack (keeps the music)...")
                    music = remove_vocals(ff.decode_audio(src, SEP_SR, 2), self.log,
                                          lambda f: self.progress("Generating English voice", share + (1 - share) * f),
                                          self.cancel)
                    self._check()
                    ff.write_wav(music_wav, music, SEP_SR)
                orig_audio = ff.decode_audio(music_wav, SR, 2)
                if speed != 1.0 and len(orig_audio):
                    # music at normal speed, cut (or repeated) to the sped-up video's length
                    target = int(round(len(orig_audio) / speed))
                    if target > len(orig_audio):
                        orig_audio = np.tile(orig_audio, (-(-target // len(orig_audio)), 1))
                    orig_audio = orig_audio[:target]
                if len(orig_audio) > n:
                    mix = np.zeros((len(orig_audio), 2), np.float32)
                mix[: len(orig_audio)] += orig_audio * o.original_volume
            mix[: len(dub)] += dub[:, None] * 0.95
            peak = float(np.abs(mix).max() or 1.0)
            if peak > 0.99:
                mix /= peak / 0.99
            audio_path = work / "english_audio.wav"
            ff.write_wav(audio_path, mix, SR)
            if speed != 1.0:
                self.audio_at_speed = audio_path  # already timed for the result: no second speed change
        elif o.dub_audio and lang == "en":
            self.log("Audio is already English - keeping original audio")

        # 4. what to erase
        wm_mask, cap_track = self._find_text(src, info)
        self.cap_track = cap_track
        self._check()

        # 5. frame-by-frame: erase + draw English captions
        canvas = None
        out_w, out_h = info.width, info.height
        if o.short_format:
            from .render import ShortCanvas

            canvas = ShortCanvas(info.width, info.height, fill=o.short_fill)
            out_w, out_h = canvas.W, canvas.H
            self.log(f"Short format: {out_w}x{out_h}, picture {canvas.w}x{canvas.h}"
                     + ((" on a blurred background" if o.short_fill == "blur" else " with black bars")
                        if canvas.fills else ""))
        renderer = None
        if o.burn_subs and eng_segs:
            from .render import CaptionRenderer

            top = None
            if canvas is not None and canvas.below >= out_h * 0.14:
                top = canvas.y + canvas.h + int(out_h * 0.025)  # in the space under the picture
            renderer = CaptionRenderer(eng_segs, out_w, out_h, top=top)
        logo = None
        if o.logo_path and Path(o.logo_path).exists():
            from .render import LogoOverlay

            logo = LogoOverlay(o.logo_path, out_w, out_h, o.logo_corner, o.logo_size,
                               o.logo_opacity, o.logo_edge)
            self.log(f"Adding logo: {Path(o.logo_path).name} ({o.logo_corner})")
        elif o.logo_path:
            self.log(f"Logo not added: the file is missing ({o.logo_path})")
        else:
            self.log("Logo: off")
        if wm_mask is not None or (cap_track and any(m is not None for m in cap_track.masks)) or renderer or logo or canvas or self._speed() != 1.0:
            video_only = work / "video_clean.mp4"
            sound = audio_path or (src if info.has_audio else None)
            self._process_frames(src, info, wm_mask, cap_track, renderer, video_only, logo, canvas, sound)
        else:
            video_only = src

        # 6. mux
        self.progress("Saving", 0)
        final = out_dir / f"{name} [EN{' Short' if o.short_format else ''}].mp4"
        args = ["-i", str(video_only)]
        args += ["-i", str(audio_path)] if audio_path else ["-i", str(src)]
        maps = ["-map", "0:v:0"]
        if audio_path or info.has_audio:
            maps += ["-map", "1:a:0"]
        srt = out_dir / f"{name}.en.srt"
        if o.soft_subs and eng_segs:
            args += ["-i", str(srt)]
            maps += ["-map", "2:0", "-c:s", "mov_text", "-metadata:s:s:0", "language=eng"]
        speed = self._speed()
        codec_a = ["-c:a", "aac", "-b:a", "192k"] if (audio_path or self.keep or speed != 1.0) else ["-c:a", "copy"]
        if speed != 1.0 and audio_path and audio_path == self.audio_at_speed:
            self.log(f"Playback speed: {speed:g}x"
                     + (" (background music kept at normal speed)" if o.original_volume > 0 else ""))
        elif speed != 1.0 and (audio_path or info.has_audio):
            codec_a = ["-af", atempo(speed)] + codec_a  # faster/slower, same pitch
            self.log(f"Playback speed: {speed:g}x"
                     + (" (background music at video speed)" if audio_path and o.original_volume > 0 else ""))
        ff.run(args + maps + ["-c:v", "copy", *codec_a, "-movflags", "+faststart", str(final)])
        self.progress("Done", 1)
        self.log(f"Finished: {final}")
        return final

    def _split_voice(self, src, work):
        """Separate the voice from the music: voice.wav for Whisper, music.wav for the dub.

        Whisper invents text when it hears only music; on the voice alone it has nothing to
        invent from. Returns None (Whisper then hears the whole soundtrack) if this fails.
        """
        from .separate import SR as SEP_SR, split_vocals

        for f in ("voice.wav", "music.wav"):
            (work / f).unlink(missing_ok=True)  # from an earlier run of a different cut
        self.progress("Separating voice from music", 0)
        self.log("Separating the voice from the music...")
        try:
            voice, music = split_vocals(ff.decode_audio(src, SEP_SR, 2), self.log,
                                        lambda f: self.progress("Separating voice from music", f), self.cancel)
        except Exception as e:  # e.g. offline on the first run: the model can't be downloaded
            self._check()
            self.log(f"Could not separate the voice ({e}); recognising speech from the whole soundtrack")
            return None
        self._check()
        ff.write_wav(work / "music.wav", music, SEP_SR)
        ff.write_wav(work / "voice.wav", voice, SEP_SR)
        return work / "voice.wav"

    def _find_text(self, src, info):
        """Watermark mask and burned-in caption track (OCR) - whichever are to be erased."""
        o = self.o
        from .masks import detect_captions, detect_watermark

        wm_mask = cap_track = None
        if o.remove_watermark:
            self.progress("Finding watermark", 0)
            self.log("Locating watermark...")
            wm_mask = detect_watermark(src, info, regions=o.watermark_regions or None, log=self.log)
            if not wm_mask.any():
                self.log("No static watermark found")
                wm_mask = None
        self._check()
        if o.remove_captions:
            lab = "Finding burned-in captions"
            top = min(o.caption_band_top, CAPTION_BAND_LOWEST)
            self.log(f"Looking for the original captions from {top:.0%} of the picture height down")
            self.progress(lab, 0)
            self.log("Scanning for burned-in captions (OCR)...")
            cap_track = detect_captions(src, info, band=(top, 1.0), log=self.log,
                                        progress=lambda f: self.progress(lab, f), cancel_event=self.cancel)
        self._check()
        return wm_mask, cap_track

    def _speed(self) -> float:
        sp = float(self.o.speed or 1.0)
        return 1.0 if abs(sp - 1.0) < 1e-3 else min(4.0, max(0.25, sp))

    # ----------------------------------------------------------- cutting
    def _cut(self, src, info, keep, work):
        removed = info.duration - sum(b - a for a, b in keep)
        self.log(f"Cutting out the removed parts ({removed:.1f}s in total)...")
        self.progress("Cutting video", 0)
        # start included, end excluded: otherwise each kept part gains one frame and the picture drifts
        expr = "+".join(f"gte(t,{a:.3f})*lt(t,{b:.3f})" for a, b in keep)
        dst = work / "cut.mp4"
        args = ["-i", str(src), "-vf", f"select='{expr}',setpts=N/FRAME_RATE/TB",
                "-c:v", "libx264", "-crf", "12", "-preset", "fast", "-pix_fmt", "yuv420p"]
        if info.has_audio:
            args += ["-af", f"aselect='{expr}',asetpts=N/SR/TB", "-c:a", "pcm_s16le"]
            dst = work / "cut.mkv"  # lossless audio until the final mix
        else:
            args += ["-an"]
        ff.run(args + [str(dst)])
        self._check()
        new = ff.probe(dst)
        self.log(f"Video after cutting: {new.duration:.1f}s (was {info.duration:.1f}s)")
        self.progress("Cutting video", 1)
        return dst, new

    # --------------------------------------------------------- frame loop
    def watch_so_far(self) -> Path | None:
        """Copy what has been rendered so far into a normal video file anyone can play.

        The video is written in small self-contained pieces (2 s each), so the part already
        written plays fine while the rest is still being made. Safe to call from another thread.
        """
        part = self.partial
        if part is None or not part.exists() or part.stat().st_size < 50_000:
            return None
        self._snaps += 1
        dst = part.with_name(f"watch_so_far_{self._snaps}.mp4")
        for old in part.parent.glob("watch_so_far_*.mp4"):
            try:
                old.unlink()  # a player may still have the last one open: then it stays
            except OSError:
                pass
        # the last piece may be half-written: ffmpeg stops there and reports an error
        ff.run(["-i", str(part), "-map", "0", "-c", "copy", "-shortest", "-movflags", "+faststart", str(dst)],
               check=False)
        return dst if dst.exists() and dst.stat().st_size > 10_000 else None

    def _process_frames(self, src, info, wm_mask, cap_track, renderer, dst, logo=None, canvas=None, sound=None):
        from .inpaint import Inpainter, TemporalCache

        o = self.o
        inp = Inpainter(o.inpaint_engine, self.log) if (wm_mask is not None or cap_track) else None
        cache = TemporalCache()
        speed = self._speed()
        # Sound goes in too, and the file is written in 2-second pieces (a keyframe each):
        # that way the part already rendered can be watched, with sound, before the end.
        args = ["-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{canvas.W}x{canvas.H}" if canvas else f"{info.width}x{info.height}",
                "-r", f"{info.fps:.6f}", "-i", "pipe:0"]
        if sound is not None:
            args += ["-i", str(sound), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "160k"]
            if speed != 1.0 and sound != self.audio_at_speed:  # the English mix is already timed
                args += ["-af", atempo(speed)]
        args += ["-c:v", "libx264", "-crf", str(o.crf), "-preset", "medium", "-pix_fmt", "yuv420p",
                 "-g", str(max(1, round(info.fps * 2))),
                 "-movflags", "frag_keyframe+empty_moov+default_base_moof", str(dst)]
        dst.unlink(missing_ok=True)
        self.partial = dst
        enc = ff.popen(args, stdin=subprocess.PIPE)
        self.log("Rendering clean video (sharp AI fill, no blur)...")
        total = max(1, info.frames)
        k = 0  # output frame number; output frame k shows source frame floor(k * speed)
        t0 = time.time()
        try:
            for idx, frame in enumerate(ff.iter_frames(src, info)):
                self._check()
                if int(k * speed + 1e-6) > idx:
                    continue  # faster than 1x: this frame is dropped, so don't spend time on it
                t = idx / info.fps
                mask = wm_mask
                if cap_track is not None:
                    cm = cap_track.mask_at(t)
                    if cm is not None:
                        mask = cm if mask is None else (mask | cm)
                out = inp.inpaint(frame, mask, cache) if (inp and mask is not None) else frame.copy()
                if canvas:
                    out = canvas.compose(out)
                if renderer:
                    out = renderer.draw(out, t)
                if logo:
                    out = logo.draw(out)
                data = out.tobytes()
                while int(k * speed + 1e-6) == idx:  # slower than 1x: frames are shown more than once
                    enc.stdin.write(data)
                    k += 1
                if self.preview and (idx % 12 == 0 or idx == total - 1):
                    before = canvas.compose(frame) if canvas else frame.copy()
                    self.preview(before, out.copy(), idx, total)
                if idx % 10 == 0:
                    f = (idx + 1) / total
                    eta = (time.time() - t0) / f * (1 - f) if f > 0 else 0
                    self.progress(f"Rendering video (ETA {int(eta // 60)}m{int(eta % 60):02d}s)", f)
        finally:
            enc.stdin.close()
            err = enc.stderr.read().decode("utf-8", "replace")
            enc.wait()
        if enc.returncode != 0 and not self.cancel.is_set():
            raise RuntimeError("Video encoding failed:\n" + err[-1500:])
