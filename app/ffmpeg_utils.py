"""Helpers around the ffmpeg binary (system ffmpeg, or the one bundled by imageio-ffmpeg)."""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import BIN_DIR

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def ffmpeg_exe() -> str:
    """Return a path to an ffmpeg executable named ``ffmpeg.exe`` (yt-dlp needs that name)."""
    local = BIN_DIR / "ffmpeg.exe"
    if local.exists():
        return str(local)
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg

    src = imageio_ffmpeg.get_ffmpeg_exe()
    shutil.copy2(src, local)
    return str(local)


def run(args: list[str], check: bool = True) -> subprocess.CompletedProcess:
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", *args]
    proc = subprocess.run(cmd, capture_output=True, creationflags=_CREATE_NO_WINDOW)
    if check and proc.returncode != 0:
        raise RuntimeError("ffmpeg failed:\n" + proc.stderr.decode("utf-8", "replace")[-2000:])
    return proc


def popen(args: list[str], stdin=None, stdout=None) -> subprocess.Popen:
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", *args]
    return subprocess.Popen(
        cmd, stdin=stdin, stdout=stdout, stderr=subprocess.PIPE, creationflags=_CREATE_NO_WINDOW
    )


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    duration: float
    frames: int
    has_audio: bool


def probe(path: str | Path) -> VideoInfo:
    import av

    with av.open(str(path)) as c:
        v = c.streams.video[0]
        fps = float(v.average_rate or v.guessed_rate or 25)
        if v.duration and v.time_base:
            duration = float(v.duration * v.time_base)
        elif c.duration:
            duration = c.duration / 1_000_000
        else:
            duration = 0.0
        frames = v.frames or int(round(duration * fps))
        return VideoInfo(
            width=v.codec_context.width,
            height=v.codec_context.height,
            fps=fps,
            duration=duration,
            frames=frames,
            has_audio=len(c.streams.audio) > 0,
        )


def read_frame(path: str | Path, t: float) -> np.ndarray:
    """Grab one BGR frame at time ``t`` seconds."""
    info = probe(path)
    proc = run(
        ["-ss", f"{max(0.0, t):.3f}", "-i", str(path), "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    )
    data = np.frombuffer(proc.stdout, np.uint8)
    return data[: info.width * info.height * 3].reshape(info.height, info.width, 3).copy()


def iter_frames(path: str | Path, info: VideoInfo, vf: str | None = None, size=None):
    """Yield BGR frames decoded by ffmpeg. ``size`` must be given when ``vf`` changes resolution."""
    w, h = size or (info.width, info.height)
    args = ["-i", str(path)]
    if vf:
        args += ["-vf", vf]
    args += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-fps_mode", "passthrough", "pipe:1"]
    proc = popen(args, stdout=subprocess.PIPE)
    n = w * h * 3
    count = 0
    try:
        while True:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            count += 1
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        if count == 0:
            proc.wait()
            raise RuntimeError("ffmpeg decoded no frames:\n" + proc.stderr.read().decode("utf-8", "replace")[-1500:])
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def decode_audio(path: str | Path, sr: int, channels: int) -> np.ndarray:
    """Decode audio as float32 array of shape (samples, channels)."""
    proc = run(["-i", str(path), "-vn", "-ac", str(channels), "-ar", str(sr), "-f", "f32le", "pipe:1"])
    a = np.frombuffer(proc.stdout, np.float32)
    return a.reshape(-1, channels).copy()


def write_wav(path: str | Path, audio: np.ndarray, sr: int) -> None:
    import wave

    audio = np.clip(audio, -1.0, 1.0)
    pcm = (audio * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(pcm.shape[1] if pcm.ndim == 2 else 1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
