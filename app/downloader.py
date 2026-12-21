"""Bilibili (and any yt-dlp supported site) downloader."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit, urlunsplit

from .ffmpeg_utils import ffmpeg_exe


class Cancelled(Exception):
    pass


# Attempt plan: first as Bilibili hands it out, then once more as-is (a fresh info fetch often
# lands on a healthy mirror), then on Bilibili's own mirrors. Their upos URLs are signed
# independently of the host, so the same path/query works on any upos mirror.
_MIRROR_PLAN = (None, None, "upos-sz-mirrorali.bilivideo.com", "upos-sz-mirrorcos.bilivideo.com")

_NETWORK_ERRORS = ("getaddrinfo", "failed to resolve", "name or service not known",
                   "timed out", "connection reset", "connection aborted", "connection refused",
                   "remote end closed", "max retries exceeded", "temporary failure",
                   "network is unreachable", "ssl", "incompleteread")


def _is_network_error(msg: str) -> bool:
    m = msg.lower()
    return any(k in m for k in _NETWORK_ERRORS)


def _swap_cdn_host(info: dict, host: str) -> None:
    """Point every Bilibili upos stream URL in an extracted info dict at another mirror."""
    def fix(u):
        if not isinstance(u, str):
            return u
        parts = urlsplit(u)
        if parts.hostname and parts.hostname.startswith("upos-"):
            return urlunsplit(parts._replace(netloc=host))
        return u

    for item in [info, *(info.get("entries") or [])]:
        if not isinstance(item, dict):
            continue
        item["url"] = fix(item.get("url"))
        for f in item.get("formats") or []:
            f["url"] = fix(f.get("url"))


def download(
    url: str,
    out_dir: Path,
    log: Callable[[str], None],
    progress: Callable[[float], None],
    cancel_event=None,
    cookies_file: str | None = None,
    cookies_browser: str | None = None,
) -> Path:
    """Download best video+audio as MP4. Returns the path of the downloaded file."""
    import yt_dlp

    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict = {}

    def hook(d):
        if cancel_event is not None and cancel_event.is_set():
            raise Cancelled()
        if d["status"] == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            if total:
                progress(d.get("downloaded_bytes", 0) / total)
        elif d["status"] == "finished":
            log(f"Downloaded part: {Path(d['filename']).name}")

    def pp_hook(d):
        if d["status"] == "finished" and d.get("info_dict", {}).get("filepath"):
            result["path"] = d["info_dict"]["filepath"]

    opts = {
        # Highest quality video + audio; merged into MP4 so nothing is re-encoded.
        # Prefer H.264 (fastest to decode/process, plays everywhere), else any codec.
        "format": "bv*[vcodec^=avc1]+ba/bv*+ba/b",
        # Bilibili's overseas CDN (Akamai mirror) answers 403 to open-ended requests and only
        # serves bounded byte ranges, so download in fixed-size chunks.
        "http_chunk_size": 5 * 1024 * 1024,
        "retries": 10,
        "fragment_retries": 10,
        "merge_output_format": "mp4",
        "outtmpl": str(out_dir / "%(title).80B [%(id)s].%(ext)s"),
        "ffmpeg_location": ffmpeg_exe(),
        "noplaylist": True,
        "progress_hooks": [hook],
        "postprocessor_hooks": [pp_hook],
        "writesubtitles": True,  # Bilibili CC subtitles when available
        "subtitleslangs": ["all", "-danmaku"],
        "quiet": True,
        "noprogress": True,  # the app shows its own progress; the windowed app has no console
        "no_warnings": True,
    }
    if cookies_file:
        opts["cookiefile"] = cookies_file
    elif cookies_browser:
        opts["cookiesfrombrowser"] = (cookies_browser,)

    path = None
    for attempt, host in enumerate(_MIRROR_PLAN):
        if cancel_event is not None and cancel_event.is_set():
            raise Cancelled()
        log(f"Fetching video info: {url}" + (f" (retry {attempt}, server {host})" if host else
                                              f" (retry {attempt})" if attempt else ""))
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=False)
                if host:
                    _swap_cdn_host(info, host)
                info = ydl.process_ie_result(info, download=True)
                if "entries" in info:  # multi-part videos: take the first part
                    info = info["entries"][0]
                path = result.get("path") or ydl.prepare_filename(info)
            break
        except yt_dlp.utils.DownloadError as e:
            if isinstance(getattr(e, "exc_info", (None, None))[1], Cancelled):
                raise Cancelled() from e
            if not _is_network_error(str(e)) or attempt == len(_MIRROR_PLAN) - 1:
                raise
            log(f"Network problem reaching the video server, trying again: {str(e)[:160]}")
            time.sleep(3)
    p = Path(path)
    if not p.exists():
        p = p.with_suffix(".mp4")
    log(f"Saved: {p}")
    return p
