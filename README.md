# Bilibili Video Translator (desktop app)

Download a Bilibili video, remove its watermark **without blurring**, erase the original
burned-in captions, and produce an English version with English captions and English voice.
Everything uses **free** models; nothing needs an API key or a paid plan.

## Start

Double-click `run.bat` (the first run installs the components, a few minutes).

## How to use

1. Paste the video address and click **Download** (or **Open local file**).
   For 1080p+ or members-only videos, click **Not signed in** and pick the browser where you
   are logged in to bilibili.com (or load a `cookies.txt`).
2. Drag the slider under the preview to a frame that shows the watermark. Use the floating tools
   on the preview: **auto-detect** (sparkle), or **draw a box** around the logo.
   The **eye** tool (or the *Cleaned* / *Split* view) shows the cleaned frame side by side.
3. Drag the blue dashed line so the original captions sit below it.
   To **remove parts** of the video, move the slider to where a part starts, click **Mark start**,
   move to where it ends and click **Cut to here**. Removed parts show in red on the timeline
   (click one, or **Undo cut**, to put it back). Captions and the English voice follow the shorter video.
4. Pick options on the right (fill engine, captions, voice — the ▶ button plays a voice sample),
   check the time estimate, and click **Translate video**.
5. The processing screen shows a live before/after, each step, and the time left.
   **Pause** and **Cancel** work at any time. When done: **Open video** or **Show in folder**.
   The result is `<title> [EN].mp4`, plus `.en.srt` and an original-language `.srt`.

## What runs under the hood (all free)

| Step | Tool | Notes |
|---|---|---|
| Download | yt-dlp + ffmpeg | best quality video + audio, no re-encode |
| Watermark / caption removal | **MI-GAN** inpainting (ONNX, MIT) — or **LaMa** (Apache-2.0) for best quality | fills the hole with matching texture instead of blur; only masked pixels change; temporal cache prevents flicker |
| Find burned-in captions | RapidOCR (PaddleOCR models, ONNX) | tight per-line text masks, 4 checks per second |
| Speech recognition | faster-whisper (Whisper, MIT) | runs locally on the CPU |
| Speech vs. singing | CED-mini sound tagger (AudioSet, free ONNX, CPU) | song lyrics in background music are never turned into captions |
| Translation | Google Translate's free public endpoint (no key), or Whisper offline translate | automatic fallback to offline |
| English voice | Microsoft Edge neural voices (edge-tts, free) or offline Windows voices | lines are time-fitted to the original speech |
| Background music | UVR MDX-Net Kim_Vocal_2 (free ONNX, CPU) | removes the original speaker's voice so only music/sounds stay under the English voice |
| Channel logo | your own PNG/WEBP (Channel logo card) | drawn at full resolution on every frame; a plain white/solid background is made transparent; put it in `branding/` to load it automatically |
| Vertical Short (9:16) | built in (Vertical Short card) | 1080×1920 for Shorts/Reels/TikTok: the whole picture stays sharp in the middle with **black bars** above and below (or a blurred copy, if you pick it), captions go under the picture; saved as `… [EN Short].mp4` |
| Playback speed | built in (Playback speed card) | 0.5× to 2×, like YouTube's speed setting: voices keep their normal pitch, burned-in and .srt captions are re-timed to match |
| Captions written on screen | RapidOCR (free, offline) | the original captions written on the video are **erased** (captions on a background box are erased together with the box) and never translated: English captions come only from the speech. A video with no speech gets no English captions, just the clean picture and your logo |
| Final video | x264 CRF 16 (visually lossless) | English captions drawn at full resolution, so no blur |

## Speed

AI inpainting runs on the CPU. Only the area around the logo/text is processed, and the fill is
reused between frames while the background there doesn't change.

Measured on an Intel i5-7300U (2 cores, 2017 laptop):

| Engine | Time per removal area per frame |
|---|---|
| MI-GAN (default) | ~2 s |
| LaMa | ~20 s |
| OpenCV | < 0.05 s (softer fill) |

So a video with a watermark *and* burned-in captions costs roughly 4 s per changed frame with MI-GAN.
Long videos are an overnight job on such a laptop; a recent desktop CPU is several times faster.
Use **OpenCV** for a quick draft. Whisper `small` is a good speech-model balance; `medium` is more accurate but slower.

Models are downloaded once into the `models` folder (MI-GAN ~28 MB, LaMa ~208 MB if chosen, Whisper small ~460 MB, speech/singing check ~10 MB).
