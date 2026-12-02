# Bilibili Video Translator (desktop app)

Download a Bilibili video, remove its watermark **without blurring**, erase the original
burned-in captions, and produce an English version with English captions and English voice.
Everything uses **free** models; nothing needs an API key or a paid plan.

## Start

Double-click `run.bat` (the first run installs the components, a few minutes).

## How to use

1. Paste the video address and click **Download** (or **Open local file...**).
   For 1080p+ or members-only videos choose *Login cookies from* your browser, or give a `cookies.txt`.
2. Move the **Frame** slider to a frame showing the watermark. Drag red boxes around it
   (or click **Auto-detect watermark**). Click **Test removal on this frame** to check the result.
3. Adjust the blue dashed line so the original captions are below it.
4. Click **Start processing**. The result is in the output folder as `<title> [EN].mp4`,
   plus `.en.srt` and an original-language `.srt`.

## What runs under the hood (all free)

| Step | Tool | Notes |
|---|---|---|
| Download | yt-dlp + ffmpeg | best quality video + audio, no re-encode |
| Watermark / caption removal | **MI-GAN** inpainting (ONNX, MIT) — or **LaMa** (Apache-2.0) for best quality | fills the hole with matching texture instead of blur; only masked pixels change; temporal cache prevents flicker |
| Find burned-in captions | RapidOCR (PaddleOCR models, ONNX) | tight per-line text masks, 4 checks per second |
| Speech recognition | faster-whisper (Whisper, MIT) | runs locally on the CPU |
| Translation | Google Translate's free public endpoint (no key), or Whisper offline translate | automatic fallback to offline |
| English voice | Microsoft Edge neural voices (edge-tts, free) or offline Windows voices | lines are time-fitted to the original speech |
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

Models are downloaded once into the `models` folder (MI-GAN ~28 MB, LaMa ~208 MB if chosen, Whisper small ~460 MB).
