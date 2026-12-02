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
| Watermark / caption removal | **LaMa** inpainting (ONNX, Apache-2.0) | fills the hole with matching texture instead of blur; only masked pixels change; temporal cache prevents flicker |
| Find burned-in captions | RapidOCR (PaddleOCR models, ONNX) | tight per-line text masks, 4 checks per second |
| Speech recognition | faster-whisper (Whisper, MIT) | runs locally on the CPU |
| Translation | Google Translate free endpoint, or Whisper offline translate | automatic fallback to offline |
| English voice | Microsoft Edge neural voices (edge-tts, free) or offline Windows voices | lines are time-fitted to the original speech |
| Final video | x264 CRF 16 (visually lossless) | English captions drawn at full resolution, so no blur |

## Speed

This PC has no NVIDIA GPU, so AI inpainting runs on the CPU. Only small crops around the logo/text
are processed and unchanged areas are reused between frames, but long videos can still take a while.
For a quick result pick **OpenCV (fast, softer)** as the engine. Whisper `small` is a good balance;
`medium` is more accurate but slower.

Models are downloaded once into the `models` folder (LaMa ~208 MB, Whisper small ~460 MB).
