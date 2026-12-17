"""Shared paths and constants."""
from pathlib import Path
import os
import sys

# Windowed mode (pythonw.exe) sets stdout/stderr to None; libraries like tqdm/hf_hub
# call .write() on them and crash with "'NoneType' object has no attribute 'write'".
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
BIN_DIR = ROOT / "bin"
DEFAULT_OUTPUT_DIR = ROOT / "output"

for _d in (MODELS_DIR, BIN_DIR, DEFAULT_OUTPUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Keep Hugging Face downloads (Whisper, LaMa) inside the project folder.
os.environ.setdefault("HF_HOME", str(MODELS_DIR / "hf"))
# Disable Xet CAS client (hf_xet) to avoid CAS Client / xorbs CDN errors on Windows.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

LAMA_REPO = "Carve/LaMa-ONNX"
LAMA_FILE = "lama_fp32.onnx"
MIGAN_REPO = "andraniksargsyan/migan"  # MI-GAN by Picsart AI Research, MIT licence
MIGAN_FILE = "migan_pipeline_v2.onnx"

# Free Microsoft Edge neural voices (no API key, no cost).
EDGE_VOICES = [
    "en-US-AriaNeural",
    "en-US-GuyNeural",
    "en-US-JennyNeural",
    "en-US-ChristopherNeural",
    "en-GB-SoniaNeural",
    "en-GB-RyanNeural",
    "en-AU-NatashaNeural",
    "en-IN-NeerjaNeural",
]

WHISPER_MODELS = ["tiny", "base", "small", "medium", "large-v3"]
