"""Shared paths and constants."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
BIN_DIR = ROOT / "bin"
DEFAULT_OUTPUT_DIR = ROOT / "output"

for _d in (MODELS_DIR, BIN_DIR, DEFAULT_OUTPUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Keep Hugging Face downloads (Whisper, LaMa) inside the project folder.
os.environ.setdefault("HF_HOME", str(MODELS_DIR / "hf"))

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
