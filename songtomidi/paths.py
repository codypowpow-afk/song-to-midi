"""Locations of bundled resources, working both from source and inside a PyInstaller exe."""
import os
import sys
from pathlib import Path


def resource_dir() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent.parent


MODELS_DIR = resource_dir() / "models"
SOUNDFONT_DIR = resource_dir() / "soundfonts"
DEFAULT_SOUNDFONT = SOUNDFONT_DIR / "GeneralUser-GS.sf2"


def user_data_dir() -> Path:
    base = os.environ.get("APPDATA") or str(Path.home())
    p = Path(base) / "SongToMIDI"
    p.mkdir(parents=True, exist_ok=True)
    return p


def default_output_dir() -> Path:
    p = Path.home() / "Music" / "Song to MIDI"
    return p
