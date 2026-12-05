"""Audio loading / saving helpers (mp3, wav, flac, ogg via libsndfile)."""
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

SUPPORTED_EXTS = {".mp3", ".wav", ".flac", ".ogg", ".aif", ".aiff"}


def load_audio(path, sr: int = 44100) -> np.ndarray:
    """Load any supported file as float32 stereo, shape (2, n), resampled to `sr`."""
    data, file_sr = sf.read(str(path), always_2d=True, dtype="float32")
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    if file_sr != sr:
        data = soxr.resample(data, file_sr, sr, quality="VHQ").astype(np.float32)
    return np.ascontiguousarray(data.T)


def to_mono(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=0) if x.ndim == 2 else x


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    if x.ndim == 2:
        return np.ascontiguousarray(soxr.resample(x.T, sr_in, sr_out, quality="VHQ").T.astype(np.float32))
    return soxr.resample(x, sr_in, sr_out, quality="VHQ").astype(np.float32)


def save_wav(path, x: np.ndarray, sr: int = 44100):
    """x: (2, n) or (n,) float. Written as 16-bit PCM with peak protection."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = x.T if x.ndim == 2 else x
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    if peak > 0.999:
        data = data * (0.999 / peak)
    sf.write(str(path), data, sr, subtype="PCM_16")
