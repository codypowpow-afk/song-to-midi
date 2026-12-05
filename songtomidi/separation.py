"""Stem separation with Demucs, run as a two-stage cascade.

Stage 1: the fine-tuned 4-stem model (htdemucs_ft, a bag of 4 specialist models) gives the
         cleanest vocals / drums / bass.
Stage 2: the 6-stem model (htdemucs_6s) is run on stage 1's "other" residual to split it into
         guitar / piano / other.

Each model is run with `shifts` random time offsets that are averaged together, i.e. the file
is separated several times and the results combined, which measurably reduces artifacts.
"""
import math
import os

import numpy as np

from .paths import MODELS_DIR

STEMS = ["vocals", "drums", "bass", "guitar", "piano", "other"]

QUALITY = {
    # shifts = number of averaged separation runs, overlap = window overlap
    "standard": dict(shifts=1, overlap=0.25),
    "high": dict(shifts=3, overlap=0.5),
    "maximum": dict(shifts=6, overlap=0.5),
}

_models = {}


def _get_model(name):
    import torch  # noqa: F401
    from demucs.pretrained import get_model

    if name not in _models:
        _models[name] = get_model(name, repo=MODELS_DIR)
        _models[name].eval()
    return _models[name]


def _run_model(model, wav, shifts, overlap, progress, cancel):
    import torch
    from demucs.apply import apply_model

    n = wav.shape[-1]
    ref = wav.mean(0)
    mean, std = float(ref.mean()), float(ref.std()) + 1e-8
    x = torch.from_numpy(((wav - mean) / std).astype(np.float32))[None]

    n_models = len(getattr(model, "models", [model]))
    seg = float(getattr(model, "segment", 7.8) if not hasattr(model, "models") else model.models[0].segment)
    stride = seg * (1 - overlap) * model.samplerate
    chunks = max(1, math.ceil(n / stride))
    total = n_models * max(1, shifts) * chunks
    done = [0]

    def cb(d):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("cancelled")
        if d.get("state") == "end":
            done[0] += 1
            if progress:
                progress(min(1.0, done[0] / total))

    with torch.inference_mode():
        out = apply_model(model, x, shifts=shifts, split=True, overlap=overlap,
                          progress=False, num_workers=0, callback=cb)
    out = out[0].numpy() * std + mean
    return {name: out[i].astype(np.float32) for i, name in enumerate(model.sources)}


def separate(mix: np.ndarray, quality="high", progress=None, log=print, cancel=None):
    """mix: (2, n) float32 at 44100 Hz. Returns dict stem -> (2, n) array."""
    import torch

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    q = QUALITY[quality]
    shifts, overlap = q["shifts"], q["overlap"]

    def sub(lo, hi):
        return (lambda f: progress(lo + (hi - lo) * f)) if progress else None

    log(f"Separation stage 1/2: htdemucs_ft (4 specialist models x {shifts} averaged run(s))")
    m1 = _get_model("htdemucs_ft")
    s1 = _run_model(m1, mix, shifts, overlap, sub(0.0, 0.8), cancel)

    log(f"Separation stage 2/2: htdemucs_6s on the residual ({shifts} averaged run(s))")
    m2 = _get_model("htdemucs_6s")
    s2 = _run_model(m2, s1["other"], shifts, overlap, sub(0.8, 1.0), cancel)

    stems = {
        "vocals": s1["vocals"],
        "drums": s1["drums"],
        "bass": s1["bass"],
        "guitar": s2["guitar"],
        "piano": s2["piano"],
        "other": s2["other"],
    }
    # Whatever stage 2 thought was vocals/drums/bass inside the residual is leakage; keep it
    # out of the pitched stems so it can't produce false notes.
    return stems


def stem_activity(stem: np.ndarray, mix: np.ndarray, sr=44100):
    """Fraction of the song where this stem is audibly active, and its level vs. the mix (dB)."""
    hop = sr // 10
    s = stem.mean(0) if stem.ndim == 2 else stem
    m = mix.mean(0) if mix.ndim == 2 else mix
    n = len(s) // hop
    if n == 0:
        return 0.0, -120.0
    s_rms = np.sqrt(np.mean(s[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    m_rms = np.sqrt(np.mean(m[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    s_db, m_db = 20 * np.log10(s_rms), 20 * np.log10(m_rms)
    active = (s_db > -50) & (s_db > m_db - 24)
    rel = 10 * np.log10((np.sum(s_rms ** 2) + 1e-12) / (np.sum(m_rms ** 2) + 1e-12))
    return float(active.mean()), float(rel)
