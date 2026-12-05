"""End-to-end processing of one song, and the saved project format."""
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

from . import __version__
from .audio_io import load_audio, resample, save_wav, to_mono
from .soundbank import DEFAULT_INSTRUMENTS, DEFAULT_PAN

SR = 44100
PITCHED = ["vocals", "bass", "guitar", "piano", "other"]


def safe_name(s):
    return re.sub(r'[<>:"/\\|?*]+', "_", s).strip() or "song"


def _file_sig(path):
    st = Path(path).stat()
    h = hashlib.sha1(f"{Path(path).name}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:12]
    return h


class Project:
    """A processed song: stems on disk + transcribed parts + chosen instruments."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.data = {}

    @property
    def json_path(self):
        return self.folder / "project.json"

    @classmethod
    def load(cls, folder_or_json):
        p = Path(folder_or_json)
        folder = p.parent if p.suffix.lower() == ".json" else p
        pr = cls(folder)
        pr.data = json.loads((folder / "project.json").read_text(encoding="utf-8"))
        return pr

    def save(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        self.json_path.write_text(json.dumps(self.data, indent=1), encoding="utf-8")

    @property
    def title(self):
        return self.data.get("title", self.folder.name)

    @property
    def parts(self):
        return self.data["parts"]

    @property
    def grid(self):
        from .rhythm import TempoGrid
        return TempoGrid.from_dict(self.data["grid"])

    @property
    def duration(self):
        return float(self.data["duration"])

    def part_notes(self, part):
        return [tuple(n) for n in part["notes"]]

    def export_midi(self, path=None, quantize=0, strength=1.0, only=None, include_muted=False):
        from .midi_out import write_midi
        path = Path(path or (self.folder / f"{safe_name(self.title)}.mid"))
        parts = []
        for p in self.parts:
            if only is not None and p["name"] != only:
                continue
            if not include_muted and only is None and not p.get("enabled", True):
                continue
            parts.append(dict(name=p["name"], notes=self.part_notes(p), instrument=p["instrument"],
                              volume=p.get("volume", 1.0), pan=p.get("pan", 0.0)))
        write_midi(path, parts, self.grid, self.title, quantize, strength)
        return path

    def export_all_midi(self, quantize=0, strength=1.0):
        main = self.export_midi(quantize=quantize, strength=strength)
        (self.folder / "midi").mkdir(exist_ok=True)
        for p in self.parts:
            self.export_midi(self.folder / "midi" / f"{p['name']}.mid", quantize, strength, only=p["name"])
        return main


def process(path, out_root, quality="high", tempo_mode="auto", progress=None, log=print, cancel=None,
            soundfont=None):
    """Full pipeline. Returns the Project."""
    from . import drums as drum_tx
    from . import melodic, rhythm
    from .separation import STEMS, separate, stem_activity

    t_start = time.time()
    path = Path(path)
    title = path.stem
    folder = Path(out_root) / safe_name(title)
    stem_dir = folder / "stems"
    folder.mkdir(parents=True, exist_ok=True)

    def prog(lo, hi):
        return (lambda f: progress(lo + (hi - lo) * f)) if progress else None

    # weights of each stage in the overall progress bar
    P_LOAD, P_SEP, P_RHY, P_TX = 0.01, 0.62, 0.65, 0.97

    log(f"Loading {path.name}")
    mix = load_audio(path, SR)
    duration = mix.shape[1] / SR
    log(f"  {duration:.1f}s, stereo {SR} Hz")
    if progress:
        progress(P_LOAD)

    # ---- separation (cached per source file + quality)
    sig = f"{_file_sig(path)}-{quality}-v1"
    meta_p = stem_dir / "stems.json"
    stems = None
    if meta_p.exists():
        try:
            meta = json.loads(meta_p.read_text())
            if meta.get("sig") == sig and all((stem_dir / f"{s}.wav").exists() for s in STEMS):
                stems = {s: load_audio(stem_dir / f"{s}.wav", SR) for s in STEMS}
                log("Using previously separated stems (same file and quality)")
        except Exception:
            stems = None
    if stems is None:
        stems = separate(mix, quality, prog(P_LOAD, P_SEP), log, cancel)
        for s, a in stems.items():
            save_wav(stem_dir / f"{s}.wav", a, SR)
        meta_p.write_text(json.dumps({"sig": sig}))
    if progress:
        progress(P_SEP)

    activity = {}
    for s in STEMS:
        act, rel = stem_activity(stems[s], mix, SR)
        activity[s] = dict(active=act, rel_db=rel)
        log(f"  stem {s:7s}: active {act * 100:5.1f}% of the song, level {rel:6.1f} dB vs mix")

    # ---- rhythm
    if cancel is not None and cancel.is_set():
        raise InterruptedError("cancelled")
    rsr = 22050
    mix22 = resample(to_mono(mix), SR, rsr)
    drums22 = resample(to_mono(stems["drums"]), SR, rsr) if activity["drums"]["active"] > 0.05 else None
    bass22 = resample(to_mono(stems["bass"]), SR, rsr) if activity["bass"]["active"] > 0.05 else None
    m = re.search(r"(?<!\d)(\d{2,3}(?:\.\d+)?)\s*bpm", title, re.I)
    bpm_hint = float(m.group(1)) if m and 40 <= float(m.group(1)) <= 250 else None
    grid, rinfo = rhythm.analyze(mix22, rsr, drums22, bass22, duration, tempo_mode, log, bpm_hint=bpm_hint)
    if progress:
        progress(P_RHY)

    # ---- transcription
    order = ["drums", "bass", "vocals", "guitar", "piano", "other"]
    todo = [s for s in order if activity[s]["active"] >= 0.02 and activity[s]["rel_db"] > -32]
    skipped = [s for s in order if s not in todo]
    if skipped:
        log("Skipping near-silent stems: " + ", ".join(skipped))
    results = {}
    reports = {}
    for i, s in enumerate(todo):
        lo = P_RHY + (P_TX - P_RHY) * i / max(1, len(todo))
        hi = P_RHY + (P_TX - P_RHY) * (i + 1) / max(1, len(todo))
        log(f"Transcribing {s} ...")
        if s == "drums":
            notes, rep = drum_tx.transcribe(stems[s], SR, quality, prog(lo, hi), log, cancel)
        else:
            notes, rep = melodic.transcribe(stems[s], SR, s, quality, prog(lo, hi), log, cancel)
        reports[s] = rep
        results[s] = notes
        log(f"  {s}: {len(notes)} notes")

    # cross-stem bleed removal for pitched parts
    cqts = {s: reports[s].pop("_cqt") for s in list(results) if "_cqt" in reports.get(s, {})}
    if len(cqts) > 1:
        log("Checking pitched parts against each other for bleed-through ...")
        cleaned = melodic.remove_cross_stem_leakage({s: results[s] for s in cqts}, cqts, log=log)
        results.update(cleaned)

    parts = []
    for s in todo:
        notes = results.get(s) or []
        if not notes:
            continue
        parts.append(dict(name=s, stem=f"stems/{s}.wav", notes=[list(n) for n in notes],
                          instrument=dict(DEFAULT_INSTRUMENTS[s]), volume=1.0, pan=DEFAULT_PAN[s],
                          enabled=True, report=reports[s]))

    pr = Project(folder)
    pr.data = dict(app_version=__version__, title=title, source=str(path), duration=duration,
                   sample_rate=SR, quality=quality, created=time.strftime("%Y-%m-%d %H:%M:%S"),
                   rhythm=rinfo, grid=grid.to_dict(), activity=activity, parts=parts,
                   soundfont=str(soundfont) if soundfont else None)
    pr.save()
    midi_path = pr.export_all_midi()
    if progress:
        progress(1.0)
    log(f"Done in {(time.time() - t_start) / 60:.1f} min -> {midi_path}")
    return pr
