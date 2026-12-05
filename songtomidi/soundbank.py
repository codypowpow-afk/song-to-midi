"""SoundFont sound bank: instrument catalogue and offline rendering of the rebuilt song."""
from pathlib import Path

import numpy as np

from .paths import DEFAULT_SOUNDFONT

GM_FAMILIES = ["Piano", "Chromatic Percussion", "Organ", "Guitar", "Bass", "Strings", "Ensemble",
               "Brass", "Reed", "Pipe", "Synth Lead", "Synth Pad", "Synth Effects", "Ethnic",
               "Percussive", "Sound Effects"]

DEFAULT_INSTRUMENTS = {
    "vocals": dict(bank=0, program=53, drums=False),   # Voice Oohs
    "drums": dict(bank=128, program=0, drums=True),    # Standard kit
    "bass": dict(bank=0, program=33, drums=False),     # Finger bass
    "guitar": dict(bank=0, program=27, drums=False),   # Clean electric guitar
    "piano": dict(bank=0, program=0, drums=False),     # Grand piano
    "other": dict(bank=0, program=48, drums=False),    # String ensemble
}
DEFAULT_PAN = {"vocals": 0.0, "drums": 0.0, "bass": 0.0, "guitar": -0.35, "piano": 0.3, "other": 0.15}


class SoundBank:
    def __init__(self, path=None):
        import tinysoundfont as tsf
        self.path = Path(path or DEFAULT_SOUNDFONT)
        self._synth = tsf.Synth()
        self._sfid = self._synth.sfload(str(self.path))
        self.presets = []  # list of dicts: bank, program, drums, name, family
        for bank in list(range(0, 128)) + [128]:
            for prog in range(128):
                try:
                    name = self._synth.sfpreset_name(self._sfid, bank, prog)
                except Exception:
                    name = None
                if not name:
                    continue
                drums = bank >= 120
                fam = "Drum Kits" if drums else GM_FAMILIES[prog // 8]
                if bank == 120:
                    continue  # duplicate kits exposed on bank 120; use 128
                self.presets.append(dict(bank=bank, program=prog, drums=drums, name=name.strip(), family=fam))

    def label(self, inst):
        n = self.name_of(inst)
        if inst.get("drums"):
            return f"{n}  [kit {inst['program']}]"
        return f"{n}  [{inst['program'] + 1}" + (f" / bank {inst['bank']}]" if inst["bank"] else "]")

    def name_of(self, inst):
        for p in self.presets:
            if p["bank"] == inst["bank"] and p["program"] == inst["program"]:
                return p["name"]
        return f"Program {inst['program']}"

    def has(self, inst):
        return any(p["bank"] == inst["bank"] and p["program"] == inst["program"] for p in self.presets)


def render(parts, duration, sf_path=None, sr=44100, progress=None, cancel=None):
    """Render parts to stereo float32 (n, 2).

    parts: list of dicts with keys notes [(s, e, pitch, vel)], instrument {bank, program, drums},
           volume (0..1.5), pan (-1..1)
    """
    import tinysoundfont as tsf

    synth = tsf.Synth(gain=-8, samplerate=sr)
    sfid = synth.sfload(str(sf_path or DEFAULT_SOUNDFONT), max_voices=512)
    events = []
    free_ch = [c for c in range(16) if c != 9]
    for part in parts:
        inst = part["instrument"]
        if inst.get("drums"):
            ch = 9
        else:
            if not free_ch:
                continue
            ch = free_ch.pop(0)
        try:
            synth.program_select(ch, sfid, inst["bank"], inst["program"], bool(inst.get("drums")))
        except Exception:
            synth.program_select(ch, sfid, 128 if inst.get("drums") else 0,
                                 0 if inst.get("drums") else inst["program"], bool(inst.get("drums")))
        synth.control_change(ch, 7, int(np.clip(part.get("volume", 1.0) * 100, 0, 127)))
        synth.control_change(ch, 10, int(np.clip(64 + part.get("pan", 0.0) * 63, 0, 127)))
        for s, e, p, v in part["notes"]:
            events.append((int(s * sr), 1, ch, int(p), int(v)))
            events.append((max(int(e * sr), int(s * sr) + 1), 0, ch, int(p), 0))
    events.sort(key=lambda x: (x[0], x[1]))
    total = int((duration + 2.5) * sr)
    out = np.zeros((total, 2), dtype=np.float32)
    pos = 0
    ne = len(events)
    for i, (t, kind, ch, p, v) in enumerate(events):
        t = min(t, total)
        if t > pos:
            buf = synth.generate(t - pos)
            out[pos:t] = np.frombuffer(buf, dtype=np.float32).reshape(-1, 2)
            pos = t
        if kind:
            synth.noteon(ch, p, v)
        else:
            synth.noteoff(ch, p)
        if progress and i % 2000 == 0:
            progress(i / max(1, ne))
        if cancel is not None and i % 2000 == 0 and cancel.is_set():
            raise InterruptedError("cancelled")
    if pos < total:
        buf = synth.generate(total - pos)
        out[pos:] = np.frombuffer(buf, dtype=np.float32).reshape(-1, 2)
    if progress:
        progress(1.0)
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0:
        out *= min(0.89 / peak, 8.0)  # normalise to about -1 dBFS
    return out
