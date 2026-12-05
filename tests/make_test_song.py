"""Render a multi-instrument test song with known notes (ground truth) for accuracy testing."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from songtomidi.audio_io import save_wav  # noqa: E402
from songtomidi.soundbank import render  # noqa: E402

rng = np.random.default_rng(7)
BPM = 104.0
B = 60 / BPM
T0 = 0.61  # first downbeat
BARS = 20


def t(bar, beat):
    return T0 + (bar * 4 + beat) * B


drums, bass, piano, lead, guitar = [], [], [], [], []
prog = [(57, [57, 60, 64]), (53, [53, 57, 60]), (48, [55, 60, 64]), (55, [55, 59, 62])]  # Am F C G
for bar in range(BARS):
    root, chord = prog[bar % 4]
    for e in range(8):  # 8th note hats
        drums.append((t(bar, e / 2), t(bar, e / 2) + 0.05, 42, 80 + (20 if e % 2 == 0 else 0)))
    for beat in (0, 2.5):
        drums.append((t(bar, beat), t(bar, beat) + 0.1, 36, 115))
    for beat in (1, 3):
        drums.append((t(bar, beat), t(bar, beat) + 0.1, 38, 110))
    if bar % 4 == 0:
        drums.append((t(bar, 0), t(bar, 0) + 0.5, 49, 110))
    # bass: root on 1, 2.5, octave on 3, fifth on 3.5
    for beat, off, d in ((0, 0, 1.4), (1.5, 0, 0.45), (2, 12, 0.9), (3, 7, 0.9)):
        p = root - 24 + off
        bass.append((t(bar, beat), t(bar, beat) + d * B, p, 100))
    # piano: chord stabs on 1 and 3
    if bar >= 4:
        for beat in (0, 2):
            for p in chord:
                piano.append((t(bar, beat), t(bar, beat) + 1.8 * B, p, 85))
    # guitar arpeggio (16ths -> 8ths) in bars 8+
    if bar >= 8:
        arp = chord + [chord[1] + 12]
        for k in range(8):
            p = arp[k % 4] - 12 + 12
            guitar.append((t(bar, k / 2), t(bar, k / 2) + 0.45 * B, p, 90))
    # lead melody in bars 2-17
    if 2 <= bar < 18:
        scale = [69, 71, 72, 74, 76, 77, 79, 81]
        beat = 0.0
        while beat < 4:
            d = rng.choice([0.5, 1.0, 1.0, 1.5])
            d = min(d, 4 - beat)
            p = int(rng.choice(scale))
            lead.append((t(bar, beat), t(bar, beat) + d * B * 0.95, p, 95))
            beat += d

parts = {
    "drums": dict(notes=drums, instrument=dict(bank=128, program=0, drums=True)),
    "bass": dict(notes=bass, instrument=dict(bank=0, program=33, drums=False)),
    "piano": dict(notes=piano, instrument=dict(bank=0, program=0, drums=False)),
    "guitar": dict(notes=guitar, instrument=dict(bank=0, program=25, drums=False)),
    "lead": dict(notes=lead, instrument=dict(bank=0, program=73, drums=False)),
}
dur = t(BARS, 0) + 1.0
audio = render([dict(notes=v["notes"], instrument=v["instrument"], volume=1.0, pan=0.0) for v in parts.values()], dur)
audio = audio / np.max(np.abs(audio)) * 0.9
out = Path(sys.argv[1] if len(sys.argv) > 1 else "test_song")
out.mkdir(exist_ok=True)
save_wav(out / "test_song.wav", audio.T)
json.dump(dict(bpm=BPM, first_downbeat=T0, parts={k: v["notes"] for k, v in parts.items()}),
          open(out / "truth.json", "w"))
print("wrote", out / "test_song.wav", f"{dur:.1f}s")
