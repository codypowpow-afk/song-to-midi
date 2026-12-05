"""Standard MIDI file (type 1) writer driven by the detected tempo grid."""
import mido
import numpy as np


def _fix_overlaps(notes):
    """Same pitch on the same channel must not overlap, or note-offs cut the wrong note."""
    out = []
    last_end = {}
    for s, e, p, v in sorted(notes):
        if p in last_end and last_end[p][1] > s:
            i = last_end[p][0]
            ps, pe, pp, pv = out[i]
            out[i] = (ps, max(ps + 1, s), pp, pv)
        out.append((s, e, p, v))
        last_end[p] = (len(out) - 1, e)
    return out


def write_midi(path, parts, grid, title="Song", quantize=0, strength=1.0):
    """parts: list of dicts name, notes [(s, e, pitch, vel) seconds], instrument, volume, pan.
    quantize: 0 = off, otherwise grid subdivision per beat (4 = 16th notes)."""
    ppq = grid.ppq
    mid = mido.MidiFile(type=1, ticks_per_beat=ppq)

    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("track_name", name=title, time=0))
    ev = [(t, 0, mido.MetaMessage("set_tempo", tempo=us, time=0)) for t, us in grid.tempo_events()]
    ev += [(t, 1, mido.MetaMessage("time_signature", numerator=n, denominator=d, time=0))
           for t, n, d in grid.timesigs]
    ev.sort(key=lambda x: (x[0], x[1]))
    last = 0
    for t, _, m in ev:
        meta.append(m.copy(time=int(t - last)))
        last = t
    meta.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta)

    free_ch = [c for c in range(16) if c != 9]
    for part in parts:
        inst = part["instrument"]
        drums = bool(inst.get("drums"))
        ch = 9 if drums else (free_ch.pop(0) if free_ch else 15)
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=part["name"].capitalize(), time=0))
        if not drums:
            tr.append(mido.Message("control_change", channel=ch, control=0, value=min(127, inst["bank"]), time=0))
            tr.append(mido.Message("control_change", channel=ch, control=32, value=0, time=0))
        tr.append(mido.Message("program_change", channel=ch, program=inst["program"], time=0))
        tr.append(mido.Message("control_change", channel=ch, control=7,
                               value=int(np.clip(part.get("volume", 1.0) * 100, 0, 127)), time=0))
        tr.append(mido.Message("control_change", channel=ch, control=10,
                               value=int(np.clip(64 + part.get("pan", 0.0) * 63, 0, 127)), time=0))

        notes = part["notes"]
        if not notes:
            tr.append(mido.MetaMessage("end_of_track", time=0))
            mid.tracks.append(tr)
            continue
        s = grid.time_to_tick(np.array([n[0] for n in notes]))
        e = grid.time_to_tick(np.array([n[1] for n in notes]))
        if quantize:
            step = ppq / quantize
            qs = np.round(s / step) * step
            qe = np.round(e / step) * step
            s = np.round(s + (qs - s) * strength).astype(np.int64)
            e = np.round(e + (qe - e) * strength).astype(np.int64)
        e = np.maximum(e, s + max(1, ppq // 32))
        tick_notes = _fix_overlaps([(int(a), int(b), int(n[2]), int(np.clip(n[3], 1, 127)))
                                    for a, b, n in zip(s, e, notes)])
        msgs = []
        for a, b, p, v in tick_notes:
            msgs.append((a, 1, mido.Message("note_on", channel=ch, note=p, velocity=v)))
            msgs.append((b, 0, mido.Message("note_off", channel=ch, note=p, velocity=0)))
        msgs.sort(key=lambda x: (x[0], x[1]))
        last = 0
        for t, _, m in msgs:
            tr.append(m.copy(time=int(t - last)))
            last = t
        tr.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(tr)
    mid.save(str(path))
    return path
