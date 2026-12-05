"""Tempo, beat, downbeat and meter analysis, and the MIDI tempo grid built from it.

The grid maps audio time (seconds) to MIDI ticks so that every detected beat lands exactly
on a MIDI beat and every downbeat on a bar line, while note timing stays sample-accurate.
"""
import numpy as np

PPQ = 960


class TempoGrid:
    def __init__(self, knots_t, knots_tick, timesigs, ppq=PPQ, mode="constant", bpm=120.0, meter=4):
        self.knots_t = np.asarray(knots_t, dtype=float)
        self.knots_tick = np.asarray(knots_tick, dtype=float)
        self.timesigs = [tuple(x) for x in timesigs]  # (tick, num, den)
        self.ppq = ppq
        self.mode = mode
        self.bpm = float(bpm)
        self.meter = int(meter)

    # --- conversions -------------------------------------------------------------------
    def _extrap(self, t, xp, fp):
        t = np.asarray(t, dtype=float)
        out = np.interp(t, xp, fp)
        if len(xp) >= 2:
            slope = (fp[-1] - fp[-2]) / max(1e-9, xp[-1] - xp[-2])
            hi = t > xp[-1]
            out = np.where(hi, fp[-1] + (t - xp[-1]) * slope, out)
        return out

    def time_to_tick(self, t):
        return np.round(self._extrap(t, self.knots_t, self.knots_tick)).astype(np.int64)

    def tick_to_time(self, tick):
        return self._extrap(tick, self.knots_tick, self.knots_t)

    def tempo_events(self):
        """[(tick, microseconds_per_quarter)] with redundant events removed."""
        ev = []
        last = None
        for i in range(len(self.knots_t) - 1):
            dt = self.knots_t[i + 1] - self.knots_t[i]
            dtick = self.knots_tick[i + 1] - self.knots_tick[i]
            if dtick <= 0 or dt <= 0:
                continue
            us = int(round(dt / (dtick / self.ppq) * 1e6))
            us = int(np.clip(us, 100000, 4000000))  # 15..600 bpm
            if last is None or abs(us - last) > 50:
                ev.append((int(self.knots_tick[i]), us))
                last = us
        if not ev:
            ev = [(0, int(round(60e6 / self.bpm)))]
        if ev[0][0] != 0:
            ev.insert(0, (0, ev[0][1]))
        return ev

    def grid_times(self, subdivision=4, end_time=None):
        """Times of every 1/subdivision beat, for quantizing."""
        end_tick = self.knots_tick[-1] if end_time is None else float(self.time_to_tick(end_time)) + self.ppq
        step = self.ppq / subdivision
        ticks = np.arange(0, end_tick + step, step)
        return self.tick_to_time(ticks)

    def to_dict(self):
        return dict(knots_t=self.knots_t.tolist(), knots_tick=self.knots_tick.tolist(),
                    timesigs=[list(x) for x in self.timesigs], ppq=self.ppq, mode=self.mode,
                    bpm=self.bpm, meter=self.meter)

    @classmethod
    def from_dict(cls, d):
        return cls(d["knots_t"], d["knots_tick"], d["timesigs"], d.get("ppq", PPQ),
                   d.get("mode", "constant"), d.get("bpm", 120.0), d.get("meter", 4))


def _onset_env(y, sr, hop, fmax=None):
    import librosa
    S = librosa.feature.melspectrogram(y=y, sr=sr, hop_length=hop, n_fft=2048, n_mels=128,
                                       fmax=fmax or sr / 2)
    return librosa.onset.onset_strength(S=librosa.power_to_db(S), sr=sr, hop_length=hop)


def analyze(mix_mono, sr, drums_mono=None, bass_mono=None, duration=None, tempo_mode="auto", log=print,
            bpm_hint=None):
    """Returns (TempoGrid, info dict)."""
    import librosa
    from scipy.signal import savgol_filter

    hop = 256
    duration = duration or len(mix_mono) / sr
    env = _onset_env(mix_mono, sr, hop)
    env = env / (env.max() + 1e-9)
    if drums_mono is not None:
        d = _onset_env(drums_mono, sr, hop)
        n = min(len(env), len(d))
        env = env[:n] + 1.5 * d[:n] / (d.max() + 1e-9)

    tempo, beats = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=hop,
                                           tightness=400 if bpm_hint else 100, units="time",
                                           bpm=bpm_hint)
    if bpm_hint:
        log(f"Rhythm: using the {bpm_hint:g} BPM stated in the file name")
    beats = np.asarray(beats, dtype=float)
    tempo = float(np.atleast_1d(tempo)[0])
    if len(beats) < 8:
        log("Rhythm: too few beats detected; using a fixed 120 BPM grid.")
        return _fixed_grid(120.0, 0.0, 4, duration), dict(bpm=120.0, meter=4, beats=[], stable=True)

    # Octave correction toward the 70-180 BPM range.
    period = np.median(np.diff(beats))
    bpm = 60.0 / period
    frames = librosa.time_to_frames(beats, sr=sr, hop_length=hop)
    frames = np.clip(frames, 0, len(env) - 1)
    if bpm_hint:
        pass
    elif bpm > 180:
        a, b = env[frames[0::2]].sum(), env[frames[1::2]].sum()
        beats = beats[0::2] if a >= b else beats[1::2]
    elif bpm < 70:
        mids = (beats[:-1] + beats[1:]) / 2
        beats = np.sort(np.concatenate([beats, mids]))

    # Sample-accurate beat positions (beat trackers are ~10-25 ms late).
    from .onsets import refine
    src = drums_mono if drums_mono is not None else mix_mono
    beats, _ = refine(beats, src, sr, before=0.04, after=0.03,
                      walk=None if drums_mono is not None else 2.0)
    beats = np.sort(beats)

    # Downbeat & meter. Cues: kick drum accents, bass note onsets and harmonic (chord) changes,
    # which overwhelmingly happen on the first beat of a bar.
    bf = np.clip(librosa.time_to_frames(beats, sr=sr, hop_length=hop), 0, None)

    def at_beats(env):
        env = env / (env.max() + 1e-9)
        # onset envelopes peak a few frames after the true attack -> look slightly ahead
        return np.array([env[max(0, f - 2):f + 7].max() if f < len(env) else 0.0 for f in bf])

    acc = np.zeros(len(beats))
    if drums_mono is not None:
        acc += 1.0 * at_beats(_onset_env(drums_mono, sr, hop, fmax=120))
    if bass_mono is not None:
        acc += 0.6 * at_beats(_onset_env(bass_mono, sr, hop, fmax=400))
    if drums_mono is None and bass_mono is None:
        acc += 1.0 * at_beats(_onset_env(mix_mono, sr, hop, fmax=200))
    chroma = librosa.feature.chroma_cqt(y=mix_mono, sr=sr, hop_length=hop * 2)
    cb = np.clip(librosa.time_to_frames(beats, sr=sr, hop_length=hop * 2), 0, chroma.shape[1] - 1)
    nov = np.zeros(len(beats))
    for i in range(1, len(beats) - 1):
        a = chroma[:, cb[i - 1]:cb[i]].mean(1)
        b = chroma[:, cb[i]:cb[i + 1]].mean(1)
        nov[i] = 1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
    acc += 1.2 * nov / (nov.max() + 1e-9)

    best = None
    for meter in (4, 3):
        for phase in range(meter):
            on = acc[phase::meter]
            off = np.delete(acc, np.arange(phase, len(acc), meter))
            score = (on.mean() - off.mean()) / (acc.std() + 1e-9)
            if meter == 3:
                # require clear evidence (and enough bars) before choosing 3/4
                score = score / 1.5 if len(acc) >= 24 else -1e9
            if best is None or score > best[0]:
                best = (score, meter, phase)
    _, meter, phase = best
    beats = beats[phase:]

    intervals = np.diff(beats)
    cv = float(np.std(intervals) / np.mean(intervals))
    stable = cv < 0.035
    mode = tempo_mode
    if mode == "auto":
        mode = "constant" if (stable or bpm_hint) else "follow"

    if mode == "constant":
        k = np.arange(len(beats))
        p, t0 = np.polyfit(k, beats, 1)
        # keep the first downbeat on/after time 0
        while t0 - p * meter >= 0:
            t0 -= p * meter
        bpm = 60.0 / p
        grid = _fixed_grid(bpm, t0, meter, duration)
    else:
        sm = savgol_filter(beats, min(9, len(beats) - (1 - len(beats) % 2)), 2) if len(beats) >= 9 else beats
        sm = np.maximum.accumulate(sm)
        bpm = 60.0 / np.median(np.diff(sm))
        grid = _beat_grid(sm, meter, duration)

    first_db = float(grid.tick_to_time(grid.timesigs[-1][0]))
    log(f"Rhythm: {bpm:.2f} BPM, {meter}/4, first downbeat at {first_db:.3f}s, "
        f"tempo {'steady' if stable else 'variable'} -> {mode} tempo map")
    info = dict(bpm=float(bpm), meter=int(meter), first_downbeat=first_db, beats=beats.tolist(), stable=bool(stable),
                tempo_cv=cv, mode=mode)
    return grid, info


def _pickup(t0, period, meter):
    """Ticks/time signatures for the stretch before the first downbeat."""
    if t0 <= 0.02:
        return 0, []
    nb = max(1, int(round(t0 / period)))
    r = nb % meter
    sigs = []
    if r:
        sigs.append((0, r, 4))
    return nb, sigs


def _fixed_grid(bpm, t0, meter, duration):
    period = 60.0 / bpm
    nb, sigs = _pickup(t0, period, meter)
    knots_t = [0.0]
    knots_tick = [0]
    if nb:
        knots_t.append(t0)
        knots_tick.append(nb * PPQ)
    n_more = int(np.ceil(max(0.0, duration - t0) / period)) + 2
    knots_t.append(t0 + n_more * period if t0 > 0.02 else n_more * period)
    knots_tick.append((nb + n_more) * PPQ)
    sigs.append((nb * PPQ, meter, 4))
    if sigs[0][0] != 0:
        sigs.insert(0, (0, meter, 4))
    return TempoGrid(knots_t, knots_tick, _dedupe_sigs(sigs), PPQ, "constant", bpm, meter)


def _beat_grid(beats, meter, duration):
    period0 = float(beats[1] - beats[0])
    t0 = float(beats[0])
    nb, sigs = _pickup(t0, period0, meter)
    knots_t = [0.0] if nb else []
    knots_tick = [0] if nb else []
    for i, b in enumerate(beats):
        knots_t.append(float(b))
        knots_tick.append((nb + i) * PPQ)
    # extend to the end of the song at the final tempo
    last_p = float(np.median(np.diff(beats[-8:]))) if len(beats) > 2 else period0
    while knots_t[-1] < duration + last_p:
        knots_t.append(knots_t[-1] + last_p)
        knots_tick.append(knots_tick[-1] + PPQ)
    if knots_t[0] > 0:
        knots_t.insert(0, 0.0)
        knots_tick.insert(0, 0)
    sigs.append((nb * PPQ, meter, 4))
    if sigs[0][0] != 0:
        sigs.insert(0, (0, meter, 4))
    return TempoGrid(knots_t, knots_tick, _dedupe_sigs(sigs), PPQ, "follow", 60.0 / last_p, meter)


def _dedupe_sigs(sigs):
    out = []
    for s in sorted(sigs):
        if out and out[-1][0] == s[0]:
            out[-1] = s
        elif out and out[-1][1:] == s[1:]:
            continue
        else:
            out.append(s)
    return out
