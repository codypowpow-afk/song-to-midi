"""Pitched-stem transcription (vocals, bass, guitar, piano, other).

1. Basic Pitch (Spotify's polyphonic note model, ONNX) is run several times on time-shifted
   copies of the stem; the note / onset / pitch posteriors are averaged (test-time augmentation),
   which removes window-boundary glitches and stabilises weak notes.
2. Many candidate transcriptions are decoded from those posteriors with different thresholds /
   minimum note lengths / mono-vs-poly handling.
3. Each candidate is re-synthesised in the constant-Q domain and compared with the real stem
   (analysis-by-synthesis). The best-matching candidate wins.
4. Note onsets are moved to the precise acoustic attack (~1.5 ms resolution) for tight timing.
"""
import itertools

import numpy as np

from .audio_io import resample

BP_SR = 22050
FFT_HOP = 256
FPS = BP_SR / FFT_HOP  # 86.13 frames / second
MIDI_LO = 21  # basic pitch range A0..C8 (88 keys)

# per-stem settings: pitch range, monophonic?, decay model for synthesis scoring
PROFILES = {
    "vocals": dict(fmin=70, fmax=1400, mono=True, decay=None, min_lens=(9, 14)),
    "bass": dict(fmin=27, fmax=450, mono=True, decay=1.2, min_lens=(7, 11)),
    "guitar": dict(fmin=70, fmax=1600, mono=False, decay=0.9, min_lens=(5, 9)),
    "piano": dict(fmin=27, fmax=4200, mono=False, decay=0.8, min_lens=(5, 9)),
    "other": dict(fmin=40, fmax=3000, mono=False, decay=None, min_lens=(7, 11)),
}

_bp_model = None


def _get_bp_model():
    global _bp_model
    if _bp_model is None:
        from basic_pitch import FilenameSuffix, build_icassp_2022_model_path
        from basic_pitch.inference import Model
        _bp_model = Model(build_icassp_2022_model_path(FilenameSuffix.onnx))
    return _bp_model


def _infer_once(model, audio):
    from basic_pitch.constants import AUDIO_N_SAMPLES
    from basic_pitch.inference import unwrap_output, window_audio_file

    n_olap = 30
    overlap_len = n_olap * FFT_HOP
    hop_size = AUDIO_N_SAMPLES - overlap_len
    a = np.concatenate([np.zeros(overlap_len // 2, dtype=np.float32), audio.astype(np.float32)])
    wins = [w for w, _ in window_audio_file(a, hop_size)]
    outs = {"note": [], "onset": [], "contour": []}
    batch = 8
    for i in range(0, len(wins), batch):
        x = np.stack(wins[i: i + batch]).astype(np.float32)
        for k, v in model.predict(x).items():
            outs[k].append(v)
    return {k: unwrap_output(np.concatenate(v), len(audio), n_olap) for k, v in outs.items()}


def posteriors(stem_mono_22k, n_runs=3, progress=None, cancel=None):
    """Average Basic Pitch posteriors over `n_runs` time-shifted inferences."""
    from basic_pitch.constants import AUDIO_N_SAMPLES

    model = _get_bp_model()
    win_frames = (AUDIO_N_SAMPLES // FFT_HOP) - 30
    offsets = [int(round(k * win_frames / n_runs)) for k in range(n_runs)]
    acc = None
    n_frames = None
    for i, off in enumerate(offsets):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("cancelled")
        audio = np.concatenate([np.zeros(off * FFT_HOP, dtype=np.float32), stem_mono_22k])
        out = _infer_once(model, audio)
        out = {k: v[off:] for k, v in out.items()}
        if acc is None:
            n_frames = min(v.shape[0] for v in out.values())
            acc = {k: v[:n_frames].astype(np.float64) for k, v in out.items()}
        else:
            for k in acc:
                m = min(n_frames, out[k].shape[0])
                acc[k][:m] += out[k][:m]
        if progress:
            progress((i + 1) / n_runs)
    return {k: (v / n_runs).astype(np.float32) for k, v in acc.items()}


def _decode(post, onset_t, frame_t, min_len, fmin, fmax, melodia):
    from basic_pitch.note_creation import model_output_to_notes

    _, events = model_output_to_notes(post, onset_thresh=onset_t, frame_thresh=frame_t,
                                      infer_onsets=True, min_note_len=min_len, min_freq=fmin,
                                      max_freq=fmax, include_pitch_bends=False,
                                      multiple_pitch_bends=False, melodia_trick=melodia)
    notes = [(float(s), float(e), int(p), float(a)) for s, e, p, a, *_ in events]
    notes.sort()
    return notes


def make_monophonic(notes, prefer_low=False):
    """One note at a time. Notes starting together (within 40 ms) form a cluster; for bass the
    lowest reasonably loud note wins (higher ones are usually harmonics), otherwise the loudest.
    A new note truncates the previous one."""
    if not notes:
        return notes
    notes = sorted(notes)
    clusters, cur = [], [notes[0]]
    for n in notes[1:]:
        if n[0] - cur[0][0] < 0.04:
            cur.append(n)
        else:
            clusters.append(cur)
            cur = [n]
    clusters.append(cur)
    out = []
    for c in clusters:
        amax = max(n[3] for n in c)
        if prefer_low:
            pick = min((n for n in c if n[3] >= 0.45 * amax), key=lambda n: n[2])
        else:
            pick = max(c, key=lambda n: n[3])
        s, e, p, a = pick
        if out:
            ps, pe, pp, pa = out[-1]
            if s < pe:
                # a quiet note inside a loud sustained one is most likely a harmonic artefact
                if a < 0.5 * pa and e <= pe + 0.03 and (p - pp) % 12 in (0, 7):
                    continue
                out[-1] = (ps, s, pp, pa)
        out.append((s, e, p, a))
    return [n for n in out if n[1] - n[0] > 0.03]


def mono_pitch_correct(notes, y22, kind, log=print):
    """Second, independent pitch analysis for monophonic lines (bass, lead vocal) with pYIN.

    - fixes octave / fifth errors of the note model using pYIN's median f0 over each note
    - splits notes where the stem has a clear re-attack (repeated notes)
    - adds notes pYIN hears confidently that the note model missed
    """
    import librosa
    fmin, fmax = (30.0, 420.0) if kind == "bass" else (70.0, 1200.0)
    fl = 4096 if kind == "bass" else 2048
    f0, _, vprob = librosa.pyin(y22, fmin=fmin, fmax=fmax, sr=BP_SR, frame_length=fl,
                                hop_length=FFT_HOP, center=True)
    midi = librosa.hz_to_midi(np.where(np.isnan(f0), 1.0, f0))
    voiced = (~np.isnan(f0)) & (vprob > 0.5)
    n = len(midi)
    fps = FPS

    # re-attacks inside notes
    env = librosa.onset.onset_strength(y=y22, sr=BP_SR, hop_length=FFT_HOP)
    pk = librosa.util.peak_pick(env, pre_max=3, post_max=3, pre_avg=10, post_avg=10,
                                delta=0.25 * env.max(), wait=6)
    pk_t = librosa.frames_to_time(pk, sr=BP_SR, hop_length=FFT_HOP)
    split = []
    n_split = 0
    for s, e, p, a in notes:
        inner = [t for t in pk_t if s + 0.08 < t < e - 0.06]
        bounds = [s] + inner + [e]
        n_split += len(inner)
        for x, y in zip(bounds[:-1], bounds[1:]):
            split.append((x, y, p, a))

    out, changed = [], 0
    for s, e, p, a in split:
        i0 = int((s + 0.2 * (e - s)) * fps)
        i1 = max(i0 + 1, int((e - 0.15 * (e - s)) * fps))
        i1 = min(i1, n)
        if i0 < n:
            seg, ok = midi[i0:i1], voiced[i0:i1]
            if ok.size and ok.mean() >= 0.5:
                m = float(np.median(seg[ok]))
                q = int(round(m))
                conf = float(vprob[i0:i1][ok].mean())
                if q != p and abs(m - q) < 0.4 and conf > 0.6:
                    p = q
                    changed += 1
        out.append((s, e, p, a))

    # confident voiced stretches that no note covers
    covered = np.zeros(n, bool)
    for s, e, _, _ in out:
        covered[int(s * fps):int(e * fps) + 1] = True
    amps = np.median([x[3] for x in out]) if out else 0.5
    added = []
    i = 0
    while i < n:
        if voiced[i] and not covered[i] and vprob[i] > 0.7:
            j = i
            while j + 1 < n and voiced[j + 1] and not covered[j + 1] and abs(midi[j + 1] - midi[i]) < 0.7:
                j += 1
            if (j - i + 1) / fps >= 0.12:
                q = int(round(np.median(midi[i:j + 1])))
                added.append((i / fps, (j + 1) / fps, q, float(amps) * 0.8))
            i = j + 1
        else:
            i += 1
    out = sorted(out + added)
    log(f"  {kind}: pYIN cross-check corrected {changed} pitches, split {n_split} re-attacks, "
        f"added {len(added)} missed notes")
    return out


def remove_ghosts(notes, ratio=0.5):
    """Drop notes an octave/twelfth above a simultaneous, louder note (overtone ghosts)."""
    out = []
    for n in notes:
        s, e, p, a = n
        ghost = False
        for m in notes:
            if m is n:
                continue
            if (p - m[2]) in (12, 19, 24) and abs(m[0] - s) < 0.05 and m[3] > a / ratio * 0.5 \
                    and a < m[3] * ratio + 1e-9 and m[1] >= e - 0.1:
                ghost = True
                break
        if not ghost:
            out.append(n)
    return out


def merge_fragments(notes, gap=0.025):
    """Join same-pitch notes separated by tiny dropouts."""
    by_pitch = {}
    for n in notes:
        by_pitch.setdefault(n[2], []).append(n)
    out = []
    for p, ns in by_pitch.items():
        ns.sort()
        cur = list(ns[0])
        for s, e, _, a in ns[1:]:
            if s - cur[1] <= gap:
                cur[1] = max(cur[1], e)
                cur[3] = max(cur[3], a)
            else:
                out.append(tuple(cur))
                cur = [s, e, p, a]
        out.append(tuple(cur))
    out.sort()
    return out


# ------------------------------------------------------------------ analysis by synthesis
class Scorer:
    """Re-synthesises a note list in the constant-Q domain and measures how much of the real
    stem's spectrum it explains (least-squares fit, linear magnitude, -30 dB noise floor).

    Validated on rendered songs with known notes: this score correlates 0.8-0.99 with true
    note accuracy, so picking the best-scoring decode picks (near) the most accurate one."""

    FLOOR_DB = -30.0

    def __init__(self, stem_mono_22k, decay=None, hop=FFT_HOP):
        import librosa
        C = np.abs(librosa.cqt(stem_mono_22k, sr=BP_SR, hop_length=hop, fmin=librosa.midi_to_hz(MIDI_LO),
                               n_bins=88 * 3, bins_per_octave=36))
        C = C.reshape(88, 3, -1).max(axis=1)  # 88 semitone bins
        self.ref = C / (np.percentile(C, 99.5) + 1e-9)
        self.S = np.maximum(self.ref - 10 ** (self.FLOOR_DB / 20), 0)
        self.S2 = float((self.S ** 2).sum()) + 1e-9
        self.n = self.S.shape[1]
        self.decay = decay
        self.hop = hop
        self.harm = np.array([1.0, 0.55, 0.35, 0.25, 0.18, 0.13, 0.1, 0.08])
        self.offsets = np.round(12 * np.log2(np.arange(1, 9))).astype(int)

    def synth(self, notes):
        P = np.zeros_like(self.S)
        fps = BP_SR / self.hop
        for s, e, p, a in notes:
            i0, i1 = int(s * fps), max(int(s * fps) + 1, int(e * fps))
            i1 = min(i1, self.n)
            if i0 >= self.n:
                continue
            L = i1 - i0
            t = np.arange(L) / fps
            env = np.exp(-t / self.decay) * 0.8 + 0.2 if self.decay else np.ones(L)
            amp = 0.2 + a
            for h, off in enumerate(self.offsets):
                b = p - MIDI_LO + off
                if 0 <= b < 88:
                    P[b, i0:i1] += amp * self.harm[h] * env
        return P

    def score(self, notes):
        P = self.synth(notes)
        pp = float((P * P).sum())
        if pp <= 0:
            return 0.0
        g = float((self.S * P).sum()) / pp
        return float(1 - ((self.S - g * P) ** 2).sum() / self.S2)


def amplitudes_to_velocity(notes):
    if not notes:
        return []
    a = np.array([n[3] for n in notes])
    lo, hi = np.percentile(a, 5), np.percentile(a, 98)
    v = 45 + 77 * np.clip((a - lo) / (hi - lo + 1e-9), 0, 1) ** 0.8
    return [(n[0], n[1], n[2], int(round(x))) for n, x in zip(notes, v)]


def transcribe(stem, sr, kind, quality="high", progress=None, log=print, cancel=None):
    """stem: (2, n) or (n,) array at `sr`. Returns (notes[(start, end, pitch, velocity)], report)."""
    prof = PROFILES.get(kind, PROFILES["other"])
    mono = stem.mean(0) if stem.ndim == 2 else stem
    y22 = resample(mono, sr, BP_SR)
    peak = np.max(np.abs(y22)) + 1e-9
    y22 = (y22 / peak * 0.9).astype(np.float32)  # level-normalise the stem for the model

    n_runs = {"standard": 1, "high": 3, "maximum": 5}[quality]
    post = posteriors(y22, n_runs, (lambda f: progress(0.6 * f)) if progress else None, cancel)
    log(f"  {kind}: averaged pitch posteriors over {n_runs} shifted run(s)")

    scorer = Scorer(y22, prof["decay"])
    onset_ts = [0.3, 0.4, 0.5, 0.6, 0.7] if quality != "standard" else [0.4, 0.55, 0.7]
    frame_ts = [0.2, 0.3, 0.4, 0.5] if quality != "standard" else [0.3, 0.45]
    melodias = [True, False] if quality == "maximum" else [True]
    grid = list(itertools.product(onset_ts, frame_ts, prof["min_lens"], melodias))
    best = None
    tried = 0
    for i, (ot, ft, ml, mel) in enumerate(grid):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("cancelled")
        base = merge_fragments(_decode(post, ot, ft, ml, prof["fmin"], prof["fmax"], mel))
        if prof["mono"]:
            # bass & lead vocals are monophonic lines: never allow chords there
            variants = [("mono", make_monophonic(base, prefer_low=(kind == "bass")))]
        else:
            variants = [("poly", base), ("poly-deghost", remove_ghosts(base))]
        for vname, notes in variants:
            sc = scorer.score(notes)
            tried += 1
            if best is None or sc > best[0]:
                best = (sc, notes, dict(onset=ot, frame=ft, min_len=ml, melodia=mel, variant=vname))
        if progress:
            progress(0.6 + 0.35 * (i + 1) / len(grid))
    sc, notes, params = best
    first = merge_fragments(_decode(post, 0.5, 0.3, prof["min_lens"][0], prof["fmin"], prof["fmax"], True))
    first = scorer.score(make_monophonic(first, kind == "bass") if prof["mono"] else first)
    log(f"  {kind}: tried {tried} decodings, best match {sc:.4f} (default would be {first:.4f}) "
        f"with {params}")

    if prof["mono"] and notes:
        corrected = mono_pitch_correct(notes, y22, kind, log)
        sc2 = scorer.score(corrected)
        if sc2 >= sc - 0.002:
            notes = corrected
            log(f"  {kind}: pYIN pass kept (match {sc2:.4f} vs {sc:.4f})")
        else:
            log(f"  {kind}: pYIN pass discarded - it matched the audio worse ({sc2:.4f} vs {sc:.4f})")
    notes = sorted(notes)
    from .onsets import refine
    starts, n_clear = refine([n[0] for n in notes], mono, sr)
    shifts = starts - np.array([n[0] for n in notes]) if notes else np.zeros(0)
    notes = [(float(s2), float(max(e, s2 + 0.03)), p, a) for s2, (s, e, p, a) in zip(starts, notes)]
    if notes:
        log(f"  {kind}: refined {n_clear}/{len(notes)} attacks to ~1.5 ms "
            f"(median shift {np.median(shifts) * 1000:+.1f} ms)")
    notes = amplitudes_to_velocity(notes)
    if progress:
        progress(1.0)
    import librosa
    cqt_abs = np.abs(librosa.cqt(resample(mono, sr, BP_SR), sr=BP_SR, hop_length=FFT_HOP,
                                 fmin=librosa.midi_to_hz(MIDI_LO), n_bins=88 * 3, bins_per_octave=36))
    cqt_abs = cqt_abs.reshape(88, 3, -1).max(axis=1).astype(np.float32)
    return notes, dict(score=sc, default_score=first, params=params, candidates=tried, runs=n_runs,
                       _cqt=cqt_abs)


def remove_cross_stem_leakage(parts_notes, cqts, threshold=0.2, log=print):
    """A note whose pitch is much louder in another stem at the same moment is bleed-through
    from that stem (separation is never perfect) -> drop it.

    parts_notes: {stem: [(s, e, p, v)]}, cqts: {stem: (88, T) absolute CQT magnitudes}."""
    fps = FPS
    out = {}
    for name, notes in parts_notes.items():
        kept = []
        dropped = 0
        own = cqts[name]
        for s, e, p, v in notes:
            b = p - MIDI_LO
            if not 0 <= b < 88:
                kept.append((s, e, p, v))
                continue
            i0 = int(s * fps)
            i1 = max(i0 + 2, int(min(e, s + 0.4) * fps))
            eo = own[b, i0:i1].mean() if i0 < own.shape[1] else 0.0
            emax = 0.0
            for other, C in cqts.items():
                if other == name or i0 >= C.shape[1]:
                    continue
                emax = max(emax, C[b, i0:i1].mean())
            if emax > 0 and eo < threshold * emax:
                dropped += 1
                continue
            kept.append((s, e, p, v))
        if dropped:
            log(f"  {name}: removed {dropped} notes that were bleed-through from other stems")
        out[name] = kept
    return out
