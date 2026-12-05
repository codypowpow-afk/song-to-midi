"""Drum-stem transcription to General MIDI percussion.

Onset candidates are found on the drum stem at ~2.9 ms resolution. Each hit is classified from
how much energy it adds in characteristic bands (kick sub-bass, snare body + snare wires, hi-hat /
cymbal air) and how long the high band rings (closed hat / open hat / crash).

The detector is run at several sensitivity levels; every result is turned back into band
envelopes (analysis-by-synthesis, non-negative least-squares fit) and the setting that explains
the real drum stem best is kept.
"""
import numpy as np

KICK, SNARE, CHAT, OHAT, CRASH, TOM_LO, TOM_HI = 36, 38, 42, 46, 49, 45, 48
NAMES = {KICK: "kick", SNARE: "snare", CHAT: "closed hat", OHAT: "open hat", CRASH: "crash",
         TOM_LO: "low tom", TOM_HI: "high tom"}

BANDS = {
    "kick": (35, 110),
    "tom": (110, 300),
    "sbody": (150, 350),
    "snoise": (1500, 5000),
    "hat": (7000, 16000),
}
HOP = 128
DECAY = {KICK: 0.12, SNARE: 0.12, CHAT: 0.05, OHAT: 0.3, CRASH: 1.0, TOM_LO: 0.25, TOM_HI: 0.2}


def _band_env(y, sr):
    import librosa
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=HOP)) ** 2
    f = librosa.fft_frequencies(sr=sr, n_fft=2048)
    env = {}
    for name, (lo, hi) in BANDS.items():
        idx = (f >= lo) & (f < hi)
        env[name] = S[idx].sum(0) + 1e-10
    return env


def _detect(y, sr, env_db, flux, sens):
    import librosa
    fps = sr / HOP
    thr = np.median(flux) + (0.5 + 2.5 * (1 - sens)) * np.std(flux) * 0.6
    peaks = librosa.util.peak_pick(flux, pre_max=4, post_max=4, pre_avg=40, post_avg=10,
                                   delta=thr - np.median(flux), wait=int(0.025 * fps))
    n = len(flux)
    ref = {k: np.percentile(v, 99.5) for k, v in env_db.items()}
    hits = []
    snare_top = []
    sfac =1.0 + 1.2 * (1 - sens)  # threshold scale: lower sensitivity -> stricter
    for p in peaks:
        a, b = max(0, p - 10), max(1, p - 2)
        c, d = p, min(n, p + 8)
        rise = {k: v[c:d].max() - v[a:b].mean() for k, v in env_db.items()}
        lvl = {k: v[c:d].max() - ref[k] for k, v in env_db.items()}
        t = p / fps
        found = []
        if rise["kick"] > 6 * sfac and lvl["kick"] > -24:
            found.append((KICK, lvl["kick"]))
        snare = rise["snoise"] > 7 * sfac and lvl["snoise"] > -22 and (
            rise["sbody"] > 3 or lvl["snoise"] > -12)
        if snare and found and rise["snoise"] < rise["kick"] - 8:
            snare = False  # it's just the beater click of the kick
        if snare:
            found.append((SNARE, lvl["snoise"]))
        hat = rise["hat"] > 6 * sfac and lvl["hat"] > -28
        if hat and snare:
            # decide later, relative to how bright this kit's snare normally is
            snare_top.append((len(hits) + len(found), t, lvl["hat"] - lvl["snoise"], c))
            hat = False
        if hat:
            # ring time of the top band: closed hat / open hat / crash
            seg = env_db["hat"][c: min(n, c + int(1.5 * fps))]
            pk = seg.max()
            below = np.nonzero(seg < pk - 12)[0]
            ring = (below[0] if len(below) else len(seg)) / fps
            if ring > 0.45 and lvl["hat"] > -10:
                found.append((CRASH, lvl["hat"]))
            elif ring > 0.13:
                found.append((OHAT, lvl["hat"]))
            else:
                found.append((CHAT, lvl["hat"]))
        if not found and rise["tom"] > 8 * sfac and lvl["tom"] > -18:
            # tonal mid-low hit without kick sub-bass or snare wires -> tom
            found.append((TOM_LO if env_db["kick"][c:d].max() - ref["kick"] > -30 else TOM_HI, lvl["tom"]))
        for note, l in found:
            hits.append((t, note, l))
    # a snare hit with far more top end than this kit's typical snare also has a hat on it
    # ...or the surrounding hi-hat pattern runs straight through it (hat on every 8th/16th).
    hat_hits = sorted((h[0], h[2]) for h in hits if h[1] == CHAT)
    ht = np.array([h[0] for h in hat_hits])
    typical = np.median([x[2] for x in snare_top]) if len(snare_top) >= 4 else None
    for _, t, d, c in snare_top:
        add = typical is not None and d > typical + 4
        if not add and len(ht) >= 2:
            j = np.searchsorted(ht, t)
            if 0 < j < len(ht):
                a_, b_ = t - ht[j - 1], ht[j] - t
                if 0.04 < a_ < 0.6 and abs(a_ - b_) < 0.15 * (a_ + b_):
                    add = True
        if add:
            lv = env_db["hat"][c:c + 8].max() - ref["hat"]
            hits.append((t, CHAT, lv - 3))
    hits.sort()
    return hits


def _score(hits, env_lin, fps, n):
    """How well do the detected hits explain the band envelopes? (R^2 of an NNLS fit)."""
    from scipy.optimize import nnls
    ds = 4
    m = n // ds
    if m < 10:
        return -1.0
    notes = sorted(set(h[1] for h in hits))
    A = [np.ones(m)]
    for note in notes:
        imp = np.zeros(m)
        for t, nn, l in hits:
            if nn == note:
                i = int(t * fps / ds)
                if i < m:
                    imp[i] += 10 ** (l / 20)
        k = np.exp(-np.arange(int(3 * DECAY[note] * fps / ds) + 1) / (DECAY[note] * fps / ds))
        A.append(np.convolve(imp, k)[:m])
    A = np.stack(A, 1)
    r2 = []
    for name, e in env_lin.items():
        target = np.sqrt(e[: m * ds].reshape(m, ds).mean(1))
        target = target / (target.max() + 1e-12)
        w, res = nnls(A, target)
        sst = ((target - target.mean()) ** 2).sum() + 1e-12
        r2.append(1 - res ** 2 / sst)
    return float(np.mean(r2)) - 0.02 * len(hits) / max(1, m) * 100


def transcribe(stem, sr, quality="high", progress=None, log=print, cancel=None):
    import librosa
    y = stem.mean(0) if stem.ndim == 2 else stem
    y = y / (np.max(np.abs(y)) + 1e-9)
    env_lin = _band_env(y, sr)
    env_db = {k: 10 * np.log10(v) for k, v in env_lin.items()}
    flux = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP, n_fft=1024, lag=1, max_size=3)
    fps = sr / HOP
    n = len(flux)

    levels = {"standard": [0.4, 0.55, 0.7], "high": [0.25, 0.4, 0.5, 0.6, 0.7, 0.85],
              "maximum": list(np.linspace(0.15, 0.95, 11))}[quality]
    best = None
    for i, s in enumerate(levels):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("cancelled")
        hits = _detect(y, sr, env_db, flux, s)
        sc = _score(hits, env_lin, fps, n)
        if best is None or sc > best[0]:
            best = (sc, hits, s)
        if progress:
            progress((i + 1) / len(levels))
    sc, hits, s = best
    log(f"  drums: tried {len(levels)} sensitivity passes, best fit {sc:.4f} at sensitivity {s:.2f}")
    from .onsets import refine
    if hits:
        times, n_clear = refine([h[0] for h in hits], y, sr, before=0.02, after=0.02, walk=None)
        hits = [(float(t2), n, l) for t2, (t, n, l) in zip(times, hits)]
        log(f"  drums: refined {n_clear}/{len(hits)} hits to ~1.5 ms attack positions")

    # velocities per instrument from relative peak level
    notes = []
    for note in set(h[1] for h in hits):
        hs = [h for h in hits if h[1] == note]
        lv = np.array([h[2] for h in hs])
        hi = np.percentile(lv, 97)
        for (t, nn, l) in hs:
            v = int(np.clip(118 + 2.2 * (l - hi), 30, 127))
            dur = 0.1 if nn not in (CRASH, OHAT) else 0.3
            notes.append((float(t), float(t) + dur, nn, v))
    notes.sort()
    counts = {NAMES[k]: sum(1 for h in hits if h[1] == k) for k in NAMES}
    log("  drums: " + ", ".join(f"{k} {v}" for k, v in counts.items() if v))
    return notes, dict(score=sc, sensitivity=float(s), counts=counts, candidates=len(levels))
