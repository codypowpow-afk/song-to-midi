"""Sample-accurate attack refinement.

Model-based onsets (Basic Pitch frames, spectral flux peaks) are only accurate to ~10 ms and
are biased late. Here each onset is moved to the steepest point of the energy rise in a
~1.5 ms resolution envelope; onsets without a clear rise get the median correction measured
on the clear ones, so nothing stays systematically late.
"""
import numpy as np

HOP = 64
WIN = 256


def energy_db(y, sr):
    n = len(y) // HOP
    if n < 4:
        return np.zeros(1)
    y2 = np.pad(y.astype(np.float64) ** 2, (WIN // 2, WIN // 2))
    c = np.concatenate([[0.0], np.cumsum(y2)])
    idx = np.arange(n) * HOP
    e = (c[idx + WIN] - c[idx]) / WIN
    return 10 * np.log10(e + 1e-12)


def refine(times, y, sr, before=0.045, after=0.03, min_rise=4.0, env=None, walk=2.0):
    """walk: slope (dB / 3 ms) above which we keep walking back to the start of the rise;
    None = use the steepest point (best for drums: ~1 ms error on test material).
    Returns refined onset times (same order) and the number that had a clear attack."""
    times = np.asarray(times, dtype=float)
    if len(times) == 0:
        return times, 0
    e = energy_db(y, sr) if env is None else env
    fr = sr / HOP
    slope = np.zeros_like(e)
    slope[2:] = e[2:] - e[:-2]
    out = times.copy()
    clear = np.zeros(len(times), bool)
    for i, t in enumerate(times):
        a = int((t - before) * fr)
        b = int((t + after) * fr)
        a, b = max(2, a), min(len(e) - 1, b)
        if b - a < 4:
            continue
        k = a + int(np.argmax(slope[a:b]))
        pre = e[max(0, k - int(0.02 * fr)):max(1, k - 1)].min() if k > 1 else e[k]
        post = e[k:min(len(e), k + int(0.02 * fr))].max()
        if post - pre >= min_rise:
            # attack start: walk back while still clearly rising
            j = k
            if walk is not None:
                while j > a and slope[j - 1] > walk:
                    j -= 1
            out[i] = j * HOP / sr
            clear[i] = True
    if clear.any() and (~clear).any():
        corr = np.median(out[clear] - times[clear])
        out[~clear] = times[~clear] + corr
    return out, int(clear.sum())
