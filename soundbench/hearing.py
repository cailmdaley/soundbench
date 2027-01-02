"""Checks made from what a listener complained of, each calibrated on real recordings.

`whistle` finds a lone high tone that stands out and stays: a beep. A tone that
belongs to a pitched note has company (a fundamental below it, or overtones
spaced evenly around it), so only tones without that company count.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import stft

SR = 48000


def _a_weight_db(f):
    f2 = np.maximum(f, 1e-3) ** 2
    r = 12194.0**2 * f2**2 / ((f2 + 20.6**2) * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2)) * (f2 + 12194.0**2))
    return 20 * np.log10(r + 1e-12) + 2.0


def whistle(audio, sr=SR, *, low_hz=1200.0, stand_out_db=18.0):
    """The worst lone high tone: `hz`, `share` of the sounding time it stands out, `level_db` under the whole (A-weighted)."""
    x = np.asarray(audio, float)
    x = x.mean(1) if x.ndim > 1 else x
    n = 4096
    f, _, z = stft(x, sr, nperseg=n, noverlap=n // 2)
    p = 20 * np.log10(np.abs(z) + 1e-12) + _a_weight_db(f)[:, None]
    total = 10 * np.log10(np.sum(10 ** (p / 10), axis=0) + 1e-12)
    loud = np.percentile(total, 95)
    p, total = p[:, total > loud - 40], total[total > loud - 40]
    around = median_filter(p, size=(41, 1))
    line = (p - around > stand_out_db) & (p > loud - 45) & (p >= np.roll(p, 1, 0)) & (p >= np.roll(p, -1, 0))
    line |= np.roll(line, 1, 0) | np.roll(line, -1, 0)
    share, k0 = line.mean(1), int(low_hz * n / sr)
    worst = dict(hz=0.0, share=0.0, level_db=-120.0)
    for k in np.argsort(-share[k0:])[:60] + k0:
        on = line[k]
        if share[k] <= worst["share"]:
            continue
        with_company = np.zeros(on.sum(), bool)
        for d in range(2, 40):
            j = k / d
            if j < 4:
                break
            under, above, below = (min(int(round(i)), len(line) - 1) for i in (j, k + j, k - j))
            with_company |= line[under, on] & (line[above, on] | (line[below, on] if d > 2 else False))
        alone = on.copy()
        alone[on] = ~with_company
        if alone.mean() > worst["share"]:
            worst = dict(hz=float(k * sr / n), share=float(alone.mean()), level_db=float(np.median(p[k, alone]) - loud))
    return worst
