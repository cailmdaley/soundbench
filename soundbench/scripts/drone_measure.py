"""How a held drone lives over time: its level, colour and noise, measured on the drone's own partials.

The drone's partials are found by a comb on the fundamentals it holds, so the
measurement reads a drone inside a mix as well as alone. It reports the level
of the comb's partials (600-8000 Hz) and how that level moves (its standard
deviation and the share of its modulation power in 0.1-1, 1-4, 4-12 and
12-25 Hz), the centroid of those partials and how it moves, the
harmonic-to-noise ratio in 1-5 kHz, each partial of the lowest string
relative to the strongest, and how often the level dips 6 dB under its
half-second median (a bow change, a breath).

    uv run python -m soundbench.scripts.drone_measure drone.wav --start 0 --end 40 --fundamentals 293.66 440
"""
import argparse
import json

import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter
from scipy.signal import stft, welch

BANDS = {'0.1-1 Hz': (.1, 1), '1-4 Hz': (1, 4), '4-12 Hz': (4, 12), '12-25 Hz': (12, 25)}


def comb(f, fundamentals, width=.012, fmax=8000):
    m = np.zeros_like(f, bool)
    for f0 in fundamentals:
        for h in range(1, int(fmax/f0)+1):
            m |= abs(f-h*f0) < width*h*f0
    return m


def modulation(x, rate):
    f, p = welch(x-np.mean(x), rate, nperseg=min(len(x), int(20*rate)))
    total = p[(f >= .1) & (f <= 25)].sum()
    return {k: float(p[(f >= a) & (f < b)].sum()/total) for k, (a, b) in BANDS.items()}


def measure(y, sr, fundamentals):
    hop = round(sr/100)
    f, t, z = stft(y, sr, nperseg=8192, noverlap=8192-hop)
    p = np.abs(z)**2+1e-30
    rate = sr/hop
    drone = comb(f, fundamentals)
    band = (f > 600) & (f < 8000)
    level = 10*np.log10(p[drone & band].sum(axis=0))
    mid = (f > 1000) & (f < 5000)
    hnr = 10*np.log10(p[drone & mid].mean(axis=0)/p[~drone & mid].mean(axis=0))
    centroid = (p[drone & band]*f[drone & band, None]).sum(axis=0)/p[drone & band].sum(axis=0)
    partials = []
    for h in range(1, 13):
        m = abs(f-h*fundamentals[0]) < max(.015*h*fundamentals[0], f[1])
        partials.append(10*np.log10(p[m].sum(axis=0)))
    typical = np.array([np.median(x) for x in partials])
    base = median_filter(level, size=int(.5*rate))
    dip = level < base-6
    return dict(level_std_db=float(np.std(level)), level_modulation=modulation(level, rate),
                hnr_1_5k_db=float(np.median(hnr)), hnr_1_5k_iqr=[float(np.percentile(hnr, 25)), float(np.percentile(hnr, 75))],
                centroid_hz=float(np.median(centroid)), centroid_std_pct=float(100*np.std(centroid)/np.median(centroid)),
                centroid_modulation=modulation(centroid, rate),
                partials_db=[round(float(v-typical.max()), 1) for v in typical],
                partial_std_db=[round(float(np.std(x)), 1) for x in partials],
                dips_per_second=float(np.sum(dip[1:] & ~dip[:-1])/(t[-1]-t[0])))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('audio')
    ap.add_argument('--start', type=float, default=0)
    ap.add_argument('--end', type=float)
    ap.add_argument('--fundamentals', type=float, nargs='+', required=True, help='Hz, lowest first')
    args = ap.parse_args()
    y, sr = sf.read(args.audio, always_2d=True)
    y = y.mean(axis=1)[round(args.start*sr):round(args.end*sr) if args.end else None]
    print(json.dumps(measure(y, sr, args.fundamentals), indent=1))


if __name__ == '__main__':
    main()
