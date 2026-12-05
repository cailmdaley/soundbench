"""Measurements of one isolated sustained note, the same for a recording and a render.

Steady window: the middle of the note, away from attack and release.
Harmonic levels are dB relative to the total harmonic power of that window;
`valley_db` is how far the harmonics stand above the noise between them
(1-6 kHz), a measure of breathiness; `attack_s` is the time the note takes
to rise from 20 dB under its steady level to within 3 dB of it, so a
recording's noise floor before the note doesn't count as attack (None when
the floor itself is within 20 dB).
"""
import numpy as np

HOP = 480
NFFT = 1 << 16


def envelope_db(x):
    x2 = np.asarray(x, dtype=float) ** 2
    c = np.empty(len(x2) + 1)
    c[0] = 0.0
    np.cumsum(x2, out=c[1:])
    idx = np.arange(0, len(x2), HOP)
    lo = np.maximum(0, idx - HOP // 2)
    hi = np.minimum(len(x2), idx + HOP - HOP // 2)
    frames = np.sqrt((c[hi] - c[lo]) / HOP + 1e-20)
    return 20*np.log10(frames)


def note_features(x, sr, expected_hz, harmonics=24):
    db = envelope_db(x)
    # A silent note, or a runaway one whose energy overflows, has no features.
    if not np.isfinite(db).all() or db.max() < -90 or db.max() > 60:
        return None
    on = np.flatnonzero(db > db.max()-20)
    onset, offset = on[0], on[-1]
    dur = (offset-onset)*HOP/sr
    a = onset + max(int(.15*sr/HOP), int(.25*(offset-onset)))
    b = offset - max(int(.1*sr/HOP), int(.15*(offset-onset)))
    if b - a < int(.1*sr/HOP):
        a, b = onset + (offset-onset)//3, onset + 2*(offset-onset)//3
    seg = x[a*HOP:b*HOP]
    if len(seg) < 512:
        return None
    spec = np.abs(np.fft.rfft(seg*np.hanning(len(seg)), NFFT))
    freqs = np.fft.rfftfreq(NFFT, 1/sr)
    cents = np.arange(-100, 100.5, .5)
    cands = expected_hz*2**(cents/1200)
    score = np.interp(cands[:, None]*np.arange(1, 7), freqs, spec).sum(axis=1)
    f0 = cands[int(np.argmax(score))]
    count = min(harmonics, int(min(10000, sr/2-200)/f0))
    bin_hz = freqs[1]
    def peak(f):
        i = int(round(f/bin_hz)); w = max(2, int(.04*f0/bin_hz))
        return spec[max(0, i-w):i+w+1].max()
    peaks = np.array([peak(h*f0) for h in range(1, count+1)])
    # Require a genuine periodic tone at f0 (rejects white noise and wrong-register tones).
    band = (freqs >= 0.5*f0) & (freqs <= min(6.5*f0, sr/2-200))
    floor_med = float(np.median(spec[band])) if band.any() else 0.0
    top_hnr = 20*np.log10((peaks[:min(6, count)].max() + 1e-15) / (floor_med + 1e-15))
    if top_hnr < 14.0:
        return None
    # Reject subharmonic/wrong-octave tones whose strongest energy sits below 0.85*f0.
    sub_band = (freqs >= max(50.0, 0.35*f0)) & (freqs <= 0.85*f0)
    if sub_band.any() and spec[sub_band].max() > peaks[:min(6, count)].max():
        return None
    power = 10*np.log10(np.sum(peaks**2) + 1e-30)
    levels = 20*np.log10(peaks + 1e-15) - power
    valleys = []
    for h in range(1, count):
        if 1000 <= h*f0 <= 6000:
            lo, hi = int((h+.35)*f0/bin_hz), int((h+.65)*f0/bin_hz)
            valleys.append(20*np.log10(peaks[h-1]+1e-15) - 20*np.log10(np.median(spec[lo:hi])+1e-15))
    steady = 20*np.log10(np.sqrt(np.mean(seg**2)) + 1e-12)
    reached = onset + np.flatnonzero(db[onset:] > steady-3)
    start = np.flatnonzero(db[:reached[0]+1] < steady-20) if len(reached) else []
    return dict(f0=float(f0), cents=float(1200*np.log2(f0/expected_hz)), harmonics=[round(float(v), 2) for v in levels],
                valley_db=float(np.mean(valleys)) if valleys else None, rms_db=float(steady),
                attack_s=float((reached[0]-start[-1])*HOP/sr) if len(reached) and len(start) else None,
                duration_s=float(dur))
