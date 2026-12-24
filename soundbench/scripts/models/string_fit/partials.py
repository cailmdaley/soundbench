"""Measure the partials of a recorded plucked note: pitch, stiffness, level and decay.

A plucked string is close to linear, so a note is described by where its
partials lie, how loud each one starts and how fast each one dies. These are
read from the recording directly and compared with the model's own numbers,
which come from its transfer functions without rendering any audio.
"""
import math
import numpy as np
import soundfile as sf
from scipy.optimize import least_squares
from scipy.signal import resample_poly

SR = 48000
WINDOW = 8192
HOP = 960

LEVEL_AT = .1
NOTES = {"c": 0, "db": 1, "d": 2, "eb": 3, "e": 4, "f": 5, "gb": 6, "g": 7, "ab": 8, "a": 9, "bb": 10, "b": 11}


def load(path):
    """Mono 48 kHz audio from 5 ms before the onset."""
    x, sr = sf.read(path, always_2d=True)
    x = x.mean(1)
    if sr != SR:
        g = math.gcd(sr, SR)
        x = resample_poly(x, SR//g, sr//g)
    level = np.sqrt(np.convolve(x*x, np.ones(96)/96, "same"))
    return x[max(0, int(np.flatnonzero(level > .12*level.max())[0])-240):]


def stretched(h, f0, stiffness):
    return h*f0*np.sqrt(1+stiffness*h*h)


def locate(x, nominal, top_hz=6000, seconds=1.0):
    """(f0, stiffness) from the peaks of the first second, or of what there is of it."""
    seg = x[2400:2400+int(min(seconds, 1.0)*SR)]
    size = 1 << 18
    db = 20*np.log10(np.abs(np.fft.rfft(seg*np.hanning(len(seg)), size))+1e-12)
    db = np.maximum(db-db.max(), -80)
    step = SR/size
    peaks = np.maximum.reduce([np.roll(db, o) for o in range(-3, 4)])
    h = np.arange(1, 61)
    f0 = max(nominal*2**(np.arange(-80, 81, 2)/1200), key=lambda f: peaks[(h[:5]*f/step).astype(int)].sum())

    def score(f, b):
        partials = stretched(h, f, b)
        return peaks[(partials[partials < top_hz]/step).astype(int)].mean()

    f0, stiffness = max(((f, b) for f in f0*2**(np.arange(-6, 7)/1200) for b in np.r_[0, np.geomspace(5e-6, 1e-3, 40)]),
                        key=lambda v: score(*v))
    found = []
    for n in h:
        guess = stretched(n, f0, stiffness)
        half = max(3, int(min(.006*guess, .25*f0)/step))
        k = int(guess/step)
        if guess > top_hz:
            break
        i = k-half+int(np.argmax(db[k-half:k+half+1]))
        if db[i] > -55 and i not in (k-half, k+half):
            found.append((n, i*step))
    if len(found) > 3:
        n, f = np.array(found).T
        fit = least_squares(lambda p: 1200*np.log2(stretched(n, f0*(1+p[0]*1e-3), max(p[1], 0)*1e-4)/f),
                            [0, stiffness*1e4+.05], loss="soft_l1", f_scale=2)
        f0, stiffness = f0*(1+fit.x[0]*1e-3), max(fit.x[1], 0)*1e-4
    return f0, stiffness


def measure(x, nominal, partials=40, top_hz=8000, seconds=4.0, window=WINDOW):
    """Level (dB) and decay rate (1/s) of each partial, with the pitch and stiffness.

    Both come from a straight line through the partial's level in dB, over the
    span in which it stays 8 dB above the noise and within 30 dB of its start.
    The level is read off that line LEVEL_AT seconds after the attack, since a
    line run back to the pluck itself overstates partials that die at once.
    Partials with no such span are left out; `number` says which remain. A
    shorter `window` suits short notes of a high instrument.
    """
    f0, stiffness = locate(x, nominal, seconds=seconds-.05)
    x = x[:int(seconds*SR)]
    frames = 1+(len(x)-window)//HOP
    win = np.hanning(window)
    spec = np.abs(np.stack([np.fft.rfft(x[i*HOP:i*HOP+window]*win, 2*window) for i in range(frames)]))
    spec /= win.sum()/2
    db = 20*np.log10(spec+1e-9)
    times = (np.arange(frames)*HOP+window/2)/SR - .005
    freqs = stretched(np.arange(1, partials+1), f0, stiffness)
    level, rate = np.full(partials, np.nan), np.full(partials, np.nan)
    step = SR/(2*window)
    for i, f in enumerate(freqs):
        if f > min(top_hz, SR/2-200):
            break
        k = int(round(f/step))
        track = db[:, k-2:k+3].max(1)
        gap = int(.5*f0/step)
        floor = np.maximum(np.median(db[:, k-gap-1:k-gap+2], 1), np.median(db[:, k+gap-1:k+gap+2], 1))
        good = (track > floor+8) & (track > track[:5].max()-30) & (track > -95)
        n = len(good) if good.all() else int(np.argmin(good))
        if n < 5:
            continue
        t, y = times[1:n], track[1:n]
        slope, start = np.polyfit(t, y, 1, w=np.exp(-t/1.0))
        level[i], rate[i] = start+slope*LEVEL_AT, max(-slope/8.6859, .2)
    good = np.isfinite(freqs) & np.isfinite(level)
    return dict(f0=f0, stiffness=stiffness, freqs=freqs[good], level=level[good], rate=rate[good], number=np.flatnonzero(good)+1)
