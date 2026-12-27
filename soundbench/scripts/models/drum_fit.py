"""Measure one drum of the `drums` kit from recorded single strokes.

    uv run python -m soundbench.scripts.models.drum_fit RECORDINGS --pattern 'TomL_HitM*.wav' --piece toms

prints a `[toms.measured]` table for a `drums` preset. Every third stroke by
level is held out; the held-out error is printed on stderr.

A stroke is a sum of ringing modes and a burst of filtered noise. All strokes of
a drum share the modes' frequencies and decays, found together from the
strokes' first 0.4 s below 1 kHz (ESPRIT, then a joint least-squares fit). A
hard stroke stretches the head, so its modes start sharp and fall as the
energy dies. What the modes leave, plus everything above 1 kHz, is measured as
noise in half-octave bands: a level at the stroke and a two-part decay. Each
mode and band grows with the stroke at its own measured rate (a harder stroke
is a shorter contact, so high modes grow faster), and the scatter of the modes
from one stroke to the next is kept. The noise's decay is read from its first
22 dB, so the room's tail stays out, and so do faint modes that outlast the
drum (another drum or the stand answering).
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.linalg import eigvals, svd
from scipy.optimize import least_squares, nnls
from scipy.signal import resample_poly

from soundbench.scripts.models.drums import BANDS_PER_OCTAVE, band_masks, measured_stroke

SR = 48000
LOW_SR = 3000
MODES = 14
WINDOW_S = .4
RIDGE = .05
FRAME = 240


def stroke(path):
    """A mono stroke from its first contact, at 48 kHz."""
    x, sr = sf.read(path, always_2d=True)
    x = x.mean(1)
    if sr != SR:
        g = math.gcd(sr, SR)
        x = resample_poly(x, SR//g, sr//g)
    peak = np.abs(x[:SR]).max()
    onset = np.argmax(np.abs(x) > .04*peak)
    x = x[max(0, onset-48):]
    x = np.pad(x, (0, max(0, SR-len(x))))[:SR]
    return x


def level(x):
    """rms of the first 100 ms."""
    return 20*np.log10(np.sqrt((x[:SR//10]**2).mean())+1e-12)


def poles(strokes, order, low_sr=LOW_SR, top_hz=1000, fastest=80):
    """Frequencies and decay rates shared by all strokes, by ESPRIT."""
    size = 260
    rows = [np.lib.stride_tricks.sliding_window_view(x, size) for x in strokes]
    u = svd(np.concatenate(rows).T @ np.concatenate(rows), full_matrices=False)[0][:, :order]
    z = eigvals(np.linalg.lstsq(u[:-1], u[1:], rcond=None)[0])
    f, rate = np.angle(z)*low_sr/(2*np.pi), -np.log(np.abs(z))*low_sr
    keep = (f > 25) & (f < top_hz) & (rate > 2) & (rate < fastest)
    return f[keep], rate[keep]


def basis(f, rate, bend, t):
    """Cosine and sine of each mode; `bend` is the opening sharpness (fraction)."""
    fall = 2*rate[np.argmin(f)]
    warp = t + bend*(1-np.exp(-fall*t))/fall
    phase = 2*np.pi*np.outer(warp, f)
    decay = np.exp(-np.outer(t, rate))
    return np.concatenate([decay*np.cos(phase), decay*np.sin(phase)], 1)


def amplitudes(b, x):
    """Least squares with a light ridge, so close modes don't cancel each other."""
    gram = b.T @ b
    return np.linalg.solve(gram+RIDGE*np.trace(gram)/len(gram)*np.eye(len(gram)), b.T @ x)


def fit_modes(strokes, strengths, count, low_sr=LOW_SR, top_hz=1000, fastest=80, window=WINDOW_S):
    low = [resample_poly(x, 1, SR//low_sr)[:int(window*low_sr)] for x in strokes]
    low = [x/np.sqrt((x**2).mean()) for x in low]
    skip = int(.004*low_sr)
    t = np.arange(len(low[0]))[skip:]/low_sr
    f, rate = poles([x[skip:] for x in low], 2*count+8, low_sr, top_hz, fastest)
    solve = lambda f, r, b, x: amplitudes(basis(f, r, b, t), x[skip:])
    energy = np.mean([np.hypot(*np.split(solve(f, rate, 0, x), 2))**2/rate for x in low], axis=0)
    pick = np.argsort(-energy)[:count]
    f, rate = f[pick], rate[pick]

    def unpack(p):
        return f*np.exp(p[:len(f)]*.02), np.exp(np.clip(np.log(rate)+p[len(f):2*len(f)], math.log(2.5), math.log(fastest))), abs(p[-1])*.05

    def residual(p):
        ff, rr, bend = unpack(p)
        out = [p*.03]
        for x, s in zip(low, strengths):
            b = basis(ff, rr, bend*10**(s/10), t)
            out.append((b @ amplitudes(b, x[skip:])-x[skip:])/math.sqrt(len(t)*len(low)))
        return np.concatenate(out)

    p = least_squares(residual, np.r_[np.zeros(2*len(f)), .2], max_nfev=25).x
    ff, rr, bend = unpack(p)
    order = np.argsort(ff)
    return ff[order], rr[order], bend


def separate(x, f, rate, bend, s, low_sr=LOW_SR, window=WINDOW_S):
    """Mode amplitudes and phases of a stroke, and what they leave."""
    n = int(WINDOW_S*SR)
    low = resample_poly(x, 1, SR//low_sr)
    t = np.arange(int(window*low_sr))/low_sr
    b = basis(f, rate, bend*10**(s/10), t)
    skip = int(.004*low_sr)
    c, d = np.split(amplitudes(b[skip:], low[skip:len(t)]), 2)
    full = basis(f, rate, bend*10**(s/10), np.arange(n)/SR) @ np.r_[c, d]
    rest = x[:n]-full*np.minimum(np.arange(n)/96, 1)
    return np.hypot(c, d), np.arctan2(-d, c), rest


FAST, SLOW = np.array([2, 3, 4.5, 7, 10])*1e-3, np.array([12, 16, 22, 30, 40, 52, 66])*1e-3


def band_decay(envelopes):
    """Two-part exponential fit of a band's mean energy: levels and time constants."""
    t = (np.arange(envelopes.shape[-1])+.5)*FRAME/SR
    e = envelopes/envelopes.max(1, keepdims=True)
    e = np.exp(np.log(e+1e-9).mean(0))
    stop = np.argmax(e < 10**-2.2) or len(e)
    w = 1/(e[:stop]+.003)
    best = None
    for a in FAST:
        for b in SLOW:
            m = np.stack([np.exp(-t[:stop]/a), np.exp(-t[:stop]/b)], 1)
            c, r = nnls(m*w[:, None], np.ones(stop)*e[:stop]*w)
            if best is None or r < best[0]:
                best = r, a, b, c
    _, a, b, c = best
    share = float(c[1]/(c.sum()+1e-12))
    return a, b, share


def trend(s, y, f):
    """Level at full strength and growth per dB of stroke, growth shrunk to a line in pitch."""
    design = np.stack([np.ones_like(s), s], 1)
    c = np.linalg.lstsq(design, y, rcond=None)[0]
    slope = c[1]
    line = np.polyval(np.polyfit(np.log2(f), slope, 1), np.log2(f))
    slope = np.clip(.5*slope+.5*line, .3, 3)
    top = (y-np.outer(s, slope)).mean(0)
    return top, slope, float((y-top-np.outer(s, slope)).std())


def fit(strokes, count=MODES, low_sr=LOW_SR, top_hz=1000, fastest=80, window=WINDOW_S):
    """A `measured_stroke` table. Modes are found below `top_hz` in strokes sampled at
    `low_sr` over `window` seconds, with amplitudes falling at most `fastest` nepers/s."""
    levels = np.array([level(x) for x in strokes])
    s = levels-levels.max()
    unit = [x/10**(l/20) for x, l in zip(strokes, levels)]
    f, rate, bend = fit_modes(unit, s, count, low_sr, top_hz, fastest, window)
    amplitude, phase, rest = zip(*[separate(x, f, rate, bend, k, low_sr, window) for x, k in zip(unit, s)])
    modes = 20*np.log10(np.array(amplitude)+1e-6)+s[:, None]
    n = len(rest[0])
    hz, masks = band_masks(n)
    frames = n//FRAME
    energy = np.array([[(np.fft.irfft(np.fft.rfft(r)*m, n)[:frames*FRAME].reshape(-1, FRAME)**2).mean(1) for m in masks] for r in rest])
    decays = [band_decay(energy[:, k]) for k in range(len(hz))]
    # A band's level is its energy over the first 60 ms, referred back to the stroke.
    t = (np.arange(frames)+.5)*FRAME/SR
    head = t < .06
    shape = np.array([(1-w)*np.exp(-t/a)+w*np.exp(-t/b) for a, b, w in decays])
    bands = 10*np.log10(energy[:, :, head].mean(2)/shape[:, head].mean(1)+1e-12)+s[:, None]
    mode_top, mode_growth, scatter = trend(s, modes, f)
    band_top, band_growth, _ = trend(s, bands, hz)
    direction = np.exp(1j*np.array(phase)).mean(0)
    own = (mode_top > mode_top.max()-10) | (math.log(1000)/rate < 1.2)
    f, rate, mode_top, mode_growth, direction = (a[own] for a in (f, rate, mode_top, mode_growth, direction))
    d = dict(tune=1.0, modes_hz=f, modes_t60=math.log(1000)/rate, modes_db=mode_top, modes_growth=mode_growth, modes_phase=np.angle(direction),
                bend_cents=1200*math.log2(1+bend), scatter_db=min(scatter, 4.0),
                bands_db=band_top, bands_growth=band_growth, bands_fast_ms=np.array([1e3*a for a, _, _ in decays]),
                bands_slow_ms=np.array([1e3*b for _, b, _ in decays]), bands_slow_share=np.array([w for *_, w in decays]))
    # Scattered modes no longer add up as in any one stroke: restore the mean level.
    excess = np.mean([level(measured_stroke(d, 1.0, SR, SR, np.random.default_rng(i))) for i in range(24)])
    d["modes_db"], d["bands_db"] = d["modes_db"]-excess, d["bands_db"]-excess
    return d


def picture(x):
    """Half-octave band levels in three stretches of a stroke, in dB."""
    out = []
    for a, b in ((0, .05), (.05, .15), (.15, .35)):
        seg = x[int(a*SR):int(b*SR)]
        hz, masks = band_masks(len(seg)*4)
        power = np.abs(np.fft.rfft(seg*np.hanning(len(seg)+2)[1:-1], len(seg)*4))**2
        out.append([10*np.log10((power*m**2).sum()/len(seg)**2+1e-14) for m in masks])
    return np.array(out)


def error(real, model):
    """rms band error of a stroke in dB, over bands within 45 dB of its loudest."""
    a, b = picture(real), picture(model)
    a, b, top = np.maximum(a, a.max()-60), np.maximum(b, a.max()-60), a.max()
    w = np.clip((np.maximum(a, b)-top+45)/30, 0, 1)
    return float(np.sqrt((w*(a-b)**2).sum()/w.sum()))


def toml(piece, d):
    lines = [f"[{piece}.measured]"]
    digits = dict(modes_hz=1, modes_t60=3, modes_db=1, modes_growth=2, modes_phase=2, bands_db=1, bands_growth=2, bands_fast_ms=1, bands_slow_ms=0, bands_slow_share=4)
    for k, v in d.items():
        lines.append(f"{k} = "+(f"{v:.1f}" if np.isscalar(v) else "["+", ".join(f"{x:.{digits[k]}f}" for x in v)+"]"))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recordings", type=Path)
    ap.add_argument("--pattern", required=True)
    ap.add_argument("--piece", required=True, choices=("kick", "snare", "toms"))
    ap.add_argument("--modes", type=int, default=MODES)
    args = ap.parse_args()
    paths = sorted(args.recordings.glob(args.pattern))
    strokes = sorted((stroke(p) for p in paths), key=level)
    train = [x for i, x in enumerate(strokes) if i % 3 != 1]
    held = [x for i, x in enumerate(strokes) if i % 3 == 1]
    top = level(train[-1])
    d = fit(train, args.modes)
    for name, group in (("trained", train), ("held out", held)):
        errors = [error(x/10**(top/20), measured_stroke(d, 10**((level(x)-top)/20), SR, SR, np.random.default_rng(i))) for i, x in enumerate(group)]
        print(f"{name}: {np.mean(errors):.1f} dB per band over {len(errors)} strokes", file=sys.stderr)
    print(toml(args.piece, d))


if __name__ == "__main__":
    main()
