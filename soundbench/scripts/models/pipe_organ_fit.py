"""Measure an organ rank from single-pipe recordings and write it as a pipe family.

    python -m soundbench.scripts.models.pipe_organ_fit RECORDINGS --pattern "*_8foot_*" --footage 8

Each recording holds one key of one stop, named by its key (`..._F#3_...`,
where C1 is the lowest key, MIDI 36). The pipe's harmonic levels, breath noise,
loudness and speech are read from the steady tone and the onset, then smoothed
over the compass: neighboring pipes differ by their voicing and by where the
microphones stand in the room, and only the trend belongs to the rank. The
scatter that the two microphones share is the voicing; the rest is the room's.
Every fourth key is held out of the trend and scores it.
"""
import argparse, json, re
from pathlib import Path
import numpy as np
import soundfile as sf

KEYS = {name: i for i, name in enumerate("C C# D D# E F F# G G# A A# B".split())}
HARMONICS = 16
RATIOS = np.array([.25, .5, .75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 11, 16])
KNOTS_PER_OCTAVE = 1.5
# Under the low pipes stands a hum of the room, the same for every key; the breath is read above it.
BREATH_FROM_HZ = 300


def recorded_pipes(folder, pattern, footage):
    pipes = []
    for path in sorted(Path(folder).glob(pattern)):
        m = re.search(r"_([A-G]#?)(\d)(?=[_.])", path.name)
        if m:
            pitch = 12*(int(m[2])+2) + KEYS[m[1]]
            pipes.append((pitch, 440*2**((pitch-69)/12)*8/footage, path))
    return sorted(pipes)


def band_envelope(audio, sr, hz, width):
    spectrum = np.fft.fft(audio, axis=0)
    f = np.fft.fftfreq(len(audio), 1/sr)
    band = 2*np.exp(-.5*((f-hz)/width)**2)
    return np.sqrt((np.abs(np.fft.ifft(spectrum*band[:, None], axis=0))**2).mean(1))


def measure(path, nominal):
    """Pitch, harmonic levels per channel, breath spectrum and speech of one pipe."""
    audio, sr = sf.read(path, always_2d=True)
    level = np.sqrt(np.convolve((audio**2).mean(1), np.ones(441)/441, "same"))
    steady = np.median(level[len(level)//4:len(level)//2])
    tone = audio[2*sr:6*sr]
    window = np.hanning(len(tone))
    n = 2**20
    # One-sided power per bin; the scale makes the bins of a partial sum to its power.
    power = 2*np.abs(np.fft.rfft(tone*window[:, None], n, axis=0))**2/(n*np.sum(window**2))
    f = np.arange(len(power))*sr/n
    near = np.flatnonzero(abs(f/nominal-1) < .015)
    f0 = f[near[np.argmax(power[near].sum(1))]]
    harmonics = np.full((HARMONICS, power.shape[1]), np.nan)
    partial = np.zeros(len(f), bool)
    for h in range(1, HARMONICS+1):
        if h*f0 < .4*sr:
            bins = abs(f-h*f0) < max(1.2, .0015*h*f0)
            harmonics[h-1] = power[bins].sum(0)
    partial = abs(((f/f0+.5) % 1)-.5)*f0 < np.maximum(3, .004*f)
    total = power.sum()/power.shape[1]
    # Breath: noise power per hertz between the partials, relative to the tone.
    breath = np.full(len(RATIOS), np.nan)
    for i, r in enumerate(RATIOS):
        bins = (abs(np.log2(np.maximum(f, 1)/(r*f0))) < .12) & ~partial
        if r*f0 < 14000 and r*f0 > 45:
            breath[i] = power[bins].mean()/(sr/n)/total
    # Speech: the onset of the first and third harmonics as 1-exp(-t/tau).
    head = audio[:int(1.6*sr)]
    speech = []
    for h in (1, 3):
        e = band_envelope(head, sr, h*f0, min(60, .35*f0))
        e = e/np.median(e[int(.8*sr):int(1.4*sr)])
        t = np.arange(len(e))/sr
        best = (np.inf, None)
        window_ = slice(int(.004*sr), int(.8*sr), 40)
        for tau in np.geomspace(.004, .3, 60):
            for start in np.arange(-.05, .12, .005):
                model = np.where(t > start, 1-np.exp(-np.maximum(t-start, 0)/tau), 0)[window_]
                err = np.mean((model-e[window_])**2)
                if err < best[0]:
                    best = (err, tau)
        speech.append(best[1])
    # Release: time constant of the fall from -5 to -25 dB.
    fall = 20*np.log10(level/steady+1e-9)
    late = np.flatnonzero(fall > -5)[-1]
    release = (np.flatnonzero(fall[late:] < -25)[:1]/sr/2.3).tolist() or [np.nan]
    return dict(release=release[0], hz=f0, cents=1200*np.log2(f0/nominal), level=20*np.log10(steady),
                harmonics=10*np.log10(harmonics/total+1e-12), breath=10*np.log10(breath), speech=speech)


def trend(x, y, knots, smooth):
    """Values at `knots` of the piecewise-linear curve through (x, y), robust to outlying pipes."""
    basis = lambda q: np.stack([np.interp(q, knots, row) for row in np.eye(len(knots))], -1)
    ok = np.isfinite(y)
    A, b, w = basis(x[ok]), y[ok], np.ones(ok.sum())
    bend = np.diff(np.eye(len(knots)), 2, axis=0)*smooth
    slope = np.diff(np.eye(len(knots)), axis=0)*.1*smooth
    for _ in range(20):
        lhs = np.vstack([A*w[:, None], bend, slope])
        v = np.linalg.lstsq(lhs, np.r_[b*w, np.zeros(len(bend)+len(slope))], rcond=None)[0]
        r = b-A@v
        w = 1/np.sqrt(1+(r/6)**2)
    return v


def fit(pipes, keep=None):
    x = np.log2([p["hz"] for p in pipes])
    keep = np.ones(len(x), bool) if keep is None else keep
    knots = np.linspace(x[0], x[-1], int(round((x[-1]-x[0])*KNOTS_PER_OCTAVE))+1)
    curve = lambda y, smooth=.3: trend(x[keep], np.asarray(y, float)[keep], knots, smooth)
    # Harmonic levels are averaged as power over the microphones, which evens out the room.
    H = np.array([10*np.log10(np.mean(10**(p["harmonics"]/10), 1)) for p in pipes])
    B = np.array([p["breath"] for p in pipes if p["hz"] > BREATH_FROM_HZ])
    return dict(x=x, knots=knots, H=H,
                harmonics=np.stack([curve(h) for h in H.T], 1), breath=np.nanmedian(B, 0),
                level=curve([p["level"] for p in pipes], 1.))


def at(knots, table, x):
    return np.stack([np.interp(x, knots, c) for c in table.T], -1)


def voicing_scatter(pipes, r):
    """Standard deviation in dB of a pipe's harmonics around the trend, without the room's share."""
    per = np.stack([p["harmonics"] for p in pipes])
    d = per-at(r["knots"], r["harmonics"], r["x"])[:, :, None]
    d = d[:, 1:8]
    # A fundamental on a node of the room raises all its harmonics together.
    d = d-np.nanmean(d, 1, keepdims=True)
    both = np.nanmean(d[..., 0]*d[..., 1])
    return float(np.sqrt(max(both, 0)))


def family(pipes):
    r = fit(pipes)
    hz, tau = np.array([p["hz"] for p in pipes]), np.array([p["speech"][0] for p in pipes])
    slope, base = np.polyfit(np.log(130/hz), np.log(tau), 1)
    gone = np.array([p["release"] for p in pipes])
    ok = np.isfinite(gone)
    fall, last = np.polyfit(np.log(130/hz[ok]), np.log(gone[ok]), 1)
    spread = np.median([p["speech"][1]/p["speech"][0] for p in pipes])
    level = r["level"]-r["level"].mean()
    out = dict(knots_hz=np.round(2**r["knots"], 1).tolist(),
               harmonics_db=np.round(np.nan_to_num(r["harmonics"], nan=-90), 1).tolist(),
               breath_ratio=RATIOS.tolist(), breath_db=np.round(r["breath"], 1).tolist(),
               level_db=np.round(level, 1).tolist(), attack_s=round(float(np.exp(base)), 4),
               attack_power=round(float(slope), 3),
               release_s=round(float(np.exp(last)), 4), release_power=round(float(fall), 3), ripple_db=round(2*voicing_scatter(pipes, r), 1))
    return out, dict(third_harmonic_speech=round(float(spread), 2),
                     tuning_scatter_cents=round(float(np.std([p["cents"] for p in pipes][3:])), 2))


def held_out(pipes):
    """rms error in dB of the harmonic trend on every fourth key, which it never saw."""
    keep = np.arange(len(pipes)) % 4 != 2
    r = fit(pipes, keep)
    d = (at(r["knots"], r["harmonics"], r["x"])-r["H"])[~keep, :8]
    return float(np.sqrt(np.nanmean(d**2)))


def toml(name, fam):
    rows = lambda t: "[\n"+"".join("  "+json.dumps(r)+",\n" for r in t)+"]"
    return f"[family.{name}]\n"+"".join(
        f"{k} = {rows(v) if isinstance(v, list) and isinstance(v[0], list) else json.dumps(v)}\n" for k, v in fam.items())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recordings", type=Path)
    ap.add_argument("--pattern", default="*.wav")
    ap.add_argument("--footage", type=float, default=8)
    ap.add_argument("--name", default="rank")
    a = ap.parse_args()
    pipes = [measure(path, hz) for _, hz, path in recorded_pipes(a.recordings, a.pattern, a.footage)]
    fam, info = family(pipes)
    print(toml(a.name, fam))
    print("#", json.dumps(info | {"pipes": len(pipes), "held_out_db": round(held_out(pipes), 1)}))
