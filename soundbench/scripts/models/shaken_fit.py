"""Fit a tambourine or shaker preset to isolated recorded gestures.

    uv run python -m soundbench.scripts.models.shaken_fit tambourine --takes takes.json --out build/tamb-fit

`takes.json` lists {"path", "pitch", "velocity"}: a local recording of one
gesture (60 shake, 61 palm on the head, 62 roll held for the take) and the
key and velocity that the model plays for it. A take marked "held_out" is
held out of the fit; unmarked, the second of every three takes of each key is,
so every gesture is both trained and tested.
For handclaps it lists {"path", "clappers"}: recordings of one person or a
group clapping, segmented into claps here.

The fit has two stages. The resonances are measured: the jingles' (or the
shell's) modes are the strongest peaks above 1.5 kHz of the takes' smoothed
spectrum from 100 to 500 ms, with each peak's decay; a tambourine's head modes
are the strongest peaks below 1.5 kHz of its palm strokes from 20 to 200 ms. The collision
dynamics are then fitted by rendering every training take and matching the
recordings' band envelopes (above and below 1.5 kHz, 5-ms frames) and the
graininess of the high band (the spread of its 1-ms level), which sets the
collision rate, and the high band's colour: its sixth-octave spectral shape and
its tonality (how far the strongest line in each band stands above the band),
which set the ring times and how far the objects' tunings spread. A global
search (differential evolution) and a local polish fit the dynamics; then each
mode's weight is scaled by the colour error in its band. Handclaps
are fitted to the solo takes' mean clap spectrum, their 20-dB decay and the spread of each clap's spectral peak; the group
takes' clap width (how long a clap stays within 10 dB of its peak as hands
land at slightly different times) sets the clappers' timing spread. It writes preset.toml,
report.json and figure.png.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import uniform_filter1d
from scipy.optimize import differential_evolution, minimize
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt, welch

from soundbench.scripts.models import shaken

SR = 48000
HIGH = butter(4, 1500, "highpass", fs=SR, output="sos")
LOW = butter(4, 1500, "lowpass", fs=SR, output="sos")
HEAD = butter(4, [150, 1500], "bandpass", fs=SR, output="sos")


def align(y, seconds=1.2, backtrack=True):
    """The gesture from 20 ms before its onset, `seconds` long.

    For isolated hits and shakes (`backtrack=True`), the onset is found by
    backtracking from the peak of the 10-ms high-band level to the last frame
    below -20 dB of that peak, ignoring earlier handling rattles. For held
    rolls (`backtrack=False`), the onset is the first frame within 20 dB of the
    peak. Recordings and renders are aligned the same way."""
    frames = np.sqrt(np.maximum(uniform_filter1d(sosfiltfilt(HIGH, y)**2, 480), 0))
    peak = frames.max()
    if peak <= 0:
        onset = 0
    elif backtrack:
        pk = int(frames.argmax())
        pre = np.flatnonzero(frames[:pk+1] < peak*.1)
        onset = int(pre[-1]+1) if len(pre) else 0
    else:
        onset = int(np.argmax(frames >= peak*.1))
    lead = int(.02*SR)
    y = np.r_[np.zeros(max(0, lead-onset)), y[max(0, onset-lead):]]
    return np.r_[y, np.zeros(max(0, int(seconds*SR)-len(y)))][:int(seconds*SR)]


def load(path, backtrack=True, seconds=1.2):
    y, sr = sf.read(path, always_2d=True)
    y = y.mean(1)
    return align(resample_poly(y, SR, sr) if sr != SR else y, seconds=seconds, backtrack=backtrack)


def envelope(y, sos, frame=.005):
    band = sosfiltfilt(sos, y)
    w = int(frame*SR)
    power = np.mean(band[:len(band)//w*w].reshape(-1, w)**2, axis=1)
    return 10*np.log10(power+1e-14)


def graininess(y):
    """Spread (dB) of the high band's 1-ms level about its 20-ms average, while it sounds."""
    fine = envelope(y, HIGH, .001)
    smooth = uniform_filter1d(fine, 20)
    loud = smooth > smooth.max()-25
    return float(np.std((fine-smooth)[loud]))


EDGES = 1500*2**(np.arange(23)/6)  # sixth-octave bands, 1.5 to 20 kHz


def colour(y):
    """The high band's spectral shape (sixth-octave levels about their mean, dB) and
    tonality (how far, on average, a band's strongest 6-Hz bin stands above its mean, dB)."""
    f, p = welch(y, SR, nperseg=8192)
    levels, peaks = [], []
    for lo, hi in zip(EDGES, EDGES[1:]):
        band = p[(f >= lo) & (f < hi)]
        levels.append(10*np.log10(band.mean()+1e-30))
        peaks.append(10*np.log10(band.max()/(band.mean()+1e-30)+1e-30))
    levels = np.array(levels)
    return levels-levels.mean(), float(np.mean(peaks))


def features(y, low_sos=LOW):
    hi, lo = envelope(y, HIGH), envelope(y, low_sos)
    shape, tonality = colour(y)
    return dict(high=hi, low=lo, grain=graininess(y), shape=shape, tonality=tonality)


def smoothed_spectrum(y, start, end):
    seg = y[int(start*SR):int(end*SR)]
    n = 1 << 16
    spec = np.abs(np.fft.rfft(seg*np.hanning(len(seg)), n))**2
    freqs = np.fft.rfftfreq(n, 1/SR)
    # Smooth over a twelfth of an octave.
    out = np.empty_like(spec)
    cum = np.r_[0, np.cumsum(spec)]
    width = np.maximum(1, (freqs*(2**(1/24)-2**(-1/24))/freqs[1]).astype(int))
    lo = np.clip(np.arange(len(spec))-width//2, 0, len(spec)-1)
    hi = np.clip(np.arange(len(spec))+width//2+1, 1, len(spec))
    out = (cum[hi]-cum[lo])/(hi-lo)
    return freqs, 10*np.log10(out+1e-20)


def band_decay(y, f, start, end):
    """dB/s decay of a third-of-a-semitone band around f."""
    sos = butter(2, [f*2**(-1/24), min(f*2**(1/24), .49*SR)], "bandpass", fs=SR, output="sos")
    e = envelope(y, sos, .01)
    t = (np.arange(len(e))+.5)*.01
    use = (t > start) & (t < end)
    return float(-np.polyfit(t[use], e[use], 1)[0])


def resonances(ys, lo_hz, hi_hz, count, start=.1, end=.5):
    """Strongest smoothed-spectrum peaks in a range, measured from `start` to `end` seconds
    of each take: frequencies, t60 seconds, amplitude weights."""
    spectra = [smoothed_spectrum(y, start, end) for y in ys]
    freqs = spectra[0][0]
    mean = 10*np.log10(np.mean([10**(s/10) for _, s in spectra], axis=0))
    band = (freqs > lo_hz) & (freqs < hi_hz)
    peaks, props = find_peaks(np.where(band, mean, -300), prominence=2, distance=int(150/freqs[1]))
    peaks = sorted(peaks, key=lambda i: -mean[i])[:count]
    peaks = sorted(peaks)
    # A broadband rattle has few peaks: modes at the centres of the sixth-octave
    # bands that have none keep every band within reach of the colour fit.
    centres = EDGES[:-1]*2**(1/12)
    empty = [x for lo, hi, x in zip(EDGES, EDGES[1:], centres) if lo >= lo_hz and hi <= hi_hz and not any(lo <= freqs[i] < hi for i in peaks)]
    peaks = sorted(list(peaks)+[int(round(x/freqs[1])) for x in empty])
    f = freqs[peaks]
    decay = np.array([np.median([band_decay(y, x, start, end) for y in ys]) for x in f])
    t60 = np.clip(60/np.maximum(decay, 1), .005, 2.)
    # A mode's radiated energy goes as weight^2 * t60.
    power = 10**(mean[peaks]/10)
    weight = np.sqrt(power/t60)
    return f.tolist(), t60.tolist(), (weight/weight.max()).tolist()


PARAMS = {  # name: (section, key, log-scaled, lower, upper)
    "rate": ("particles", "rate", True, 1e3, 5e5),
    "decay_ms": ("particles", "decay_ms", True, 3., 400.),
    "rest": ("particles", "rest", True, 1e-5, 1.),
    "friction": ("particles", "friction", True, 1e-2, 5.),
    "arrest": ("hand", "arrest", True, .1, 80.),
    "ring": ("particles", "t60", True, .005, 3.),
    "spread_cents": ("particles", "spread_cents", False, 0., 600.),
    "shell_gain": ("particles", "shell_gain", True, 1e-4, 10.),
    "stroke_ms": ("hand", "stroke_ms", True, 6., 120.),
    "velocity_exponent": ("hand", "velocity_exponent", False, .5, 4.5),
    "roll_level": ("hand", "roll_level", True, .05, 4.),
    "head_gain": ("head", "gain", True, 1e-3, 1e3),
    "jingle_energy": ("head", "jingle_energy", True, .05, 100.),
    "palm_ms": ("head", "palm_ms", True, .3, 10.),
    "palm_velocity_exponent": ("head", "velocity_exponent", False, .5, 4.5),
    "head_ring": ("head", "t60", True, .05, 3.),
}


def simplex(x0, logs, spans):
    """A starting simplex a factor of e^0.5 wide in log parameters and a third of the range in linear ones."""
    steps = [.5 if log else span/3 for log, span in zip(logs, spans)]
    return np.array([x0]+[x0+np.eye(len(x0))[i]*steps[i] for i in range(len(x0))])


def apply(x, names, c):
    c = copy.deepcopy(c)
    for value, name in zip(x, names):
        section, key, log, lo, hi = PARAMS[name]
        value = float(np.clip(math.exp(value) if log else value, lo, hi))
        if name in ("ring", "head_ring"):
            # One factor on a set of measured ring times: a measurement taken while
            # the objects still collide, or over a room's late floor, overstates
            # how long one stroke rings.
            value = [t*value for t in c[section][key]]
        c[section][key] = value
    return c


def render_take(take, c, seconds=1.2):
    rows = [dict(time=.1, off=.1+take.get("hold", .1), pitch=take["pitch"], velocity=take["velocity"])]
    return align(shaken.render(rows, seconds+.1, c), seconds, backtrack=take["pitch"] != 62)


def loss(c, takes, targets, level_offset, low_sos=LOW, rendered=None):
    total = 0.
    for idx, (take, target) in enumerate(zip(takes, targets)):
        f = rendered[idx] if rendered is not None else features(render_take(take, c), low_sos=low_sos)
        offset = level_offset[take.get("group", "default")] if isinstance(level_offset, dict) else level_offset
        floor_db = take.get("floor_db")
        n_frames = int(take.get("eval_seconds", 1.2)/.005)
        for band, weight in (("high", 1.), ("low", take.get("low_weight", .5))):
            if weight <= 0:
                continue
            a, b = f[band][:n_frames]+offset, target[band][:n_frames]
            if floor_db is not None:
                floor = b.max()-floor_db
                ac, bc = np.maximum(a, floor), np.maximum(b, floor)
                use = (ac > floor) | (bc > floor)
                if use.any():
                    total += weight*np.mean(np.clip(np.abs(ac[use]-bc[use]), 0, 30)**2)
            else:
                use = (a > -90) | (b > -90)
                total += weight*np.mean(np.clip(np.abs(a[use]-b[use]), 0, 30)**2)
        total += 4*(f["grain"]-target["grain"])**2
        if take.get("colour_weight", 1.) > 0:
            total += take.get("colour_weight", 1.)*np.mean(np.clip(np.abs(f["shape"]-target["shape"]), 0, 20)**2)
            total += 4*take.get("colour_weight", 1.)*(f["tonality"]-target["tonality"])**2
    return total/len(takes)


class Objective:
    """The training loss of a parameter vector; picklable for parallel workers.

    The recordings' absolute level is unknown: one offset per source group,
    re-estimated from that group's loudest train take's high-band peak, aligns
    every take."""

    def __init__(self, names, c, takes, targets, train, low_sos=LOW):
        self.names, self.c, self.takes, self.targets, self.train, self.low_sos = names, c, takes, targets, train, low_sos

    def _offsets_from(self, feats):
        groups = {}
        for k, i in enumerate(self.train):
            g = self.takes[i].get("group", "default")
            groups.setdefault(g, []).append((k, i))
        offsets = {}
        for g, pairs in groups.items():
            # Align each recording session on its active high-band frames (> peak - 20 dB)
            # rather than one 5-ms transient spike.
            diffs = []
            for k, i in pairs:
                n_frames = int(self.takes[i].get("eval_seconds", 1.2)/.005)
                b = self.targets[i]["high"][:n_frames]
                a = feats[k]["high"][:n_frames]
                act = b > b.max()-20
                if act.any():
                    diffs.append(b[act]-a[act])
            offsets[g] = float(np.median(np.concatenate(diffs))) if diffs else 0.
        return offsets if len(offsets) > 1 or "default" not in offsets else offsets["default"]

    def offset(self, c):
        feats = [features(render_take(self.takes[i], c), low_sos=self.low_sos) for i in self.train]
        return self._offsets_from(feats)

    def __call__(self, x):
        trial = apply(x, self.names, self.c)
        feats = [features(render_take(self.takes[i], trial), low_sos=self.low_sos) for i in self.train]
        offsets = self._offsets_from(feats)
        return loss(trial, [self.takes[i] for i in self.train], [self.targets[i] for i in self.train], offsets, low_sos=self.low_sos, rendered=feats)


def equalize(c, objective, rounds=4):
    """Scale each mode's weight by the train takes' mean colour error in its band."""
    c = copy.deepcopy(c)
    p = c["particles"]
    colour_train = [i for i in objective.train if objective.takes[i].get("colour_weight", 1.) > 0] or objective.train
    real = np.mean([objective.targets[i]["shape"] for i in colour_train], axis=0)
    for _ in range(rounds):
        model = np.mean([features(render_take(objective.takes[i], c), low_sos=objective.low_sos)["shape"] for i in colour_train], axis=0)
        error = np.clip(real-model, -12, 12)
        for prefix in ("", "shell_"):
            band = np.clip(np.searchsorted(EDGES, p[prefix+"frequencies"])-1, 0, len(error)-1)
            p[prefix+"weights"] = (np.asarray(p[prefix+"weights"])*10**(error[band]/20)).tolist()
    return c


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("instrument", choices=("tambourine", "shaker", "handclaps"))
    p.add_argument("--takes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--modes", type=int, default=24)
    p.add_argument("--iterations", type=int, default=40, help="generations of the global search")
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.instrument == "handclaps":
        return fit_claps(a)
    c = shaken.load_config(a.instrument)
    takes = json.loads(a.takes.read_text())
    seen = {}
    for take in takes:
        n = seen[take["pitch"]] = seen.get(take["pitch"], -1)+1
        take.setdefault("held_out", n % 3 == 1)
    audio = [load(t["path"], backtrack=t["pitch"] != 62) for t in takes]
    train = [i for i, t in enumerate(takes) if not t["held_out"]]
    low_sos = HEAD if a.instrument == "tambourine" else LOW
    pt = c["particles"]
    colour_train = [i for i in train if takes[i].get("colour_weight", 1.) > 0] or train
    f, t60, w = resonances([audio[i] for i in colour_train], 2500 if a.instrument == "tambourine" else 1500, 20000, a.modes, .02, .25)
    pt.update(frequencies=f, t60=t60, weights=w)
    if a.instrument == "tambourine":
        names = ["rate", "decay_ms", "friction", "arrest", "ring", "spread_cents", "stroke_ms", "velocity_exponent", "shell_gain"]
    else:
        names = ["rate", "decay_ms", "rest", "ring", "spread_cents", "stroke_ms", "velocity_exponent"]
    # A roll's energy relative to a shake is fitted only when both were recorded.
    if {60, 62} <= {takes[i]["pitch"] for i in train}:
        names.append("roll_level")
    if a.instrument == "tambourine":
        palms = [audio[i] for i in train if takes[i]["pitch"] == 61 and takes[i].get("low_weight", .5) > 0]
        # The head's own ring (150-1500 Hz), before the recordings' room and handling floor.
        hf, ht, hw = resonances(palms, 150, 1500, 6, .02, .25)
        c["head"].update(frequencies=hf, t60=ht, weights=hw)
        names += ["head_gain", "jingle_energy", "palm_ms", "palm_velocity_exponent", "head_ring"]
    else:
        names += ["shell_gain"]
    targets = [features(y, low_sos=low_sos) for y in audio]
    # Start with the objects rattling for a few tenths of a second and settling.
    saved_jitter = (c["hand"]["level_db"], c["hand"]["timing_ms"])
    if a.instrument == "tambourine":
        c["particles"].update(decay_ms=80., friction=.35)
        c["hand"].update(arrest=6., stroke_ms=12., roll_level=.3, level_db=0., timing_ms=0.)
        c["head"].update(jingle_energy=1.5)
    else:
        c["particles"].update(decay_ms=100., rest=.01)
    def start(n):
        if n in ("ring", "head_ring"):
            return 0.
        v = c[PARAMS[n][0]][PARAMS[n][1]]
        return math.log(v) if PARAMS[n][2] else v
    x0 = np.array([start(n) for n in names])
    objective = Objective(names, c, takes, targets, train, low_sos=low_sos)
    bounds = [(math.log(PARAMS[n][3]), math.log(PARAMS[n][4])) if PARAMS[n][2] else PARAMS[n][3:] for n in names]
    # A global search (the loss has many local minima: a short rattle with a long
    # ring can mimic a long rattle with a short one), then a local polish.
    found = differential_evolution(objective, bounds, x0=np.clip(x0, *np.array(bounds).T), maxiter=a.iterations,
                                   popsize=8, tol=1e-3, seed=1, polish=False, workers=-1, updating="deferred", disp=True)
    result = minimize(objective, found.x, method="Nelder-Mead", options=dict(maxiter=600, xatol=1e-3, fatol=1e-3))
    evaluations = found.nfev+result.nfev
    c = apply(result.x, names, c)
    c = equalize(c, objective)
    gain = objective.offset(c)
    def score(indices):
        return float(loss(c, [takes[i] for i in indices], [targets[i] for i in indices], gain, low_sos=low_sos)) if indices else None
    held = [i for i, t in enumerate(takes) if t["held_out"]]
    report = dict(instrument=a.instrument, fitted=names, loss_train=score(train), loss_held_out=score(held),
                  start_loss=objective(x0), evaluations=evaluations, particles=c["particles"], hand=copy.deepcopy(c["hand"]),
                  head=c.get("head"), takes=[dict(path=t["path"], pitch=t["pitch"], velocity=t["velocity"],
                  held_out=t["held_out"], grain=targets[i]["grain"],
                  model_grain=features(render_take(t, c), low_sos=low_sos)["grain"]) for i, t in enumerate(takes)])
    figure(a.out/"figure.png", takes, audio, c, gain, low_sos=low_sos)
    c["hand"]["level_db"], c["hand"]["timing_ms"] = saved_jitter
    report["hand"] = c["hand"]
    (a.out/"report.json").write_text(json.dumps(report, indent=1))
    write_preset(a.out/"preset.toml", c)
    print(json.dumps({k: report[k] for k in ("loss_train", "loss_held_out", "start_loss", "evaluations")}, indent=1))
    return 0


def write_preset(path, c):
    lines = [f'instrument = "{c["instrument"]}"', ""]
    for section in [s for s in ("engine", "hand", "particles", "head") if s in c]:
        lines.append(f"[{section}]")
        for key, value in c[section].items():
            lines.append(f"{key} = {json.dumps(value)}")
        lines.append("")
    path.write_text("\n".join(lines))


def figure(path, takes, audio, c, gain, low_sos=LOW):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import stft
    fig, ax = plt.subplots(len(takes), 3, figsize=(17, 2.6*len(takes)), squeeze=False)
    for row, take, real in zip(ax, takes, audio):
        g = gain[take.get("group", "default")] if isinstance(gain, dict) else gain
        model = render_take(take, c)*10**(g/20)
        for a, y, title in ((row[0], real, f"{Path(take['path']).stem}{' (held out)' if take['held_out'] else ''}"), (row[1], model, f"model: key {take['pitch']}, velocity {take['velocity']}")):
            f, t, z = stft(y, SR, nperseg=1024, noverlap=1024-128)
            P = 20*np.log10(np.abs(z)+1e-9)
            a.pcolormesh(t, f, P, vmin=P.max()-90, vmax=P.max(), shading="auto", cmap="magma")
            a.set(yscale="symlog", ylim=(100, 22000), title=title)
        fr, fm = features(real, low_sos=low_sos), features(model, low_sos=low_sos)
        t = np.arange(len(fr["high"]))*.005
        row[2].plot(t, fr["high"], "k", lw=.8, label=f"recording >1.5 kHz (grain {fr['grain']:.1f} dB)")
        row[2].plot(t, fm["high"], "tab:orange", lw=.8, label=f"model >1.5 kHz (grain {fm['grain']:.1f} dB)")
        row[2].plot(t, fr["low"], "k:", lw=.8, label="recording low")
        row[2].plot(t, fm["low"], ":", c="tab:orange", lw=.8, label="model low")
        top = max(fr["high"].max(), fm["high"].max())
        row[2].set(ylim=(top-80, top+5), xlabel="s", ylabel="dB")
        row[2].legend(fontsize=6)
    plt.tight_layout()
    plt.savefig(path, dpi=80)



CLAP_PARAMS = {  # name: (log-scaled, lower, upper)
    "frequency_hz": (True, 200., 4000.), "q": (True, .5, 30.), "burst_ms": (True, .2, 20.),
    "slap_gain": (True, 1e-3, 100.), "slap_hz": (True, 200., 12000.), "variation_cents": (False, 0., 1200.)}


def clap_onsets(y):
    e = np.sqrt(np.maximum(uniform_filter1d(y**2, 48), 0))
    peaks, _ = find_peaks(e, height=e.max()*.15, distance=int(.15*SR))
    return peaks


def clap_features(y):
    """Mean spectrum (sixth-octave bands, dB re its peak), median 20-dB decay and -10 dB width (ms),
    and the spread (cents) of each clap's third-octave-smoothed spectral peak."""
    edges = 150*2**(np.arange(0, 6.75*6+1)/6)
    specs, t20, rise, peaks = [], [], [], []
    n = 1 << 12
    freqs = np.fft.rfftfreq(n, 1/SR)
    for i in clap_onsets(y):
        seg = y[max(0, i-240):i+int(.025*SR)]
        if len(seg) < n//4:
            continue
        s = np.abs(np.fft.rfft(seg*np.hanning(len(seg)), n))**2
        bands = np.array([s[(freqs >= a) & (freqs < b)].mean() for a, b in zip(edges, edges[1:])])
        specs.append(bands)
        smooth = uniform_filter1d(10*np.log10(bands+1e-20), 2)
        peaks.append(np.sqrt(edges[np.argmax(smooth)]*edges[np.argmax(smooth)+1]))
        env = 10*np.log10(uniform_filter1d(y[i:i+int(.1*SR)]**2, 96)+1e-14)
        # A clap that hasn't fallen 20 dB in the 100-ms window counts as 100 ms.
        below = env < env[0]-20
        t20.append((np.argmax(below) if below.any() else len(env))/SR*1000)
        # How long the clap stays within 10 dB of its peak (1-ms level): one pair of
        # hands, a few ms; a group whose hands land apart, longer.
        level = 10*np.log10(uniform_filter1d(y[max(0, i-int(.04*SR)):i+int(.04*SR)]**2, 48)+1e-14)
        loud = np.flatnonzero(level > level.max()-10)
        rise.append((loud[-1]-loud[0])/SR*1000)
    mean = 10*np.log10(np.mean(specs, axis=0)+1e-20)
    return dict(spectrum=mean-mean.max(), t20=float(np.median(t20)), rise=float(np.median(rise)),
                spread=float(np.std(1200*np.log2(np.array(peaks)/np.median(peaks)))), claps=len(specs))


def clap_take(c, clappers, count=24, period=.4):
    """`count` claps by `clappers` people.

    A lone clapper has the population's own hand (no draw of their own resonance
    or Q), so a fit to one person's claps sets the population's centre."""
    c = copy.deepcopy(c)
    c["claps"]["clappers"] = clappers
    if clappers == 1:
        c["claps"]["spread_cents"] = c["claps"]["q_spread"] = 0.
    rows = [dict(time=.05+i*period, off=.1+i*period, pitch=60, velocity=100) for i in range(count)]
    return shaken.render(rows, .3+count*period, c)


def fit_claps(a):
    c = shaken.load_config("handclaps")
    takes = json.loads(a.takes.read_text())
    for i, take in enumerate(takes):
        take.setdefault("held_out", i % 3 == 1)
        y, sr = sf.read(take["path"], always_2d=True)
        y = y.mean(1)
        take["features"] = clap_features(resample_poly(y, SR, sr) if sr != SR else y)
    solo = [t for t in takes if t["clappers"] == 1 and not t["held_out"]]
    group = [t for t in takes if t["clappers"] > 1 and not t["held_out"]]
    names = list(CLAP_PARAMS)
    k = c["claps"]
    x0 = np.array([math.log(k[n]) if CLAP_PARAMS[n][0] else k[n] for n in names])
    def configure(x):
        trial = copy.deepcopy(c)
        for value, n in zip(x, names):
            log, lo, hi = CLAP_PARAMS[n]
            trial["claps"][n] = float(np.clip(math.exp(value) if log else value, lo, hi))
        trial["claps"]["timing_ms"] = 0.
        return trial
    def solo_loss(trial, group_of):
        m = clap_features(clap_take(trial, 1, count=48))
        total = 0.
        for t in group_of:
            f = t["features"]
            total += np.mean((m["spectrum"]-f["spectrum"])**2)+((m["t20"]-f["t20"])/.5)**2+((m["spread"]-f["spread"])/50)**2
        return total/len(group_of)
    start = simplex(x0, [CLAP_PARAMS[n][0] for n in names], [CLAP_PARAMS[n][2]-CLAP_PARAMS[n][1] for n in names])
    result = minimize(lambda x: solo_loss(configure(x), solo), x0, method="Nelder-Mead",
                      options=dict(maxiter=a.iterations, xatol=1e-3, fatol=1e-3, initial_simplex=start))
    c = configure(result.x)
    # The group's spread in time sets the rise of its claps.
    def group_rise(ms, people):
        trial = copy.deepcopy(c)
        trial["claps"]["timing_ms"] = ms
        return clap_features(clap_take(trial, people))["rise"]
    timings = []
    for t in group:
        grid = np.linspace(0, 25, 26)
        rises = [group_rise(ms, t["clappers"]) for ms in grid]
        timings.append(float(grid[np.argmin(abs(np.array(rises)-t["features"]["rise"]))]))
    c["claps"]["timing_ms"] = float(np.median(timings)) if timings else 8.
    held = [t for t in takes if t["held_out"]]
    model = {people: clap_features(clap_take(c, people)) for people in sorted({t["clappers"] for t in takes})}
    report = dict(instrument="handclaps", claps=c["claps"], solo_loss_train=solo_loss(c, solo) if solo else None,
                  solo_loss_held_out=solo_loss(c, [t for t in held if t["clappers"] == 1]) if any(t["clappers"] == 1 for t in held) else None,
                  group_timings=timings,
                  takes=[dict(path=t["path"], clappers=t["clappers"], held_out=t["held_out"],
                              **{k: t["features"][k] for k in ("t20", "rise", "spread", "claps")},
                              model={k: model[t["clappers"]][k] for k in ("t20", "rise", "spread")}) for t in takes])
    (a.out/"report.json").write_text(json.dumps(report, indent=1))
    lines = ['instrument = "handclaps"', ""]
    for section in ("engine", "claps"):
        lines += [f"[{section}]", *(f"{key} = {json.dumps(v)}" for key, v in c[section].items()), ""]
    (a.out/"preset.toml").write_text("\n".join(lines))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    edges = 150*2**(np.arange(0, 6.75*6+1)/6)
    centres = np.sqrt(edges[1:]*edges[:-1])
    fig, ax = plt.subplots(1, 1, figsize=(9, 5))
    for t in takes:
        ax.plot(centres, t["features"]["spectrum"], "--" if t["held_out"] else "-", lw=.8,
                label=f"{Path(t['path']).stem} ({t['clappers']} people{', held out' if t['held_out'] else ''})")
    for people, m in model.items():
        ax.plot(centres, m["spectrum"], "k", lw=2 if people == 1 else 1, label=f"model, {people} clapper(s)")
    ax.set(xscale="log", xlabel="Hz", ylabel="dB re peak", title="mean clap spectrum", ylim=(-60, 3))
    ax.legend(fontsize=7)
    plt.savefig(a.out/"figure.png", dpi=90, bbox_inches="tight")
    print(json.dumps({k: report[k] for k in ("claps", "solo_loss_train", "solo_loss_held_out", "group_timings")}, indent=1))
    return 0


if __name__ == "__main__":
    main()
