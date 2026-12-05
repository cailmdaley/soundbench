"""Fit a glockenspiel or celesta preset to isolated recorded notes.

    uv run soundbench fit-bars celesta --notes notes.json --out build/celesta-fit

`notes.json` lists {"path", "pitch"} for local recordings of single struck
notes at one dynamic. A note marked "held_out" is held out of the fit;
unmarked, every third note by pitch is. For
each note the fitter measures the spectral peaks of its first 150 ms (ratio
to the fundamental, level relative to it) and each peak's decay. Peaks are
linked across neighbouring notes into branches, and the strongest branches
become the model's partials, each sounding over the pitches where it was
measured (three semitones beyond). The fit then sets the branch laws (a shared
Timoshenko shear with each branch's base ratio and power-law exponent; a
level line per branch), the fundamental's and partials' loss laws, and the
click's level. It writes preset.toml, report.json and figure.png; a note's
measured partials that belong to no kept branch are reported, not fitted.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.optimize import least_squares
from scipy.signal import find_peaks, resample_poly, stft
from scipy.signal.windows import blackmanharris

from soundbench.scripts.models import bars
from soundbench.scripts.paths import preset_path

SR = 48000


def load(path):
    y, sr = sf.read(path, always_2d=True)
    y = y.mean(1)
    if sr != SR:
        y = resample_poly(y, SR, sr)
    frames = np.sqrt(np.convolve(y**2, np.ones(48)/48, "same"))
    onset = int(np.flatnonzero(frames > frames.max()*10**(-30/20))[0])
    return y[max(0, onset-48):]


def measure(y, pitch, floor_db=-50):
    """Peaks of the first 150 ms: ratio, level re the fundamental, decay dB/s (None if unmeasurable)."""
    nominal = 440*2**((pitch-69)/12)
    head = y[96:96+int(.15*SR)]
    n = 1 << 18
    spectrum = np.abs(np.fft.rfft(head*np.hanning(len(head)), n))
    freqs = np.fft.rfftfreq(n, 1/SR)
    db = 20*np.log10(spectrum+1e-30)
    near = (freqs > nominal*2**(-1/12)) & (freqs < nominal*2**(1/12))
    i1 = np.flatnonzero(near)[np.argmax(db[near])]
    peaks, _ = find_peaks(db, height=db[i1]+floor_db, distance=int(.03*nominal/freqs[1]))
    f_stft, t_stft, z = stft(y, SR, nperseg=4096, noverlap=4096-256)
    power = 20*np.log10(np.abs(z)+1e-12)
    noise = np.median(power[:, -max(4, power.shape[1]//8):], axis=1)
    rows = []
    for i in sorted(set(peaks) | {i1}):
        if freqs[i] < nominal*2**(-1/12) or freqs[i] > .45*SR:
            continue
        a, b, c = db[i-1:i+2]
        f = freqs[i]+.5*(a-c)/(a-2*b+c)*freqs[1]
        j = int(np.argmin(abs(f_stft-f)))
        track = power[max(0, j-1):j+2].max(0)
        start = int(np.searchsorted(t_stft, .03))
        end = start
        while end < len(track) and track[end] > noise[j]+10:
            end += 1
        decay = float(-np.polyfit(t_stft[start:end], track[start:end], 1)[0]) if end-start >= 6 else None
        rows.append(dict(hz=float(f), level_db=float(b-db[i1]), decay_db_s=decay, fundamental=bool(i == i1),
                         span=float(t_stft[end-1]-t_stft[start]) if end > start else 0.))
    f1 = next(r["hz"] for r in rows if r["fundamental"])
    # A windowed peak is a partial's mean amplitude over the window; the model
    # needs its amplitude at the strike, so a fast partial's level comes back up
    # by what it lost decaying through the window, relative to the fundamental.
    window = np.hanning(len(head))
    t = (96+np.arange(len(head)))/SR
    def lost(decay):
        return 20*np.log10(np.sum(window*10**(-(decay or 0.)*t/20))/np.sum(window))
    fundamental = next(r for r in rows if r["fundamental"])["decay_db_s"]
    for r in rows:
        r["ratio"] = r["hz"]/f1
        r["level_db"] += lost(fundamental)-lost(r["decay_db_s"])
    return f1, rows


def link_branches(notes, tolerance=.05, gap=4):
    """Join peaks of neighbouring notes whose ratios continue one another into branches.

    Notes go up the compass; each note's peaks, strongest first, extend the
    branch whose recent trend (a line through its last few points) they lie
    closest to, one peak per branch per note.
    """
    branches = []
    for note in notes:
        taken = set()
        for r in sorted(note["peaks"], key=lambda r: -r["level_db"]):
            if r["fundamental"] or r["ratio"] < 1.15:
                continue
            here = math.log(r["ratio"])
            best, distance = None, tolerance
            for b, branch in enumerate(branches):
                if b in taken or note["pitch"]-branch[-1][0] > gap:
                    continue
                recent = branch[-4:]
                if len(recent) > 1:
                    slope, icept = np.polyfit([q[0] for q in recent], [q[1] for q in recent], 1)
                    guess = icept+slope*note["pitch"]
                else:
                    guess = recent[-1][1]
                if abs(here-guess) < distance:
                    best, distance = b, abs(here-guess)
            if best is None:
                branches.append([])
                best = len(branches)-1
            branches[best].append((note["pitch"], here, 10**(r["level_db"]/20)))
            taken.add(best)
            r["branch"] = best
    return branches


def unpack(x, k):
    return dict(shear=x[0], R=x[1:1+k], e=x[1+k:1+2*k])


def ratio_law(f1, shear, R, e):
    x = f1/1000
    return R*x**(-e)/np.sqrt(1+shear*x*(R-1))


def decay_law(f, sigma0, a, p):
    return sigma0+a*(f/1000)**p


def fit_decay(f, d):
    f, d = np.asarray(f), np.asarray(d)
    res = least_squares(lambda q: np.log(decay_law(f, *q))-np.log(d), [1., 5., 1.],
                        bounds=([0, 0, -1], [200, 2000, 4]), loss="soft_l1")
    return [float(v) for v in res.x]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("instrument", choices=sorted(bars.COMPASS))
    p.add_argument("--notes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--branches", type=int, default=6, help="Partials to keep beside the fundamental")
    p.add_argument("--floor-db", type=float, default=-50, help="Weakest peak measured, dB re the fundamental")
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    c = copy.deepcopy(bars.load_config(a.instrument))
    notes = sorted(json.loads(a.notes.read_text()), key=lambda n: n["pitch"])
    for i, note in enumerate(notes):
        note["f1"], note["peaks"] = measure(load(note["path"]), note["pitch"], a.floor_db)
        note.setdefault("held_out", i % 3 == 1)
    # A take with several times the usual number of peaks carries noise (an action thump, a room sound).
    usual = np.median([len(n["peaks"]) for n in notes if not n["held_out"]])
    for n in notes:
        n["noisy"] = bool(len(n["peaks"]) > 3*usual)
    train = [n for n in notes if not n["held_out"] and not n["noisy"]]
    branches = link_branches(train)
    # Keep the branches that span the compass and carry the most energy.
    spans = [b for b in range(len(branches)) if len(branches[b]) >= 4 and branches[b][-1][0]-branches[b][0][0] >= 8]
    spans = sorted(spans, key=lambda b: -sum(q[2] for q in branches[b]))
    kept = []
    for b in spans:
        # A branch that retraces a stronger one (a split doublet) adds nothing.
        here = dict((q[0], q[1]) for q in branches[b])
        if all(np.median([abs(here[p]-l) for p, l, _ in branches[o] if p in here] or [1]) > .04 for o in kept):
            kept.append(b)
        if len(kept) == a.branches:
            break
    kept = sorted(kept, key=lambda b: np.mean([q[1] for q in branches[b]]))
    k = len(kept)
    pts = [(n["f1"], kept.index(r["branch"]), r) for n in train for r in n["peaks"] if r.get("branch") in kept]
    f1s = np.array([q[0] for q in pts]); idx = np.array([q[1] for q in pts]); ratios = np.array([q[2]["ratio"] for q in pts])
    x0 = np.r_[.05, [math.exp(np.mean([q[1] for q in branches[b]])) for b in kept], np.zeros(k)]
    lo = np.r_[0, np.full(k, 1.05), np.full(k, -.5)]
    hi = np.r_[2, np.full(k, 40.), np.full(k, 1.)]
    res = least_squares(lambda x: 1200*np.log2(ratio_law(f1s, x[0], x[1:1+k][idx], x[1+k:][idx])/ratios),
                        np.clip(x0, lo, hi), bounds=(lo, hi), loss="soft_l1", f_scale=20)
    law = unpack(res.x, k)
    levels, slopes, decays, decay_slopes = [], [], [], []
    for j in range(k):
        sel = idx == j
        xx = np.log2(f1s[sel]/1000)
        yy = np.array([q[2]["level_db"] for q in pts])[sel]
        slope, level = np.polyfit(xx, yy, 1)
        # A contact and a radiator tilt a partial by at most 12 dB per octave of the bar.
        slope = float(np.clip(slope, -12, 12)); level = float(np.mean(yy-slope*xx))
        levels.append(level); slopes.append(slope)
        members = [(math.log2(q[0]/1000), q[2]["decay_db_s"]) for q in pts
                   if q[1] == j and q[2]["decay_db_s"] and q[2]["decay_db_s"] > 0 and q[2]["span"] >= .1]
        if len(members) >= 3:
            q_, d_ = np.polyfit([m[0] for m in members], [math.log2(m[1]) for m in members], 1)
            q_ = float(np.clip(q_, -1, 2)); d_ = float(np.mean([math.log2(m[1])-q_*m[0] for m in members]))
            decays.append(float(2**d_)); decay_slopes.append(q_)
        else:
            decays.append(float(np.median([m[1] for m in members]) if members else 60.)); decay_slopes.append(0.)
    fund = [(n["f1"], r["decay_db_s"]) for n in train for r in n["peaks"] if r["fundamental"] and r["decay_db_s"]]
    fd = fit_decay(*zip(*fund))
    bar = c["bar"]
    bar.update(shear=float(law["shear"]), ratios=[float(v) for v in law["R"]], ratio_exponents=[float(v) for v in law["e"]],
               levels_db=levels, level_slopes_db=slopes, decays_db=decays, decay_slopes=decay_slopes,
               fundamental_sigma0=fd[0], fundamental_decay=fd[1], fundamental_exponent=fd[2],
               # A branch sounds where it was measured, and up to three semitones (the
               # held-out spacing) beyond its outermost notes.
               lowest=[max(bars.COMPASS[a.instrument][0], branches[b][0][0]-3) for b in kept],
               highest=[min(bars.COMPASS[a.instrument][1], branches[b][-1][0]+3) for b in kept])
    fit_click(train, c)
    evaluate(notes, c)
    def summary(group):
        e = [r for n in group for r in n["errors"]]
        def rms(key):
            v = [r[key] for r in e if r.get(key) is not None]
            return float(np.sqrt(np.mean(np.square(v)))) if v else None
        return dict(notes=len(group), partials_found=sum(1 for r in e if r["mode"] and "cents" in r),
                    partials_missing=sum(1 for r in e if r.get("missing")), ratio_cents=rms("cents"),
                    level_db=rms("level_err"), decay_db_s=rms("decay_err"), fundamental_decay_db_s=rms("fundamental_decay_err"))
    report = dict(instrument=a.instrument, branches=k, train=summary(train), held_out=summary([n for n in notes if n["held_out"] and not n["noisy"]]),
                  noisy=[n["pitch"] for n in notes if n["noisy"]],
                  bar=bar, notes=notes)
    for n in notes:
        for r in n["peaks"]:
            r.pop("branch", None)
    (a.out/"report.json").write_text(json.dumps(report, indent=1))
    write_preset(a.out/"preset.toml", c)
    figure(a.out/"figure.png", notes, c)
    triptych(a.out/"held-out.png", [n for n in notes if n["held_out"] and not n["noisy"]], c)
    print(json.dumps({kk: report[kk] for kk in ("branches", "train", "held_out")}, indent=1))
    return 0


def click_features(y, f1, hz, frame=.01, frames=15):
    """The onset's broadband energy above the late noise floor, partial lines removed.

    A frame's excess is its median bin over the band times the band's bin count,
    so a recording's weak partials that were never measured as peaks don't count
    as click. Returns each 10-ms frame's excess energy above 500 Hz over the first 150 ms
    (dB re the fundamental's energy in its first second) and the first frame's
    centroid. The click's level is matched over the first 60 ms.
    """
    n = 1 << 14
    freqs = np.fft.rfftfreq(n, 1/SR)
    # Above room rumble.
    keep = (freqs > 500) & (freqs < 20000)
    for f in hz:
        # Blackman-Harris side lobes sit 92 dB down; its main lobe spans four bins.
        keep &= abs(freqs-f) > max(4/frame, .015*f)
    w = int(frame*SR)
    window = blackmanharris(w)
    def band(seg):
        return np.abs(np.fft.rfft(seg*window, n))**2
    floor = np.mean([band(y[i:i+w]) for i in range(int(.6*SR), int(.9*SR), w)], axis=0)
    first = y[:SR]
    full = np.abs(np.fft.rfft(first*np.hanning(len(first)), 1 << 18))**2
    ff = np.fft.rfftfreq(1 << 18, 1/SR)
    fund = full[abs(ff-f1) < .02*f1].sum()*w/len(first)*n/(1 << 18)
    excess, centroid = [], None
    for i in range(frames):
        e = np.maximum(band(y[i*w:(i+1)*w])-floor, 0)[keep]
        excess.append(10*np.log10(np.median(e)*len(e)/fund+1e-12))
        if i == 0:
            centroid = float(np.sum(freqs[keep]*e)/max(e.sum(), 1e-30))
    return np.array(excess), centroid


def fit_click(notes, c):
    """Set the click's level, duration and corner to the recordings' onset noise.

    The 10-ms frames can't resolve a click shorter than about 2 ms (the next
    frame holds only modal leakage), and the centroid above 500 Hz barely moves
    with a corner below 500 Hz: a fit that ends at either limit has measured the
    click's energy, not its shape."""
    m = c["mallet"]
    cfg = {**c, "bar": {**c["bar"], "tuning_cents": 0.}}
    reals = []
    for n in notes:
        reals.append(click_features(load(n["path"])[:SR], n["f1"], [r["hz"] for r in n["peaks"]]))
    slopes = []
    for excess, _ in reals:
        # The fall from the loudest early frame to the next, in dB per second.
        top = int(np.argmax(excess[:4]))
        slopes.append((excess[top]-excess[top+1])/.01)
    # Energy falls 20 log10(e)/tau = 8.686/tau dB per second for an amplitude time constant tau.
    m["click_ms"] = float(np.clip(1000*8.686/max(np.median(slopes), 1.), .5, 60))
    for _ in range(3):
        dl, ratio = [], []
        for n, (real, rc) in zip(notes, reals):
            # Onset at sample 48, as load() places the recording's.
            model = np.r_[np.zeros(48), bars.strike(n["pitch"], bars.REFERENCE_VELOCITY, SR-48, cfg, np.random.default_rng(1))]
            hz = list(bars.partials(n["pitch"], cfg)[0])
            me, mc = click_features(model, hz[0], hz)
            dl.append(10*np.log10(np.sum(10**(real[:6]/10))/np.sum(10**(me[:6]/10))))
            ratio.append(rc/mc)
        m["click_db"] = float(m["click_db"]+np.median(dl))
        m["click_hz"] = float(np.clip(m["click_hz"]*np.median(ratio), 300, 18000))
    return c


def evaluate(notes, c):
    """Each note's errors: the strongest measured peak within 5% of each model partial."""
    for n in notes:
        f, t60, amp = bars.partials(n["pitch"], {**c, "bar": {**c["bar"], "tuning_cents": 0.}})
        f = f*n["f1"]/f[0]
        rows = []
        fund = next(r for r in n["peaks"] if r["fundamental"])
        if fund["decay_db_s"]:
            rows.append(dict(mode=0, fundamental_decay_err=60/t60[0]-fund["decay_db_s"]))
        for m in range(1, len(f)):
            near = [r for r in n["peaks"] if not r["fundamental"] and abs(math.log(r["hz"]/f[m])) < .05]
            if not near:
                rows.append(dict(mode=m, missing=True, model_db=float(20*math.log10(amp[m]))))
                continue
            r = max(near, key=lambda r: r["level_db"])
            rows.append(dict(mode=m, cents=1200*math.log2(f[m]/r["hz"]), level_err=20*math.log10(amp[m])-r["level_db"],
                             decay_err=(60/t60[m]-r["decay_db_s"]) if r["decay_db_s"] else None))
        n["errors"] = rows
        n["model"] = dict(hz=f.tolist(), t60=t60.tolist(), db=(20*np.log10(amp)).tolist())


def write_preset(path, c):
    lines = [f'instrument = "{c["instrument"]}"', ""]
    for section in ("engine", "bar", "mallet", "damper"):
        lines.append(f"[{section}]")
        for key, value in c[section].items():
            lines.append(f"{key} = {json.dumps(value)}")
        lines.append("")
    path.write_text("\n".join(lines))


def figure(path, notes, c):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    colours = plt.cm.tab10.colors
    for n in notes:
        hollow = dict(facecolors="none") if n["held_out"] else {}
        for r in n["peaks"]:
            if not r["fundamental"]:
                ax[0].scatter(n["pitch"], r["ratio"], s=6, c="0.75")
        model = n["model"]
        fund = next(r for r in n["peaks"] if r["fundamental"])
        if fund["decay_db_s"]:
            ax[2].scatter(n["pitch"], fund["decay_db_s"], s=14, edgecolors="k", **({"c": "k"} if not hollow else hollow))
        ax[2].scatter(n["pitch"], 60/model["t60"][0], marker="_", c="k", s=80)
        for m, e in enumerate(n["errors"]):
            mode = e["mode"]
            if not mode:
                continue
            col = colours[(mode-1) % 10]
            ratio = model["hz"][mode]/model["hz"][0]
            ax[0].scatter(n["pitch"], ratio, marker="_", c=[col], s=80)
            ax[1].scatter(n["pitch"], model["db"][mode], marker="_", c=[col], s=80)
            ax[2].scatter(n["pitch"], 60/model["t60"][mode], marker="_", c=[col], s=80)
            if "cents" in e:
                kw = dict(edgecolors=[col], s=16, **(hollow or {"c": [col]}))
                ax[0].scatter(n["pitch"], ratio*2**(-e["cents"]/1200), **kw)
                ax[1].scatter(n["pitch"], model["db"][mode]-e["level_err"], **kw)
                if e["decay_err"] is not None:
                    ax[2].scatter(n["pitch"], 60/model["t60"][mode]-e["decay_err"], **kw)
    ax[0].set(yscale="log", xlabel="MIDI", ylabel="partial / fundamental", title="ratio (grey: every peak; colour: matched; hollow: held out; bars: model)")
    ax[1].set(xlabel="MIDI", ylabel="dB re fundamental at the strike", title="partial levels")
    ax[2].set(yscale="log", xlabel="MIDI", ylabel="decay dB/s", title="decay (black: fundamental)")
    plt.tight_layout()
    plt.savefig(path, dpi=100)


def triptych(path, notes, c, count=4):
    """Held-out notes: the recording's spectrogram, the model's, and their spectra early and late."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    chosen = [notes[round(i)] for i in np.linspace(0, len(notes)-1, min(count, len(notes)))]
    fig, ax = plt.subplots(len(chosen), 3, figsize=(17, 3.2*len(chosen)), squeeze=False)
    for row, n in zip(ax, chosen):
        real = load(n["path"])[:int(2.5*SR)]
        cfg = {**c, "bar": {**c["bar"], "tuning_cents": 0.}}
        model = bars.strike(n["pitch"], bars.REFERENCE_VELOCITY, len(real), cfg, np.random.default_rng(0))
        model = np.r_[np.zeros(48), model[:len(real)-48]]
        # Match the fundamental's level over the first second.
        f1 = n["f1"]
        def fundamental(y):
            seg = y[:SR]*np.hanning(SR)
            spec = np.abs(np.fft.rfft(seg, 1 << 18)); freqs = np.fft.rfftfreq(1 << 18, 1/SR)
            band = abs(freqs-f1) < f1*.02
            return spec[band].max()
        model *= fundamental(real)/fundamental(model)
        for a, y, title in ((row[0], real, f"recording, MIDI {n['pitch']} (held out)"), (row[1], model, "model")):
            f, t, z = stft(y, SR, nperseg=2048, noverlap=2048-256)
            P = 20*np.log10(np.abs(z)+1e-9)
            a.pcolormesh(t, f, P-P.max(), vmin=-90, vmax=0, shading="auto", cmap="magma")
            a.set(yscale="symlog", ylim=(200, 22000), title=title)
        for (lo, hi), style in (((0, .15), "-"), ((.5, 1.0), ":")):
            for y, colour, label in ((real, "k", "recording"), (model, "tab:orange", "model")):
                seg = y[int(lo*SR):int(hi*SR)]
                spec = 20*np.log10(np.abs(np.fft.rfft(seg*np.hanning(len(seg))))+1e-9)
                row[2].plot(np.fft.rfftfreq(len(seg), 1/SR), spec, style, c=colour, lw=.7, label=f"{label} {lo}–{hi} s")
        row[2].set(xscale="log", xlim=(200, 22000), ylim=(spec.max()-110, spec.max()+30), xlabel="Hz", ylabel="dB")
        row[2].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(path, dpi=90)
