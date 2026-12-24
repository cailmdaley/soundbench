"""Fit a brass or clarinet preset to VSCO 2 Community Edition sustains (CC0) on the CPU.

    git clone --depth 1 https://github.com/sgossner/VSCO-2-CE references/audio/fit/vsco
    uv run python -m soundbench.scripts.models.chamber_fit.wind_fit french-horn \\
        --recordings references/audio/fit/vsco --out build/chamber-fit/french-horn

Hundreds of candidate notes render at once on the renderer's own lip or reed
kernel, so the fit and the playable instrument cannot disagree; the filters
after the bore are applied to the harmonic levels analytically. A Sobol sweep
picks the starts and CMA-ES refines them.

Recorded harmonic levels are band powers averaged over time and over both
microphones: the two are nearly uncorrelated in this room, so summing them to
mono would comb the spectrum. A note's loss is the robust squared difference of
its harmonic levels (dB re total, floored at -60 dB, weighted by level), its
level against the other notes, its pitch, and an onset more than 4 dB under the
steady level 60-110 ms after the tongue. Notes across the compass at velocities
20 and 127 are trained only to speak, and slurs on the clarinet to stay within
6 dB of the steady level. Whole pitches are held out.
"""
import argparse
import json
import math
from pathlib import Path
import re
import time
import numpy as np
import soundfile as sf
import tomli_w
from numba import njit, prange
from scipy.fft import rfft
from scipy.signal import resample_poly
from scipy.stats import qmc
from soundbench.scripts.models import chamber_winds as cw
from soundbench.scripts.models.chamber_fit.features import note_features
from soundbench.scripts.models.chamber_fit.fit import calibrate_tuning, set_level
from soundbench.scripts.models.jax_fit.optimize import batched_cmaes
from soundbench.scripts.models.mallorca_winds import reed_formant

SR = 48000
HARMONICS = 40
FLOOR = -60.0
SEMITONES = {n: i for i, n in enumerate(("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"))}
# Velocity of each recorded dynamic layer, by how many layers the pitch has.
LAYERS = {1: {1: 90}, 2: {1: 32, 3: 112}, 3: {1: 32, 2: 72, 3: 112}, 4: {1: 32, 2: 58, 3: 86, 4: 112}}
# Below `lowcut_hz` a recording's room and stand, not the horn, set the level.
SETS = {
    "trumpet": dict(folder="Brass/Trumpet/sus", compass=(52, 84), held=(57, 67, 77), lowcut_hz=0),
    "french-horn": dict(folder="Brass/F Horn/sus", compass=(41, 77), held=(50, 60, 74), lowcut_hz=135),
    "trombone": dict(folder="Brass/Tenor Trombone/sus", compass=(40, 70), held=(46, 60, 65), lowcut_hz=0),
    "clarinet": dict(folder="Woodwinds/Clarinet/susLong", compass=(50, 84), held=(53, 65, 77), lowcut_hz=0),
}
BRASS_SPACE = {  # name: (low, high, logarithmic)
    "lip_ratio": (.75, 1.02, False), "lip_q": (1.5, 15, True), "zeta": (.05, 2.5, True),
    "bell_hz": (150, 3000, True), "bell_q": (.4, 1.3, False), "bell_gain": (.6, .97, False),
    "steepening": (.02, 12, True), "pressure.0": (.004, .6, True), "pressure.1": (.3, 6, True),
    "pressure_slope": (-1, 1.5, False), "formant_hz": (150, 4000, True), "formant_db": (-12, 14, False),
    "lowpass_hz": (700, 12000, True), "lip_rest": (0, .6, False), "bore_lp_pole": (0, .6, False),
    "radiation_hz": (20, 400, True), "resonance.0": (200, 6000, True), "resonance.1": (-14, 14, False),
    "resonance.2": (.5, 4, True),
}
REED_SPACE = {  # A narrow, strong resonance would suit the pitches on it alone.
    "zeta": (.1, .9, False), "loss_hz": (400, 14000, True), "loss_gain": (.8, .995, False),
    "even_loss_hz": (500, 20000, True), "embouchure": (0, 6, False), "radiation_hz": (50, 4000, True),
    "register_hz": (300, 4000, True), "register_loss": (.05, .95, False), "radiation": (.05, 8, True),
    "pressure.0": (.3, .8, True), "pressure.1": (.4, 1.6, True), "pressure_slope": (-.5, .5, False),
    "formant_hz": (150, 4000, True), "formant_db": (-8, 6, False), "lowpass_hz": (1500, 14000, True),
    "resonance.0": (200, 8000, True), "resonance.1": (-8, 8, False), "resonance.2": (.5, 2, True),
}
NOTE_S, STEADY = .34, int(.2*SR)
NFFT = 1 << 14
LEAD = int(.15*SR)
GROWTH = 80         # per squared octave by which a pitch's brightening from soft to loud misses the recorded one
FADE = round(.0015*SR)   # a slur across the break, as in chamber_winds.across_break
CENTS = 2**(np.arange(-90, 91, 5)/1200)


def hertz(pitch):
    return 440*2**((pitch-69)/12)


# --- Recordings -----------------------------------------------------------

def harmonic_power(x, f0, count=HARMONICS):
    """Power in a narrow band around each harmonic of a steady segment, up to 12 kHz."""
    power = np.abs(np.fft.rfft(x*np.hanning(len(x)), 1 << 17))**2
    step = SR/(1 << 17)
    out = []
    for h in range(1, count+1):
        if h*f0 > 12000:
            break
        half = max(2, int(max(4*SR/len(x), .02*f0*min(h, 6))/step))
        i = int(round(h*f0/step))
        out.append(power[i-half:i+half+1].sum())
    return np.array(out)


def recorded_notes(instrument, recordings):
    spec = SETS[instrument]
    low, high = spec["compass"]
    found = {}
    for path in sorted((Path(recordings)/spec["folder"]).glob("*.wav")):
        name, octave, layer = re.search(r"_([A-G]#?)(\d)_v(\d)", path.name).groups()
        found.setdefault(12*(int(octave)+2) + SEMITONES[name], []).append((int(layer), path))
    rows = []
    for pitch, layers in sorted(found.items()):
        if not low <= pitch <= high:
            continue
        for layer, path in layers:
            x, sr = sf.read(path, always_2d=True)
            if sr != SR:
                g = math.gcd(sr, SR)
                x = resample_poly(x, SR//g, sr//g, axis=0)
            found_f0 = [f["f0"] for f in (note_features(c, SR, hertz(pitch)) for c in x.T) if f]
            if not found_f0:
                continue
            f0 = float(np.median(found_f0))
            energy = np.convolve((x**2).sum(1), np.ones(4800)/4800, "same")
            on = np.flatnonzero(energy > energy.max()/30)
            start = on[0] + int(.2*(on[-1]-on[0]))
            steady = x[start:start+min(int(.5*(on[-1]-on[0])), 3*SR)]
            powers = [harmonic_power(c[q:q+SR//2], f0) for c in steady.T for q in range(0, len(steady)-SR//2, SR//2)]
            power = np.mean([p[:min(map(len, powers))] for p in powers], axis=0)
            rows.append(dict(pitch=pitch, velocity=LAYERS[len(layers)][layer], f0=f0, path=path.name,
                             harmonics=10*np.log10(power/power.sum()), level=10*np.log10(np.mean(steady**2))))
    return rows


def speaking_notes(instrument):
    low, high = SETS[instrument]["compass"]
    rows = [dict(pitch=p, velocity=v, harmonics=None, level=np.nan) for p in range(low, high+1, 6) for v in (20, 127)]
    if instrument == "clarinet":  # Across the break, both ways, and within each register.
        rows += [dict(pitch=p, slurred_from=q, velocity=v, harmonics=None, level=np.nan)
                 for q, p in ((67, 69), (68, 75), (62, 74), (69, 67), (76, 65), (60, 62)) for v in (48, 88)]
    return rows


# --- Batched model --------------------------------------------------------

_lip = njit(fastmath=True)(cw._brass.py_func)
_reed = njit(fastmath=True)(cw._clarinet.py_func)


@njit(parallel=True)
def _lip_notes(delay, lip, mouth, lip_q, zeta, bb, ba, wall, steep, rest, pole, f0, n, noise):
    out = np.zeros((len(delay), n), np.float32)
    for j in prange(len(delay)):
        breath, seed = np.zeros(n), np.zeros(n)
        for i in range(n):
            t = i/48000.0
            breath[i] = mouth[j]*(1-np.exp(-t/.004))*(1+.01*noise[i])
            seed[i] = 3.0*np.exp(-t/.01)*np.sin(2*np.pi*f0[j]*t)
        out[j] = _lip(np.full(n, delay[j]), np.full(n, lip[j]), breath, seed, 48000, lip_q[j], zeta[j],
                      bb[j], ba[j], wall[j], steep[j], rest[j], pole[j])
    return out


@njit(parallel=True)
def _reed_notes(upper, lower, hole_hz, hole_loss, mouth, zeta, gain, pole, even, n, noise):
    """`upper`, `lower` and `hole_hz` hold two fingerings per note. Where they differ, the note is
    slurred from the first, which sounds for LEAD samples that are not returned."""
    out = np.zeros((len(upper), n), np.float32)
    for j in prange(len(upper)):
        lead = LEAD if upper[j, 0] != upper[j, 1] else 0
        breath = np.zeros(n+lead)
        for i in range(n+lead):
            breath[i] = mouth[j]*(1-np.exp(-i/48000.0/.006))
        bore, leaving = np.zeros((3, n+lead)), np.zeros(n+lead)
        for i in range(FADE if lead else 0):
            leaving[lead+i] = .5+.5*np.cos(np.pi*i/FADE)
        for k, pair in enumerate((upper[j], lower[j], hole_hz[j])):
            bore[k, :lead], bore[k, lead:] = pair[0], pair[1]
        out[j] = _reed(bore[0], bore[1], np.full(n+lead, upper[j, 0]), np.full(n+lead, lower[j, 0]), leaving, bore[2], hole_loss[j], breath, .02*noise[:n+lead], 48000, zeta[j],
                       np.array([gain[j], 0.0]), np.array([1.0, -pole[j]]), even[j])[lead:]
    return out


@njit(parallel=True, fastmath=True)
def _harmonics(spectra, f0, ratios, count, step):
    """Pitch by harmonic sum around f0, then power in +-3 bins about each harmonic."""
    n, bins = spectra.shape
    power, ratio, total = np.zeros((n, count)), np.zeros(n), np.zeros(n)
    for j in prange(n):
        best = -1.0
        for g in ratios:
            score = 0.0
            for h in range(1, 7):
                q = h*f0[j]*g/step
                k = int(q)
                if k+1 < bins:
                    score += spectra[j, k]*(1-q+k) + spectra[j, k+1]*(q-k)
            if score > best:
                best, ratio[j] = score, g
        for k in range(bins):
            total[j] += spectra[j, k]**2
        for h in range(1, count+1):
            k = int(h*f0[j]*ratio[j]/step + .5)
            for o in range(-3, 4):
                if 0 <= k+o < bins:
                    power[j, h-1] += spectra[j, k+o]**2
    return power, ratio, total


def space(instrument):
    return REED_SPACE if instrument == "clarinet" else BRASS_SPACE


def bounds(instrument):
    return np.array([[math.log(lo), math.log(hi)] if log else [lo, hi] for lo, hi, log in space(instrument).values()])


def decode(x, instrument):
    return {k: math.exp(v) if log else float(v) for (k, (_, _, log)), v in zip(space(instrument).items(), x)}


def encode(c, instrument):
    x = []
    for key, (lo, hi, log) in space(instrument).items():
        name, _, index = key.partition(".")
        value = min(max(c[name][int(index)] if index else c.get(name, lo), lo), hi)
        x.append(math.log(value) if log else value)
    return np.array(x)


def peak_gain(hz, db, q, f):
    b, a = reed_formant(hz, db, SR, q)
    z = np.exp(-2j*np.pi*f/SR)
    return np.abs((b[0]+b[1]*z+b[2]*z*z)/(a[0]+a[1]*z+a[2]*z*z))


def output_gain(p, f):
    """Gain of the renderer's filters after the bore."""
    lowpass = (np.tan(np.pi*np.minimum(f, 23000)/SR)/np.tan(np.pi*p["lowpass_hz"]/SR))**6
    gain = (peak_gain(p["formant_hz"], p["formant_db"], 1.2, f)
            * peak_gain(p["resonance.0"], p["resonance.1"], p["resonance.2"], f) / np.sqrt(1+lowpass))
    if "radiation" in p:
        k = np.tan(np.pi*np.minimum(f, 23000)/SR)/np.tan(np.pi*p["loss_hz"]/SR)
        return gain*np.abs(1 + p["radiation"]*1j*k/(1+1j*k))/np.sqrt(1+(p["radiation_hz"]/f)**2)
    return gain/np.sqrt(1+(p["radiation_hz"]/f)**4)


def blowing_pressure(p, velocity, f0):
    soft, loud = p["pressure.0"], p["pressure.1"]
    return soft*max(loud/soft, 1.01)**(velocity/127)*(f0/440)**p["pressure_slope"]


def oscillate(params, notes, instrument, n):
    """Every note of every candidate at the mouth of the bore, before the output filters."""
    count = len(notes)
    lane = lambda key: np.repeat([p[key] for p in params], count)
    f0 = np.tile([hertz(r["pitch"]) for r in notes], len(params))
    velocity = np.array([r["velocity"] for r in notes])
    mouth = np.concatenate([blowing_pressure(p, velocity, f0[:count]) for p in params])
    noise = np.random.default_rng(1).standard_normal(n+LEAD)
    if instrument == "clarinet":
        fingerings = [(r.get("slurred_from", r["pitch"]), r["pitch"]) for r in notes]
        hz = np.array([[hertz(q) for q in pair] for pair in fingerings])
        mode = np.array([[cw.fingering(instrument, q)[0] for q in pair] for pair in fingerings])
        pole = np.exp(-2*np.pi*lane("loss_hz")/SR)
        even = np.stack([cw.even_loss(p["even_loss_hz"], SR) for p in params])
        loop = np.concatenate([cw.phase_delay([1-g], [1, -g], hz.ravel(), SR).reshape(hz.shape) for g in pole[::count]])
        hz, mode = np.tile(hz, (len(params), 1)), np.tile(mode, (len(params), 1))
        one_way = SR*mode/(4*hz) - loop/2 - even.shape[1]//2/2
        upper = np.where(mode > 1, SR/(4*hz), np.minimum(.95*one_way, SR/1846))
        return f0, _reed_notes(upper, one_way-upper, np.where(mode > 1, lane("register_hz")[:, None], 0.0),
                               lane("register_loss"), mouth, lane("zeta"), lane("loss_gain")*(1-pole), pole,
                               np.repeat(even, count, 0), n, noise)
    mode = np.tile([cw.fingering(instrument, r["pitch"])[0] for r in notes], len(params))
    bells = [cw.bell(p, SR) for p in params]
    loop = np.concatenate([
        cw.phase_delay(b, a, f0[:count], SR) + cw.phase_delay([1, -1], [1, -.9985], f0[:count], SR)
        + cw.phase_delay([1-p["bore_lp_pole"]], [1, -p["bore_lp_pole"]], f0[:count], SR)
        for (b, a), p in zip(bells, params)])
    return f0, _lip_notes(SR*mode/f0 - loop, f0*lane("lip_ratio"), mouth, lane("lip_q"), lane("zeta"),
                          np.repeat([b for b, _ in bells], count, 0), np.repeat([a for _, a in bells], count, 0),
                          lane("bell_gain"), lane("steepening"), lane("lip_rest"), lane("bore_lp_pole"), f0, n, noise)


def centroid_octaves(harmonics):
    power = 10**(harmonics/10)
    return math.log2((power*np.arange(1, len(power)+1)).sum()/power.sum())


def losses(candidates, notes, instrument):
    params = [decode(x, instrument) for x in candidates]
    count = len(notes)
    f0, y = oscillate(params, notes, instrument, int(NOTE_S*SR))
    velocity = np.array([note["velocity"] for note in notes])
    y = np.nan_to_num(y, posinf=0, neginf=0)
    steady = y[:, -STEADY:]
    onset = 10*np.log10((y[:, int(.06*SR):int(.11*SR)]**2).mean(1)/((steady**2).mean(1)+1e-20) + 1e-9)
    early = y[:, :int(.08*SR)].reshape(len(y), 8, -1)
    slur = 10*np.log10((early**2).mean(2).min(1)/((steady**2).mean(1)+1e-20) + 1e-9)
    spectra = np.abs(rfft((steady*np.hanning(STEADY)).astype(np.float32), NFFT, axis=1))
    power, ratio, total = _harmonics(spectra, f0, CENTS, HARMONICS, SR/NFFT)
    cents, tonal = np.abs(1200*np.log2(ratio)), power.sum(1)/(total+1e-20)
    lowcut = SETS[instrument]["lowcut_hz"]
    out = []
    for i, p in enumerate(params):
        fits, levels, brightness = [], np.full(count, np.nan), {}
        grip = (blowing_pressure(p, velocity, f0[:count])/p["pressure.1"])**p.get("embouchure", 0.0)
        for j, r in enumerate(notes):
            q = i*count + j
            spoke = tonal[q] > .9 and cents[q] < 80
            control = min(3*max(0, -onset[q]-4), 60) + .01*max(0, cents[q]-35)**2
            if "slurred_from" in r:
                control += 30*max(0, -slur[q]-6)
            if r["harmonics"] is None:
                fits.append(.3*control if spoke else 100.0)
                continue
            k = len(r["harmonics"])
            f = np.arange(1, k+1)*f0[q]
            radiated = power[q, :k]*output_gain(p, f)**2*grip[j]**2
            if not spoke or not radiated.sum() > 1e-9:
                fits.append(300.0)
                continue
            real = np.maximum(r["harmonics"], FLOOR)
            model = np.maximum(10*np.log10(radiated/radiated.sum()+1e-12), FLOOR)
            weight = np.clip((np.maximum(real, model)-FLOOR)/35, .08, 1)*(f > lowcut)
            gap = np.abs(real-model)
            fits.append((weight*np.where(gap < 8, gap**2, 16*gap-64)).sum()/weight.sum() + control)
            levels[j] = r["level"] - 10*np.log10(radiated.sum())
            brightness.setdefault(r["pitch"], []).append((r["velocity"], centroid_octaves(model) - centroid_octaves(real)))
        level = np.minimum(.5*(levels-np.nanmedian(levels))**2, 100) if np.isfinite(levels).any() else np.zeros(count)
        growth = [max(row)[1]-min(row)[1] for row in brightness.values() if len(row) > 1]
        out.append(np.mean(fits) + np.nansum(level)/count + (GROWTH*np.mean(np.square(growth)) if growth else 0))
    return np.array(out)


# --- Fit ------------------------------------------------------------------

def configure(base, params, compass):
    c = {k: v for k, v in base.items() if k != "gesture"}
    c.update(compass=list(compass), pressure=[0.0, 0.0], resonance=[0.0, 0.0, 0.0],
             tuning_cents=[0.0]*(compass[1]-compass[0]+1))
    if "bell_hz" in params:
        c.update(bell_highpass=False, attack_s=.004, mute=[])
    for name, value in params.items():
        key, _, index = name.partition(".")
        if index:
            c[key][int(index)] = round(value, 4)
        else:
            c[key] = round(value, 4)
    return c


def compare(c, instrument, notes):
    """Level-weighted rms harmonic error in dB of each note, through the real renderer."""
    rows = []
    for r in notes:
        x = cw.render([dict(time=.05, off=1.25, pitch=r["pitch"], velocity=r["velocity"])], 1.5, c, instrument)
        f = note_features(x, SR, hertz(r["pitch"]))
        error = None
        if f is not None:
            power = np.mean([harmonic_power(x[a:a+SR//2], f["f0"]) for a in (19200, 28800)], axis=0)
            k = min(len(power), len(r["harmonics"]), 24)
            real = np.maximum(r["harmonics"][:k], -50)
            model = np.maximum(10*np.log10(power[:k]/power.sum()+1e-12), -50)
            w = np.clip((np.maximum(real, model)+50)/30, .05, 1)
            w = w*(np.arange(1, k+1)*r["f0"] > SETS[instrument]["lowcut_hz"])
            error = float(math.sqrt((w*(real-model)**2).sum()/w.sum()))
        rows.append(dict(pitch=r["pitch"], velocity=r["velocity"], held_out=r["pitch"] in SETS[instrument]["held"], error_db=error))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("instrument", choices=SETS)
    ap.add_argument("--recordings", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seconds", type=float, default=600)
    ap.add_argument("--generations", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--start", type=Path, help="preset to search from before the best of a sweep of the whole space")
    args = ap.parse_args()
    notes = recorded_notes(args.instrument, args.recordings)
    held = SETS[args.instrument]["held"]
    train = [r for r in notes if r["pitch"] not in held] + speaking_notes(args.instrument)
    objective = lambda x: losses(x, train, args.instrument)
    start = time.time()
    box = bounds(args.instrument)
    sweep = qmc.scale(qmc.Sobol(len(box), seed=args.seed).random(512), *box.T)
    order = sweep[np.argsort(np.concatenate([objective(sweep[i:i+32]) for i in range(0, 512, 32)]))]
    if args.start:
        order = np.concatenate([[encode(cw.load_config(args.instrument, args.start), args.instrument)], order])
    best = (np.inf, None)
    for k, x0 in enumerate(order):
        x, value, _, _ = batched_cmaes(objective, box, x0, sigma0=.18, popsize=32, generations=args.generations,
                                       batch_size=32, seed=args.seed+k)
        print(f"start {k+1}: train {value:.1f}, held out {losses(x[None], [r for r in notes if r['pitch'] in held], args.instrument)[0]:.1f}, "
              f"{time.time()-start:.0f} s", flush=True)
        best = min(best, (value, x.tolist()))
        if time.time()-start > args.seconds:
            break
    c = configure(cw.load_config(args.instrument), decode(best[1], args.instrument), SETS[args.instrument]["compass"])
    c = set_level(calibrate_tuning(c, args.instrument), args.instrument)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"preset.toml").write_text(tomli_w.dumps(c))
    rows = compare(c, args.instrument, notes)
    (args.out/"report.json").write_text(json.dumps(rows, indent=1)+"\n")
    for name, flag in (("trained", False), ("held out", True)):
        errors = [r["error_db"] for r in rows if r["held_out"] == flag and r["error_db"] is not None]
        print(f"{name}: {np.mean(errors):.1f} dB per harmonic over {len(errors)} notes")


if __name__ == "__main__":
    main()
