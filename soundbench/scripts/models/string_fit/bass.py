"""Fit the electric bass to directly recorded notes of a Squier Jazz Bass (CC0).

    git clone --depth 1 https://github.com/sfzinstruments/karoryfer.growlybass references/audio/fit/growlybass
    uv run python -m soundbench.scripts.models.string_fit.bass \\
        --recordings references/audio/fit/growlybass --out build/string-fit/bass

Growlybass is roundwound, fingered and recorded direct with both pickups and
every knob full up, so nothing but the string, finger and pickups shapes it.
About half of its files were pitch-corrected by resynthesis, which leaves their
partials exactly harmonic; those are left out. The stretch of the other files'
partials also says which string each was played on, since the stiffness of a
string grows by a fixed ratio at every fret.

Three independent parts are fitted: each string's damping against frequency,
its dispersion, and then the finger, pickups and pickup circuit together from
the starting levels of the partials. All use the engine's transfer functions,
so a candidate costs no rendering. Whole pitches are held out.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import re
import numpy as np
import tomli_w
from scipy.optimize import least_squares, minimize_scalar
from scipy.stats import qmc
from scipy.signal import freqz, sosfreqz
from soundbench.scripts.models import electric_bass as eb
from soundbench.scripts.models.jax_fit.optimize import batched_cmaes
from soundbench.scripts.models.string_fit.partials import LEVEL_AT, SR, load, measure
from soundbench.scripts.models.string_loss import design_loss

NOTES = {"c": 0, "db": 1, "d": 2, "eb": 3, "e": 4, "f": 5, "gb": 6, "g": 7, "ab": 8, "a": 9, "bb": 10, "b": 11}
FORCE = {"pp": 0, "p": 1, "f": 2, "ff": 3}
HELD = (30, 45, 51, 57)
NATURAL = 4e-5   # stiffness below this marks a resynthesized file
# Stiffness of each open string, high to low, read from the natural files.
OPEN_STIFFNESS = (2.45e-5, 3.6e-5, 5.4e-5, 7.7e-5)
KNOTS = [40.0, 100.0, 200.0, 400.0, 800.0, 1600.0, 3200.0, 6400.0, 24000.0]
# The dips in the notes' partials fall at the same distances along the string on
# every pitch, and place the two pickups 2.6 and 6.2 inches from the bridge, a
# Jazz Bass's 3.6-inch spacing. Their ranges stay near that. The finger leaves
# hardly any dips of its own, so how deep they are is fitted with its place.
SPACE = {
    "softest": (.15, .7, False),
    "position": (.05, .2, False), "pluck_comb": (0, 1, False), "finger_ms": (.05, 6, True), "lowpass_hz": (300, 12000, True),
    "velocity_corner_exponent": (0, 3, False), "velocity_exponent": (.3, 3, False),
    "bridge_pickup": (.07, .085, False), "neck_pickup": (.175, .19, False), "bridge_weight": (.4, 2, True),
    "aperture": (.004, .06, True), "resonant_hz": (1500, 13000, True), "resonant_q": (.45, 4, True),
}
BOUNDS = np.array([[math.log(lo), math.log(hi)] if log else [lo, hi] for lo, hi, log in SPACE.values()])


def velocities(p):
    """MIDI velocity / 127 of the four recorded dynamics, evenly spaced down to a fitted softest."""
    return np.linspace(p["softest"], 118/127, 4)


def hertz(pitch):
    return 440*2**((pitch-69)/12)


def recorded(folder, open_midi):
    notes = []
    for path in sorted((Path(folder)/"sustain").glob("*.wav")):
        name, octave, dynamic = re.match(r"([a-g]b?)(\d)_(\w+)_rr\d", path.name).groups()
        pitch = 12*int(octave)+NOTES[name]
        if pitch < min(open_midi):
            continue
        m = measure(load(path), hertz(pitch))
        if m["stiffness"] < NATURAL:
            continue
        reach = [s for s in range(4) if 0 <= pitch-open_midi[s] <= 24]
        string = min(reach, key=lambda s: abs(math.log(m["stiffness"]/(OPEN_STIFFNESS[s]*2**((pitch-open_midi[s])/6)))))
        good = np.isfinite(m["freqs"]) & np.isfinite(m["level"])
        m.update(freqs=m["freqs"][good], level=m["level"][good], rate=m["rate"][good], number=np.flatnonzero(good)+1)
        notes.append(dict(m, pitch=pitch, dynamic=dynamic, string=string, path=path.name))
    return notes


# --- The engine's string, seen from the frequency domain --------------------

def loop_phase(f, f0, h, strings, lane):
    """Phase of one trip around the string, whose multiples of 2 pi are the partials."""
    coefficients = [strings["dispersion"], *strings["dispersion_stages"][lane]]
    disperse = lambda g: sum(2*np.arctan((1-a)/(1+a)*np.tan(np.pi*g/SR)) for a in coefficients)
    loss = lambda g: -np.unwrap(np.angle(freqz(h, worN=np.r_[0, np.atleast_1d(g)], fs=SR)[1]))[1:]
    w = 2*np.pi*f0/SR
    delay = SR/f0-float(loss(f0)[0]+disperse(f0))/w
    integer = math.floor(delay-.5)
    t, u = math.tan(w/2), math.tan(w*(delay-integer)/2)
    a = (t-u)/(t+u)
    return 2*np.pi*f/SR*integer + 2*np.arctan((1-a)/(1+a)*np.tan(np.pi*f/SR)) + disperse(f) + loss(f)


def model_partials(f0, h, strings, lane, count):
    """Frequencies and decay rates of the first `count` partials of the engine's string."""
    grid = np.linspace(f0*.5, min(f0*(count+8)*1.1, SR*.45), 6000)
    freqs = np.interp(2*np.pi*np.arange(1, count+1), loop_phase(grid, f0, h, strings, lane), grid, right=np.nan)
    return freqs, -np.log(np.abs(freqz(h, worN=np.nan_to_num(freqs, nan=1000), fs=SR)[1]))*f0


def flat(notes, strings):
    """All partials of all notes in single arrays, so one candidate is one pass over them."""
    size = [len(r["freqs"]) for r in notes]
    spread = lambda key: np.repeat([key(r) for r in notes], size)
    lane = spread(lambda r: r["string"])
    f = np.concatenate([r["freqs"] for r in notes])
    rate, harmonic = np.empty(len(f)), np.empty(len(f))
    for s in range(4):
        rate[lane == s] = np.log(1000)/np.interp(f[lane == s], strings["decay_hz"], strings["decay_t60"][s])
        harmonic[lane == s] = eb.open_harmonic(f[lane == s], hertz(strings["open_midi"][s]), strings["stiffness"][s])
    return dict(f=f, open_harmonic=harmonic, level=np.concatenate([r["level"] for r in notes]), note=np.repeat(np.arange(len(notes)), size),
                f0=spread(lambda r: r["f0"]), open_hz=hertz(np.array(strings["open_midi"]))[lane],
                force=spread(lambda r: FORCE[r["dynamic"]]), decayed=8.6859*rate*LEVEL_AT,
                first=spread(lambda r: 0)+np.concatenate([np.arange(n) for n in size]) < 12, count=len(notes))


def levels(p, d):
    """Level of each partial at the pickups' output LEVEL_AT seconds in, in dB."""
    f, f0, open_hz = d["f"], d["f0"], d["open_hz"]
    velocity = velocities(p)[d["force"]]
    z = np.exp(-2j*np.pi*f/SR)
    pole = math.exp(-2/(SR*p["finger_ms"]/1000))
    alpha = 1-np.exp(-2*math.pi*np.minimum(p["lowpass_hz"]*velocity**p["velocity_corner_exponent"], 20000)/SR)
    # A standing wave at a fraction of the open string from the bridge.
    at = lambda place: 2*np.sin(np.pi*d["open_harmonic"]*place)
    out = (1-pole)/(1-pole*z)*alpha/(1-(1-alpha)*z)*(1-p["pluck_comb"]*np.exp(-2j*np.pi*d["open_harmonic"]*p["position"]))
    taps = p["bridge_weight"]*at(p["bridge_pickup"]) + at(p["neck_pickup"])
    sigma = eb._APERTURE_SIGMA*p["aperture"]*SR/open_hz
    circuit = sosfreqz(eb._rlc_lowpass_sos(p["resonant_hz"], p["resonant_q"]), worN=f, fs=SR)[1]
    out = out*taps/(1+p["bridge_weight"])*np.exp(-.5*(2*np.pi*f/SR*sigma)**2)*circuit*f0/100
    return 20*np.log10(np.abs(out)+1e-9) + 20*p["velocity_exponent"]*np.log10(velocity) - d["decayed"]


# --- Fits -------------------------------------------------------------------

def fit_damping(notes):
    """Decay time at each knot for each string: a robust, smooth curve through the partials' rates."""
    table = []
    for lane in range(4):
        rows = [r for r in notes if r["string"] == lane]
        f = np.concatenate([r["freqs"] for r in rows])
        rate = np.concatenate([r["rate"] for r in rows])
        good = np.isfinite(rate)
        f, rate = f[good], np.log(rate[good])
        curve = lambda k, g: np.interp(np.log(g), np.log(KNOTS), k)
        smooth = lambda k: 2.0*np.diff(k, 2)
        fit = least_squares(lambda k: np.r_[(curve(k, f)-rate)/math.sqrt(len(f)/40), smooth(k)],
                            np.linspace(-.5, 3, len(KNOTS)), loss="soft_l1", f_scale=.4)
        # No bass string rings longer than about 40 s; the lowest knots often have no partial near them.
        table.append([round(min(float(v), 40), 3) for v in np.log(1000)/np.exp(fit.x)])
    return table


def fit_dispersion(notes, strings):
    """One allpass coefficient per string whose partials, the low ones above all, stretch like the recorded ones."""
    out = copy.deepcopy(strings)
    for lane in range(4):
        rows = [r for r in notes if r["string"] == lane]
        rows = [next(r for r in rows if r["pitch"] == p) for p in sorted({r["pitch"] for r in rows})]

        def error(a):
            trial = dict(strings, dispersion_stages=[[a]*3]*4)
            total = []
            for r in rows:
                h = design_loss(strings["decay_hz"], np.log(1000)/np.array(strings["decay_t60"][lane]), r["f0"])
                low = r["freqs"] < 4000
                f, _ = model_partials(r["f0"], h, trial, lane, r["number"][low][-1])
                cents = np.abs(1200*np.log2(f[r["number"][low]-1]/r["freqs"][low]))
                total.append(np.average(np.minimum(np.nan_to_num(cents, nan=60), 60), weights=1/r["number"][low]))
            return float(np.mean(total))
        best = minimize_scalar(error, bounds=(-.9, -.001), method="bounded", options=dict(xatol=.002))
        out["dispersion_stages"][lane] = [round(float(best.x), 4)]*3
        print(f"string {lane+1}: partials off by {best.fun:.1f} cents (undispersed {error(-.0005):.1f}), "
              f"{len(rows)} pitches", flush=True)
    return out


def decode(x):
    return {k: math.exp(v) if log else float(v) for (k, (_, _, log)), v in zip(SPACE.items(), x)}


def level_errors(p, d):
    """Gap in dB and weight of every partial, and each note's level against one gain shared by all."""
    model = levels(p, d)
    mean = lambda v, w: np.bincount(d["note"], v*w, d["count"])/np.bincount(d["note"], w, d["count"])
    offset = mean(d["level"]-model, d["first"])
    fitted = model+offset[d["note"]]
    top = np.maximum.reduceat(d["level"], np.r_[0, np.flatnonzero(np.diff(d["note"]))+1])
    weight = np.clip((np.maximum(d["level"], fitted)-top[d["note"]]+50)/35, .05, 1)
    return d["level"]-fitted, weight, offset-np.median(offset), mean


def losses(candidates, d):
    out = []
    for x in candidates:
        gap, weight, offset, mean = level_errors(decode(x), d)
        gap = np.abs(gap)
        out.append(np.mean(mean(np.where(gap < 8, gap**2, 16*gap-64), weight)+.5*np.minimum(offset**2, 60)))
    return np.array(out)


def rms(p, d):
    gap, weight, _, mean = level_errors(p, d)
    return float(np.mean(np.sqrt(mean(gap**2, weight))))


def preset(p, strings):
    r = lambda v: round(float(v), 4)
    return dict(
        inherits="default",
        strings={k: strings[k] for k in ("decay_hz", "decay_t60", "stiffness", "dispersion", "dispersion_stages")},
        excitation=dict(position=r(p["position"]), pluck_comb=r(p["pluck_comb"]), fixed_hand=True, finger_ms=r(p["finger_ms"]),
                        lowpass_hz=round(p["lowpass_hz"], 1), velocity_exponent=r(p["velocity_exponent"]),
                        velocity_corner_exponent=r(p["velocity_corner_exponent"])),
        pickup=dict(position=[r(p["bridge_pickup"]), r(p["neck_pickup"])], aperture=[r(p["aperture"])]*2,
                    weight=[r(p["bridge_weight"]), 1.0], aperture_mode="gaussian",
                    resonant_hz=round(p["resonant_hz"], 1), resonant_q=r(p["resonant_q"]), tone=1.0),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recordings", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--starts", type=int, default=8)
    ap.add_argument("--generations", type=int, default=250)
    args = ap.parse_args()
    base = eb.load_config()
    open_midi = base["strings"]["open_midi"]
    notes = recorded(args.recordings, open_midi)
    train = [r for r in notes if r["pitch"] not in HELD]
    held = [r for r in notes if r["pitch"] in HELD]
    print(f"{len(train)} notes to train, {len(held)} held out; strings by pitch:",
          {p: sorted({r['string']+1 for r in notes if r['pitch'] == p}) for p in sorted({r['pitch'] for r in notes})}, flush=True)
    strings = dict(base["strings"], decay_hz=KNOTS, dispersion=-.01, dispersion_stages=[[-.1]*3]*4)
    strings["stiffness"] = [float(f"{np.median([r['stiffness']*2**(-(r['pitch']-open_midi[s])/6) for r in train if r['string'] == s]):.3g}")
                            for s in range(4)]
    strings["decay_t60"] = fit_damping(train)
    strings = fit_dispersion(train, strings)
    train, held = flat(train, strings), flat(held, strings)
    objective = lambda x: losses(x, train)
    sweep = qmc.scale(qmc.Sobol(len(BOUNDS), seed=1).random(256), *BOUNDS.T)
    starts = sweep[np.argsort(objective(sweep))[:args.starts]]
    best = (np.inf, None)
    for seed, x0 in enumerate(starts):
        x, value, _, _ = batched_cmaes(objective, BOUNDS, x0, sigma0=.15, popsize=16, generations=args.generations, seed=seed)
        p = decode(x)
        print(f"start {seed+1}: loss {value:.1f}, partials within {rms(p, train):.1f} dB, "
              f"held out {rms(p, held):.1f} dB", {k: float(f"{v:.3g}") for k, v in p.items()}, flush=True)
        best = min(best, (value, x.tolist()))
    p = decode(best[1])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"preset.toml").write_text(tomli_w.dumps(preset(p, strings)))
    (args.out/"fit.json").write_text(json.dumps(p)+"\n")
    (args.out/"report.json").write_text(json.dumps(dict(train_db=rms(p, train), held_out_db=rms(p, held)))+"\n")


if __name__ == "__main__":
    main()
