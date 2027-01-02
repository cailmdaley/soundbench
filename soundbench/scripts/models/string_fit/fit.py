"""Fit a magnetic-pickup string instrument to the measured partials of recorded notes.

Three independent parts are fitted: each string's damping against frequency,
its dispersion, and then the pluck, pickups and pickup circuit together from
the starting levels of the partials. All use the engines' own transfer
functions, so a candidate costs no rendering. Whole pitches are held out.

A recorded note is a dict of `measure`'s results with its `pitch`, `string`
(0 for the highest) and `force`, the index of its dynamic from soft to loud.
"""
from dataclasses import dataclass, field
import copy
import json
import math
import numpy as np
import tomli_w
from scipy.optimize import least_squares, minimize_scalar
from scipy.signal import freqz, sosfreqz
from scipy.stats import qmc
from soundbench.scripts.models.dsp import rlc_lowpass_sos as _rlc_lowpass_sos
from soundbench.scripts.models.jax_fit.optimize import batched_cmaes
from soundbench.scripts.models.stiff_string import APERTURE_SIGMA, SR, open_harmonic
from soundbench.scripts.models.string_fit.partials import LEVEL_AT
from soundbench.scripts.models.string_loss import design_loss


@dataclass
class Instrument:
    """What sets one string instrument apart from another in the fit.

    space gives each knob its range and whether it is searched in ratios. The
    pickups are knobs named pickup_1, pickup_2, ... from the bridge on, weighted
    by weight_1, ... against the last. string_N, where present, scales the pluck
    corner of the Nth string.
    """
    open_midi: list
    space: dict
    pickups: int
    dynamics: int
    held: tuple
    knots: list
    slow_share: float = 0.   # of a pluck in the string's slower polarization
    slow_rate: float = 1.    # its decay rate against the other's
    loudest: int = 118       # velocity of the strongest dynamic
    softest: int = 40        # velocity of the softest one, unless it is a knob
    longest: float = 40.     # seconds a partial can ring, where few or none are heard
    bounds: np.ndarray = field(init=False)

    def __post_init__(self):
        self.bounds = np.array([[math.log(lo), math.log(hi)] if log else [lo, hi] for lo, hi, log in self.space.values()])

    def decode(self, x):
        return {k: math.exp(v) if log else float(v) for (k, (_, _, log)), v in zip(self.space.items(), x)}

    def velocities(self, p):
        """MIDI velocity / 127 of the recorded dynamics, evenly spaced down to a fitted softest."""
        return np.linspace(p.get("softest", self.softest/127), self.loudest/127, self.dynamics)

    def taps(self, p):
        """(place, weight) of each pickup."""
        return [(p[f"pickup_{i+1}"], p.get(f"weight_{i+1}", 1.)) for i in range(self.pickups)]

    def decayed(self, rate, t):
        """How many dB a partial of the string's faster polarization's rate has lost after t seconds."""
        w, q = self.slow_share, self.slow_rate
        return -20*np.log10((1-w)*np.exp(-rate*t)+w*np.exp(-rate*q*t))

    def straight(self):
        """The rate of the line through both polarizations' first 25 dB, against the faster one's."""
        t = np.linspace(0, 12, 2000)
        y = self.decayed(1, t)
        return np.polyfit(t[y < 25], y[y < 25], 1)[0]/8.6859


def hertz(pitch):
    return 440*2**((np.asarray(pitch)-69)/12)


# --- The engine's string, seen from the frequency domain --------------------

def loop_phase(f, f0, h, strings, lane):
    """Phase of one trip around the string, whose multiples of 2 pi are the partials."""
    coefficients = [np.ravel(strings["dispersion"])[lane % np.size(strings["dispersion"])], *strings["dispersion_stages"][lane]]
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


def flat(notes, strings, kind):
    """All partials of all notes in single arrays, so one candidate is one pass over them."""
    size = [len(r["freqs"]) for r in notes]
    spread = lambda key: np.repeat([key(r) for r in notes], size)
    lane = spread(lambda r: r["string"])
    f = np.concatenate([r["freqs"] for r in notes])
    rate, harmonic = np.empty(len(f)), np.empty(len(f))
    for s in range(len(kind.open_midi)):
        rate[lane == s] = np.log(1000)/np.interp(f[lane == s], strings["decay_hz"], strings["decay_t60"][s])
        harmonic[lane == s] = open_harmonic(f[lane == s], hertz(strings["open_midi"][s]), strings["stiffness"][s])
    return dict(f=f, open_harmonic=harmonic, level=np.concatenate([r["level"] for r in notes]), note=np.repeat(np.arange(len(notes)), size),
                f0=spread(lambda r: r["f0"]), open_hz=hertz(strings["open_midi"])[lane], lane=lane,
                force=spread(lambda r: r["force"]), decayed=kind.decayed(rate, LEVEL_AT),
                first=spread(lambda r: 0)+np.concatenate([np.arange(n) for n in size]) < 12, count=len(notes))


def levels(p, d, kind):
    """Level of each partial at the pickups' output LEVEL_AT seconds in, in dB."""
    f, f0, open_hz = d["f"], d["f0"], d["open_hz"]
    velocity = kind.velocities(p)[d["force"]]
    z = np.exp(-2j*np.pi*f/SR)
    pole = math.exp(-2/(SR*p["pluck_ms"]/1000))
    corner = p["lowpass_hz"]*np.array([p.get(f"string_{i+1}", 1.) for i in range(len(kind.open_midi))])[d["lane"]]
    alpha = 1-np.exp(-2*math.pi*np.minimum(corner*velocity**p["velocity_corner_exponent"], 20000)/SR)
    pluck = (1-pole)/(1-pole*z)*alpha/(1-(1-alpha)*z)*(1-p["pluck_comb"]*np.exp(-2j*np.pi*d["open_harmonic"]*p["position"]))
    # A standing wave at a fraction of the open string from the bridge.
    taps = kind.taps(p)
    heard = sum(w*2*np.sin(np.pi*d["open_harmonic"]*place) for place, w in taps)/sum(w for _, w in taps)
    heard = heard*np.exp(-.5*(2*np.pi*f/open_hz*APERTURE_SIGMA*p["aperture"])**2)
    circuit = sosfreqz(_rlc_lowpass_sos(p["resonant_hz"], p["resonant_q"]), worN=f, fs=SR)[1]
    return 20*np.log10(np.abs(pluck*heard*circuit*f0/100)+1e-9) + 20*p["velocity_exponent"]*np.log10(velocity) - d["decayed"]


# --- Fits -------------------------------------------------------------------

def fit_damping(notes, kind):
    """Decay time at each knot for each string: a robust, smooth curve through the partials' rates."""
    table, knots = [], kind.knots
    for lane in range(len(kind.open_midi)):
        rows = [r for r in notes if r["string"] == lane]
        f = np.concatenate([r["freqs"] for r in rows])
        rate = np.concatenate([r["rate"] for r in rows])
        good = np.isfinite(rate)
        f, rate = f[good], np.log(rate[good]/kind.straight())
        curve = lambda k, g: np.interp(np.log(g), np.log(knots), k)
        smooth = lambda k: 2.0*np.diff(k, 2)
        fit = least_squares(lambda k: np.r_[(curve(k, f)-rate)/math.sqrt(len(f)/40), smooth(k)],
                            np.linspace(-.5, 3, len(knots)), loss="soft_l1", f_scale=.4)
        # The lowest knots often have no partial near them.
        table.append([round(min(float(v), kind.longest), 3) for v in np.log(1000)/np.exp(fit.x)])
    return table


def fit_dispersion(notes, strings, kind):
    """One allpass coefficient per string whose partials, the low ones above all, stretch like the recorded ones."""
    out, count = copy.deepcopy(strings), len(kind.open_midi)
    for lane in range(count):
        rows = [r for r in notes if r["string"] == lane]
        rows = [next(r for r in rows if r["pitch"] == p) for p in sorted({r["pitch"] for r in rows})]

        def error(a):
            trial = dict(strings, dispersion_stages=[[a]*3]*count)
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


def level_errors(p, d, kind):
    """Gap in dB and weight of every partial, and each note's level against one gain shared by all."""
    model = levels(p, d, kind)
    mean = lambda v, w: np.bincount(d["note"], v*w, d["count"])/np.bincount(d["note"], w, d["count"])
    offset = mean(d["level"]-model, d["first"])
    fitted = model+offset[d["note"]]
    top = np.maximum.reduceat(d["level"], np.r_[0, np.flatnonzero(np.diff(d["note"]))+1])
    weight = np.clip((np.maximum(d["level"], fitted)-top[d["note"]]+50)/35, .05, 1)
    return d["level"]-fitted, weight, offset-np.median(offset), mean


def losses(candidates, d, kind):
    out = []
    for x in candidates:
        gap, weight, offset, mean = level_errors(kind.decode(x), d, kind)
        gap = np.abs(gap)
        out.append(np.mean(mean(np.where(gap < 8, gap**2, 16*gap-64), weight)+.5*np.minimum(offset**2, 60)))
    return np.array(out)


def rms(p, d, kind):
    gap, weight, _, mean = level_errors(p, d, kind)
    return float(np.mean(np.sqrt(mean(gap**2, weight))))


def fit(notes, base, kind, starts=8, generations=250):
    """(knobs, strings, report) of the best fit, starting from the engine's string table `base`."""
    lanes = range(len(kind.open_midi))
    train = [r for r in notes if r["pitch"] not in kind.held]
    held = [r for r in notes if r["pitch"] in kind.held]
    print(f"{len(train)} notes to train, {len(held)} held out; strings by pitch:",
          {p: sorted({r['string']+1 for r in notes if r['pitch'] == p}) for p in sorted({r['pitch'] for r in notes})}, flush=True)
    strings = dict(base, decay_hz=kind.knots, dispersion_stages=[[-.1]*3]*len(lanes))
    strings["dispersion"] = [-.01]*len(lanes) if isinstance(base["dispersion"], list) else -.01
    # Stiffness grows by a sixth of an octave's ratio at every fret.
    strings["stiffness"] = [float(f"{np.median([r['stiffness']*2**(-(r['pitch']-kind.open_midi[s])/6) for r in train if r['string'] == s]):.3g}")
                            for s in lanes]
    strings["decay_t60"] = fit_damping(train, kind)
    strings = fit_dispersion(train, strings, kind)
    train, held = flat(train, strings, kind), flat(held, strings, kind)
    objective = lambda x: losses(x, train, kind)
    sweep = qmc.scale(qmc.Sobol(len(kind.bounds), seed=1).random(256), *kind.bounds.T)
    first = sweep[np.argsort(objective(sweep))[:starts]]
    best = (np.inf, None)
    for seed, x0 in enumerate(first):
        x, value, _, _ = batched_cmaes(objective, kind.bounds, x0, sigma0=.15, popsize=16, generations=generations, seed=seed)
        p = kind.decode(x)
        print(f"start {seed+1}: loss {value:.1f}, partials within {rms(p, train, kind):.1f} dB, "
              f"held out {rms(p, held, kind):.1f} dB", {k: float(f"{v:.3g}") for k, v in p.items()}, flush=True)
        best = min(best, (value, x.tolist()))
    p = kind.decode(best[1])
    return p, strings, dict(train_db=rms(p, train, kind), held_out_db=rms(p, held, kind))


def save(folder, preset, knobs, report):
    folder.mkdir(parents=True, exist_ok=True)
    (folder/"preset.toml").write_text(tomli_w.dumps(preset))
    (folder/"fit.json").write_text(json.dumps(knobs)+"\n")
    (folder/"report.json").write_text(json.dumps(report)+"\n")
