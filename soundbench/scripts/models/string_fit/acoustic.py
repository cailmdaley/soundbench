"""Fit the steel-string acoustic guitar to notes of GuitarSet (CC BY 4.0).

    # audio_mono-mic.zip and annotation.zip from https://zenodo.org/records/3371780
    uv run python -m soundbench.scripts.models.string_fit.acoustic \\
        --audio references/audio/fit/guitarset/mic --annotations references/audio/fit/guitarset/ann \\
        --out build/string-fit/acoustic

Six players improvised solos and accompaniments on one guitar in front of one
microphone, and every note is annotated with its string. The notes that sound
alone for half a second are measured. The strings' stiffness and damping are
read from the partials. The guitar's body, the pick and each string's
brightness are then fitted together to the partials' levels. How hard and how
far from the bridge each note was picked is not recorded, so both are found
for each note as part of the fit. Whole pitches and one whole player are held out.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.optimize import least_squares
from scipy.signal import butter, resample_poly, sosfilt
from soundbench.scripts.models import guitar
from soundbench.scripts.models.string_fit import fit
from soundbench.scripts.models.string_fit.partials import LEVEL_AT, SR, measure

OPENS = [64, 59, 55, 50, 45, 40]
SCALE_MM = 648
HELD_PITCHES, HELD_PLAYER = (47, 52, 57, 61, 66, 71), "03"
ALONE = .5            # seconds a note has to sound alone
KIND = fit.Instrument(open_midi=OPENS, space={"position": (.05, .45, False)}, pickups=0, dynamics=1, held=HELD_PITCHES,
                      knots=[80.0, 140.0, 200.0, 320.0, 640.0, 1200.0, 2400.0, 5000.0, 8000.0, 24000.0],
                      slow_share=.2, slow_rate=.65, longest=12)
BETA = np.arange(.02, .5, .005)
CENTS = .5            # between a string's two polarizations: the recorded partials waver this much as they decay
COMB = .75            # how much of a pluck returns inverted from the bridge: the notches it cuts are shallow
GRID = np.geomspace(60, 9000, 1500)


def alone(path):
    """(time, seconds alone, pitch, string) of the notes that start after silence and sound alone for a while."""
    played = []
    for part in json.loads(path.read_text())["annotations"]:
        if part["namespace"] == "note_midi":
            string = 5-int(part["annotation_metadata"]["data_source"])
            played += [(n["time"], n["duration"], n["value"], string) for n in part["data"]]
    played.sort()
    out, ringing = [], -1.
    for i, (t, length, pitch, string) in enumerate(played):
        following = played[i+1][0] if i+1 < len(played) else math.inf
        clean = min(following-t, length)
        if ringing < t+.02 and clean >= ALONE:
            out.append((t, clean, pitch, string))
        ringing = max(ringing, t+length)
    return out


def take(paths):
    audio, annotation = paths
    x, sr = sf.read(audio)
    g = math.gcd(sr, SR)
    x = resample_poly(x, SR//g, sr//g)
    high = np.sqrt(np.convolve(sosfilt(butter(2, 800, "high", fs=SR, output="sos"), x)**2, np.ones(144)/144, "same"))
    out = []
    for t, clean, midi, string in alone(annotation):
        a, b = int((t-.05)*SR), int((t+.06)*SR)
        if a < 480:
            continue
        onset = a+int(np.argmax(high[a:b]-high[a-240:b-240]))-120
        y = x[max(0, onset-240):int((t+clean-.03)*SR)]
        if len(y) < .4*SR or np.sqrt(np.mean(y[:SR//3]**2)) < .012:
            continue
        r = measure(y, fit.hertz(midi), seconds=min(len(y)/SR, 4.))
        if len(r["freqs"]) >= 8:
            out.append(dict(r, seconds=len(y)/SR, pitch=round(midi), string=string, force=0, player=audio.name[:2], path=audio.name, time=onset/SR))
    return out


def recorded(audio, annotations):
    pairs = [(p, next(Path(annotations).rglob(p.name.replace("_mic.wav", ".jams")))) for p in sorted(Path(audio).rglob("*_mic.wav"))]
    with ProcessPoolExecutor() as pool:
        return sum(pool.map(take, pairs, chunksize=8), [])


def damping(notes):
    """Decay times, held level below each string's lowest note, where there is nothing to hear."""
    table = np.array(fit.fit_damping(notes, KIND))
    for s, pitch in enumerate(OPENS):
        low = np.array(KIND.knots) < fit.hertz(pitch)
        table[s, low] = np.interp(np.log(fit.hertz(pitch)), np.log(KIND.knots), table[s])
    return table.round(3).tolist()


class Levels:
    """Level of every partial of a set of notes under one body, pick and set of strings."""

    def __init__(self, notes, strings):
        size = [len(r["freqs"]) for r in notes]
        spread = lambda v: np.repeat(v, size)
        self.count, self.note = len(notes), spread(np.arange(len(notes)))
        self.f, self.level = (np.concatenate([r[k] for r in notes]) for k in ("freqs", "level"))
        self.string = spread([r["string"] for r in notes])
        rate = np.empty(len(self.f))
        for s in range(6):
            on = self.string == s
            rate[on] = np.interp(np.log(self.f[on]), np.log(strings["decay_hz"]), np.log(1000)/np.array(strings["decay_t60"][s]))
        beat = 2j*np.pi*self.f*(2**(CENTS/1200)-1)
        w, q = KIND.slow_share, KIND.slow_rate
        self.level = self.level-20*np.log10(np.abs((1-w)*np.exp(-rate*LEVEL_AT)+w*np.exp((beat-q*rate)*LEVEL_AT)))
        self.number = np.concatenate([r["number"] for r in notes])
        self.fret = np.array([r["pitch"]-OPENS[r["string"]] for r in notes])
        self.comb = 20*np.log10(np.abs(1-COMB*np.exp(-2j*np.pi*self.number[:, None]*BETA)))
        self.starts = np.r_[0, np.cumsum(size)[:-1]]
        self.weight = np.ones(len(self.f))
        self.place = np.full(self.count, np.abs(BETA-.2).argmin())

    def gap(self, p):
        """Recorded level less the model's, with each note's own gain taken out."""
        r = self.level-response(p, self.f, self.string)-self.comb[np.arange(len(self.f)), self.place[self.note]]
        total = np.bincount(self.note, self.weight)
        return r-(np.bincount(self.note, self.weight*r)/total)[self.note]

    def settle(self, p):
        """Where each note was picked, and how far to trust each partial."""
        base = (self.level-response(p, self.f, self.string))[:, None]-self.comb
        base -= (np.add.reduceat(base*self.weight[:, None], self.starts)/np.add.reduceat(self.weight, self.starts)[:, None])[self.note]
        cost = np.add.reduceat(np.minimum(np.abs(base), 12), self.starts)
        self.place = np.argmin(cost, 1)
        self.weight = 1/np.sqrt(1+(self.gap(p)/5)**2)

    def usual(self, p):
        """The one place on the string, as a share of its open length, that suits all the notes best."""
        base = self.level-response(p, self.f, self.string)
        def error(share):
            r = base-20*np.log10(np.abs(1-COMB*np.exp(-2j*np.pi*self.number*np.minimum(share*2**(self.fret/12), .45)[self.note])))
            return np.mean(np.minimum(np.abs(r-(np.bincount(self.note, r)/np.bincount(self.note))[self.note]), 20))
        shares = np.arange(.06, .3, .005)
        return float(shares[np.argmin([error(v) for v in shares])])

    def rms(self, p):
        r = self.gap(p)
        return float(np.mean(np.sqrt(np.add.reduceat(r**2, self.starts)/np.diff(np.r_[self.starts, len(r)]))))


def body(p, f):
    w = 2*np.pi*f/SR
    radius = np.exp(-np.log(1000)/(SR*p["t60"]))
    angle = 2*np.pi*p["hz"]/SR
    gain = (1-radius)*np.abs(1-radius*np.exp(-2j*angle))
    z = np.exp(-1j*w)[:, None]
    return p["direct"]+(p["weight"]*gain/(1-2*radius*np.cos(angle)*z+radius**2*z**2)).sum(1)


def response(p, f, string):
    """Pick, string and body in dB, all but the pick's place."""
    z = np.exp(-2j*np.pi*GRID/SR)
    pole = math.exp(-2/(SR*p["pick_ms"]/1000))
    heard = 20*np.log10(np.abs(body(p, GRID)*(1-pole)/(1-pole*z))+1e-9)
    out = np.empty(len(f))
    for s in range(6):
        alpha = 1-math.exp(-2*math.pi*min(p["lowpass_hz"]*p["corner"][s], 20000)/SR)
        on = string == s
        out[on] = np.interp(np.log(f[on]), np.log(GRID), heard+20*np.log10(np.abs(alpha/(1-(1-alpha)*z))))
    return out


MODES = 16
# Each mode is searched by its frequency, its Q and its weight. Q stays in a wooden body's range.
LOW = np.r_[np.full(MODES, np.log(75)), np.full(MODES, np.log(4)), np.full(MODES, -7.), -7., np.log(.05), np.log(800), np.full(5, np.log(.2))]
HIGH = np.r_[np.full(MODES, np.log(7000)), np.full(MODES, np.log(40)), np.full(MODES, 3.), 1., np.log(3), np.log(15000), np.full(5, np.log(6))]


def unpack(x):
    m = MODES
    hz = np.exp(x[:m])
    return dict(hz=hz, t60=np.exp(x[m:2*m])*math.log(1000)/(math.pi*hz), weight=np.exp(x[2*m:3*m]), direct=math.exp(x[3*m]),
                pick_ms=math.exp(x[3*m+1]), lowpass_hz=math.exp(x[3*m+2]), corner=np.r_[1., np.exp(x[3*m+3:])])


def fit_body(train, seed=0, rounds=6):
    rng = np.random.default_rng(seed)
    hz = np.log(np.geomspace(95, 5500, MODES))+rng.normal(0, .08, MODES)*(seed > 0)
    x = np.r_[hz, np.full(MODES, np.log(14)), -.9*(hz-hz[0]), -4., np.log(.3), np.log(6000), np.zeros(5)]
    keep = np.r_[np.zeros(MODES), np.full(MODES, 2.), np.full(MODES, .4), .1, .3, .3, np.full(5, .5)]
    start = x.copy()
    for turn in range(rounds):
        train.settle(unpack(x))
        # Scaled so that one partial's error in dB weighs as much whatever their number.
        scale = np.sqrt(train.weight/len(train.f))*20
        sol = least_squares(lambda v: np.r_[scale*train.gap(unpack(v)), keep*(v-start)], x, bounds=(LOW, HIGH), max_nfev=12)
        x = sol.x
        print(f"seed {seed} round {turn+1}: partials within {train.rms(unpack(x)):.2f} dB, cost {2*sol.cost:.1f}", flush=True)
    return unpack(x), 2*sol.cost


def engine(r, config):
    """The same measurement of the engine's own note."""
    c = guitar.load_config()
    for table, values in config.items():
        c[table].update(values)
    length = min(r["seconds"], 2.)
    y = guitar.render(guitar.note(.005, 9, r["pitch"], 90, r["string"]+1, 1), length+.01, config=c)[0]
    return measure(y, fit.hertz(r["pitch"]), seconds=length)


def calibrate(notes, p, strings, where, rounds=3):
    """Correct each string's damping until the engine's partials, measured like the recorded ones, die as fast."""
    notes = notes[::2]
    knots = np.array(KIND.knots)
    edges = np.r_[60, np.sqrt(knots[:-1]*knots[1:])]
    strings = dict(strings, decay_t60=np.array(strings["decay_t60"]))
    for _ in range(rounds):
        table = dict(strings, decay_t60=strings["decay_t60"].round(3).tolist())
        with ProcessPoolExecutor() as pool:
            played = list(pool.map(engine, notes, [preset(p, table, where)]*len(notes), chunksize=8))
        off = np.full((6, len(knots)), np.nan)
        for s in range(6):
            for k, (low, high) in enumerate(zip(edges, np.r_[edges[1:], 12000])):
                rates = [np.concatenate([np.log(m["rate"][(m["freqs"] >= low) & (m["freqs"] < high)]) for m, r in zip(group, notes) if r["string"] == s])
                         for group in (played, notes)]
                if min(map(len, rates)) > 8:
                    off[s, k] = np.median(rates[0])-np.median(rates[1])
            heard = np.isfinite(off[s])
            off[s] = np.interp(np.arange(len(knots)), np.flatnonzero(heard), off[s][heard])
            off[s] = np.convolve(np.pad(off[s], 1, mode="edge"), [.2, .6, .2], "valid")
        print("engine's decay rates against the recorded ones:", np.exp(off).round(2).tolist(), flush=True)
        strings["decay_t60"] = np.minimum(strings["decay_t60"]*np.exp(.8*off), KIND.longest)
    return dict(strings, decay_t60=strings["decay_t60"].round(3).tolist())


def missing(notes, p, strings, where):
    """How much louder each recorded partial is than the engine's, as a smooth curve over frequency."""
    notes = notes[::2]
    with ProcessPoolExecutor() as pool:
        played = list(pool.map(engine, notes, [preset(p, strings, where)]*len(notes), chunksize=8))
    freqs, gaps = [], []
    for r, m in zip(notes, played):
        _, i, j = np.intersect1d(r["number"], m["number"], return_indices=True)
        if len(i) > 5:
            gap = r["level"][i]-m["level"][j]
            freqs.append(r["freqs"][i])
            gaps.append(gap-gap.mean())
    freqs, gaps = np.log(np.concatenate(freqs)), np.concatenate(gaps)
    centers = np.log(np.geomspace(150, 7000, 12))
    curve = [np.average(np.clip(gaps, -15, 15), weights=np.exp(-.5*((freqs-c)/.25)**2)) for c in centers]
    print("recorded partials against the engine's, dB:", dict(zip(np.exp(centers).round().astype(int).tolist(), np.round(curve, 1).tolist())), flush=True)
    return lambda f: np.interp(np.log(f), centers, curve)


def preset(p, strings, where):
    order = np.argsort(p["hz"])
    r = lambda v, n=4: [round(float(u), n) for u in v]
    return dict(
        strings=dict(inharmonicity=strings["inharmonicity"], decay_hz=strings["decay_hz"], decay_t60=strings["decay_t60"],
                     t60=[row[0] for row in strings["decay_t60"]], polarization_cents=[CENTS]*6),
        excitation=dict(position=round(where, 3), position_from="nut", pluck_comb=COMB, pick_ms=round(p["pick_ms"], 4), lowpass_hz=round(p["lowpass_hz"], 1),
                        string_corner=r(p["corner"], 3)),
        body=dict(frequency_hz=r(p["hz"][order], 1), t60_seconds=r(p["t60"][order]), weights=r(p["weight"][order])),
        bridge=dict(direct=round(p["direct"], 5)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", type=Path, required=True)
    ap.add_argument("--annotations", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    notes = recorded(args.audio, args.annotations)
    kept = lambda r: r["pitch"] not in HELD_PITCHES and r["player"] != HELD_PLAYER
    train = [r for r in notes if kept(r)]
    sets = {"pitches": [r for r in notes if r["pitch"] in HELD_PITCHES], "player": [r for r in notes if r["player"] == HELD_PLAYER]}
    print(f"{len(train)} notes to train;", {k: len(v) for k, v in sets.items()}, "held out", flush=True)
    # Stiffness grows by a sixth of an octave's ratio at every fret.
    strings = dict(decay_hz=KIND.knots, inharmonicity=[
        float(f"{np.median([r['stiffness']*2**(-(r['pitch']-OPENS[s])/6) for r in train if r['string'] == s]):.3g}") for s in range(6)])
    strings["decay_t60"] = damping(train)

    def body_of(notes, more=lambda f: 0.):
        levels = Levels(notes, strings)
        recorded_level, levels.level = levels.level, levels.level+more(levels.f)
        with ProcessPoolExecutor() as pool:
            p, cost = min(pool.map(fit_body, [levels]*args.seeds, range(args.seeds)), key=lambda v: v[1])
        levels.settle(p)
        return p, cost, levels.usual(p), levels, recorded_level

    p, _, where, *_ = body_of(train)
    strings = calibrate(train, p, strings, where)
    p, _, where, *_ = body_of(train)
    # What the transfer functions leave out, such as the loss filter's limits, is measured on the engine itself.
    more = missing(train, p, strings, where)
    p, cost, where, levels, levels.level = body_of(train, more)
    levels.settle(p)
    missing(train, p, strings, where)
    report = dict(train_db=levels.rms(p), cost=cost)
    for name, held in sets.items():
        other = Levels(held, strings)
        other.settle(p)
        report[f"held_out_{name}_db"] = other.rms(p)
    where_each = BETA[levels.place]*2**(-levels.fret/12)
    report["picked_mm"] = [round(float(v)*SCALE_MM) for v in np.percentile(where_each, [10, 25, 50, 75, 90])]
    print(report)
    fit.save(args.out, preset(p, strings, where), {k: np.asarray(v).tolist() for k, v in p.items()}, report)


if __name__ == "__main__":
    main()
