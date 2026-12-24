"""Fit an acoustic plucked instrument's strings, body and pick to measured notes.

Notes come from ordinary playing, so how hard and how far from the bridge each
one was picked is not known: both are found for each note as part of the fit.
The strings' stiffness and damping are read from the partials. The body's
modes, the pick and each string's brightness are fitted together to the
partials' levels, then corrected against the engine's own notes measured in
the same way.

A recorded note is a dict of `partials.measure`'s results with its `pitch`,
`string` (0 for the highest) and `seconds`. Where recordings differ in who
picked, `player` numbers them: each has a pick of its own, and the preset gets
the last one's.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import math
import numpy as np
from scipy.optimize import least_squares
from soundbench.scripts.models import guitar
from soundbench.scripts.models.string_fit import fit
from soundbench.scripts.models.string_fit.partials import LEVEL_AT, SR, WINDOW, measure
from soundbench.scripts.paths import preset_path

BETA = np.arange(.02, .5, .005)
GRID = np.geomspace(60, 9000, 1500)


@dataclass
class Picked(fit.Instrument):
    """One acoustic instrument: its engine preset, its pick and the range of its body."""
    engine: str = "guitar"
    cents: tuple = ()        # per string, between its two polarizations or the two strings of its course
    comb: float = .75        # how much of a pluck returns inverted from the bridge: the notches it cuts are shallow
    modes: int = 16
    first_modes: tuple = (95, 5500)   # Hz, where the search starts the lowest and the highest
    lowest_mode: float = 75
    alike: float = .5        # how strongly the strings are held to one brightness
    alone: bool = True       # whether each string has notes enough for a damping of its own, or all share one
    players: int = 1
    window: int = WINDOW
    every: int = 1           # of so many notes, one is rendered for comparison

    def __post_init__(self):
        super().__post_init__()
        m, n, k = self.modes, len(self.open_midi)-1, self.players
        # Each mode is searched by its frequency, its Q and its weight. Q stays in a wooden body's range.
        self.low = np.r_[np.full(m, np.log(self.lowest_mode)), np.full(m, np.log(4)), np.full(m, -7.), -7., np.full(k, np.log(.05)), np.full(k, np.log(800)), np.full(n, np.log(.2))]
        self.high = np.r_[np.full(m, np.log(7000)), np.full(m, np.log(40)), np.full(m, 3.), 1., np.full(k, np.log(3)), np.full(k, np.log(15000)), np.full(n, np.log(6))]


def damping(notes, kind):
    """Decay times, held level below each string's lowest note, where there is nothing to hear."""
    if not kind.alone:
        notes = [dict(r, string=s) for r in notes for s in range(len(kind.open_midi))]
    table = np.array(fit.fit_damping(notes, kind))
    for s, pitch in enumerate(kind.open_midi):
        low = np.array(kind.knots) < fit.hertz(pitch)
        table[s, low] = np.interp(np.log(fit.hertz(pitch)), np.log(kind.knots), table[s])
    return table.round(3).tolist()


class Levels:
    """Level of every partial of a set of notes under one body, pick and set of strings."""

    def __init__(self, notes, strings, kind):
        self.kind = kind
        size = [len(r["freqs"]) for r in notes]
        spread = lambda v: np.repeat(v, size)
        self.count, self.note = len(notes), spread(np.arange(len(notes)))
        self.f, self.level = (np.concatenate([r[k] for r in notes]) for k in ("freqs", "level"))
        self.string = spread([r["string"] for r in notes])
        self.player = spread([r.get("player", 0) for r in notes])
        rate = np.empty(len(self.f))
        for s in range(len(kind.open_midi)):
            on = self.string == s
            rate[on] = np.interp(np.log(self.f[on]), np.log(strings["decay_hz"]), np.log(1000)/np.array(strings["decay_t60"][s]))
        beat = 2j*np.pi*self.f*(2**(np.array(kind.cents)[self.string]/1200)-1)
        w, q = kind.slow_share, kind.slow_rate
        self.level = self.level-20*np.log10(np.abs((1-w)*np.exp(-rate*LEVEL_AT)+w*np.exp((beat-q*rate)*LEVEL_AT)))
        self.number = np.concatenate([r["number"] for r in notes])
        self.fret = np.array([r["pitch"]-kind.open_midi[r["string"]] for r in notes])
        self.comb = 20*np.log10(np.abs(1-kind.comb*np.exp(-2j*np.pi*self.number[:, None]*BETA)))
        self.starts = np.r_[0, np.cumsum(size)[:-1]]
        self.weight = np.ones(len(self.f))
        self.place = np.full(self.count, np.abs(BETA-.2).argmin())

    def gap(self, p):
        """Recorded level less the model's, with each note's own gain taken out."""
        r = self.level-response(p, self.f, self.string, self.player)-self.comb[np.arange(len(self.f)), self.place[self.note]]
        total = np.bincount(self.note, self.weight)
        return r-(np.bincount(self.note, self.weight*r)/total)[self.note]

    def settle(self, p):
        """Where each note was picked, and how far to trust each partial."""
        base = (self.level-response(p, self.f, self.string, self.player))[:, None]-self.comb
        base -= (np.add.reduceat(base*self.weight[:, None], self.starts)/np.add.reduceat(self.weight, self.starts)[:, None])[self.note]
        cost = np.add.reduceat(np.minimum(np.abs(base), 12), self.starts)
        self.place = np.argmin(cost, 1)
        self.weight = 1/np.sqrt(1+(self.gap(p)/5)**2)

    def usual(self, p):
        """The one place on the string, as a share of its open length, that suits all the notes best."""
        base = self.level-response(p, self.f, self.string, self.player)
        def error(share):
            r = base-20*np.log10(np.abs(1-self.kind.comb*np.exp(-2j*np.pi*self.number*np.minimum(share*2**(self.fret/12), .45)[self.note])))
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


def response(p, f, string, player):
    """Pick, string and body in dB, all but the pick's place."""
    z = np.exp(-2j*np.pi*GRID/SR)
    heard = 20*np.log10(np.abs(body(p, GRID))+1e-9)
    out = np.empty(len(f))
    for who, (width, corner) in enumerate(zip(p["pick_ms"], p["lowpass_hz"])):
        pole = math.exp(-2/(SR*width/1000))
        for s in range(len(p["corner"])):
            alpha = 1-math.exp(-2*math.pi*min(corner*p["corner"][s], 20000)/SR)
            on = (string == s) & (player == who)
            out[on] = np.interp(np.log(f[on]), np.log(GRID), heard+20*np.log10(np.abs((1-pole)/(1-pole*z)*alpha/(1-(1-alpha)*z))))
    return out


def unpack(x, kind):
    m, k = kind.modes, kind.players
    hz = np.exp(x[:m])
    return dict(hz=hz, t60=np.exp(x[m:2*m])*math.log(1000)/(math.pi*hz), weight=np.exp(x[2*m:3*m]), direct=math.exp(x[3*m]),
                pick_ms=np.exp(x[3*m+1:3*m+1+k]), lowpass_hz=np.exp(x[3*m+1+k:3*m+1+2*k]), corner=np.r_[1., np.exp(x[3*m+1+2*k:])])


def fit_body(train, seed=0, rounds=6):
    kind = train.kind
    m, n, k = kind.modes, len(kind.open_midi)-1, kind.players
    rng = np.random.default_rng(seed)
    hz = np.log(np.geomspace(*kind.first_modes, m))+rng.normal(0, .08, m)*(seed > 0)
    x = np.r_[hz, np.full(m, np.log(14)), -.9*(hz-hz[0]), -4., np.full(k, np.log(.3)), np.full(k, np.log(6000)), np.zeros(n)]
    keep = np.r_[np.zeros(m), np.full(m, 2.), np.full(m, .4), .1, np.full(2*k, .3), np.full(n, kind.alike)]
    start = x.copy()
    for turn in range(rounds):
        train.settle(unpack(x, kind))
        # Scaled so that one partial's error in dB weighs as much whatever their number.
        scale = np.sqrt(train.weight/len(train.f))*20
        sol = least_squares(lambda v: np.r_[scale*train.gap(unpack(v, kind)), keep*(v-start)], x, bounds=(kind.low, kind.high), max_nfev=12)
        x = sol.x
        print(f"seed {seed} round {turn+1}: partials within {train.rms(unpack(x, kind)):.2f} dB, cost {2*sol.cost:.1f}", flush=True)
    return unpack(x, kind), 2*sol.cost


def engine(r, config, kind):
    """The same measurement of the engine's own note."""
    c = guitar.load_config(preset_path(kind.engine))
    for table, values in config.items():
        c[table].update(values)
    length = min(r["seconds"], 2.)
    y = guitar.render(guitar.note(.005, 9, r["pitch"], 90, r["string"]+1, 1), length+.01, config=c)[0]
    return measure(y, fit.hertz(r["pitch"]), seconds=length, window=kind.window)


def calibrate(notes, p, strings, where, kind, rounds=3):
    """Correct each string's damping until the engine's partials, measured like the recorded ones, die as fast."""
    notes = notes[::kind.every]
    knots = np.array(kind.knots)
    count = len(kind.open_midi)
    edges = np.r_[60, np.sqrt(knots[:-1]*knots[1:])]
    strings = dict(strings, decay_t60=np.array(strings["decay_t60"]))
    for _ in range(rounds):
        table = dict(strings, decay_t60=strings["decay_t60"].round(3).tolist())
        with ProcessPoolExecutor() as pool:
            played = list(pool.map(engine, notes, [preset(p, table, where, kind, r.get("player", 0)) for r in notes], [kind]*len(notes), chunksize=8))
        off = np.full((count, len(knots)), np.nan)
        for s in range(len(kind.open_midi)):
            for k, (low, high) in enumerate(zip(edges, np.r_[edges[1:], 12000])):
                rates = [np.concatenate([np.log(m["rate"][(m["freqs"] >= low) & (m["freqs"] < high)]) for m, r in zip(group, notes) if r["string"] == s or not kind.alone])
                         for group in (played, notes)]
                if min(map(len, rates)) > 8:
                    off[s, k] = np.median(rates[0])-np.median(rates[1])
            heard = np.isfinite(off[s])
            off[s] = np.interp(np.arange(len(knots)), np.flatnonzero(heard), off[s][heard])
            off[s] = np.convolve(np.pad(off[s], 1, mode="edge"), [.2, .6, .2], "valid")
        print("engine's decay rates against the recorded ones:", np.exp(off).round(2).tolist(), flush=True)
        strings["decay_t60"] = np.minimum(strings["decay_t60"]*np.exp(.8*off), kind.longest)
    return dict(strings, decay_t60=strings["decay_t60"].round(3).tolist())


def missing(notes, p, strings, where, kind):
    """How much louder each recorded partial is than the engine's, as a smooth curve over frequency."""
    notes = notes[::kind.every]
    with ProcessPoolExecutor() as pool:
        played = list(pool.map(engine, notes, [preset(p, strings, where, kind, r.get("player", 0)) for r in notes], [kind]*len(notes), chunksize=8))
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


def preset(p, strings, where, kind, player=-1):
    order = np.argsort(p["hz"])
    r = lambda v, n=4: [round(float(u), n) for u in v]
    return dict(
        strings=dict(open_midi=list(kind.open_midi), inharmonicity=strings["inharmonicity"], decay_hz=strings["decay_hz"], decay_t60=strings["decay_t60"],
                     t60=[row[0] for row in strings["decay_t60"]], polarization_cents=list(kind.cents)),
        excitation=dict(position=round(where, 3), position_from="nut", pluck_comb=kind.comb, pick_ms=round(float(p["pick_ms"][player]), 4), lowpass_hz=round(float(p["lowpass_hz"][player]), 1),
                        string_corner=r(p["corner"], 3)),
        body=dict(frequency_hz=r(p["hz"][order], 1), t60_seconds=r(p["t60"][order]), weights=r(p["weight"][order])),
        bridge=dict(direct=round(p["direct"], 5)))


def fit_all(train, sets, kind, seeds=3):
    """(preset, body, report) from the notes to train on; `sets` names the groups of notes held out."""
    print(f"{len(train)} notes to train;", {k: len(v) for k, v in sets.items()}, "held out", flush=True)
    # Stiffness grows by a sixth of an octave's ratio at every fret. A string with no notes takes its neighbors'.
    measured = {s: np.median([r["stiffness"]*2**(-(r["pitch"]-kind.open_midi[s])/6) for r in train if r["string"] == s])
                for s in sorted({r["string"] for r in train})}
    stiffness = np.exp(np.interp(range(len(kind.open_midi)), list(measured), np.log(np.maximum(list(measured.values()), 1e-6))))
    strings = dict(decay_hz=kind.knots, inharmonicity=[float(f"{v:.3g}") for v in stiffness])
    strings["decay_t60"] = damping(train, kind)

    def body_of(notes, more=lambda f: 0.):
        levels = Levels(notes, strings, kind)
        recorded_level, levels.level = levels.level, levels.level+more(levels.f)
        with ProcessPoolExecutor() as pool:
            p, cost = min(pool.map(fit_body, [levels]*seeds, range(seeds)), key=lambda v: v[1])
        levels.settle(p)
        return p, cost, levels.usual(p), levels, recorded_level

    p, _, where, *_ = body_of(train)
    strings = calibrate(train, p, strings, where, kind)
    p, _, where, *_ = body_of(train)
    # What the transfer functions leave out, such as the loss filter's limits, is measured on the engine itself.
    more = missing(train, p, strings, where, kind)
    p, cost, where, levels, levels.level = body_of(train, more)
    levels.settle(p)
    missing(train, p, strings, where, kind)
    report = dict(train_db=levels.rms(p), cost=cost)
    for name, held in sets.items():
        other = Levels(held, strings, kind)
        other.settle(p)
        report[f"held_out_{name}_db"] = other.rms(p)
    report["picked_at"] = [round(float(v), 3) for v in np.percentile(BETA[levels.place]*2**(-levels.fret/12), [10, 25, 50, 75, 90])]
    print(report)
    return preset(p, strings, where, kind), p, report
