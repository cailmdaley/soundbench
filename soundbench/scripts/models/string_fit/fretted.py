"""Fit strings that strike their frets to recorded notes, by how far apart the two sound.

    uv run python -m soundbench.scripts.models.string_fit.fretted electric-bass \\
        --recordings references/audio/fit/growlybass --start default --out build/fretted-fit/bass
    uv run python -m soundbench.scripts.models.string_fit.fretted electric-guitar \\
        --recordings references/audio/fit/black-and-green/Samples/green/ord --start hollow --out build/fretted-fit/guitar

Every candidate is the start preset with some of its numbers moved, played through
the instrument itself with the amp taken out. The fit has two stages. The first
makes every pluck the same and fits what the notes sound like (string_fit.hearing's
distance to each note, plus how the balance of all of them together differs). The
second lets the plucks vary and fits only by how much. It scores a note as the mean
distance of the model's plucks to the recording less half their distance to one
another, so plucks that surround the player's beat one that lands between them. It also
pays for a spread other than the one measured between takes, or a model that is off
would spread its plucks to hide it.

Notes on the instrument's held-out pitches never enter a fit; the report scores them.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
from pathlib import Path
import time
import numpy as np
import tomli_w
from soundbench.scripts.models import electric_bass, electric_guitar
from soundbench.scripts.models.jax_fit.optimize import batched_cmaes
from soundbench.scripts.models.string_fit import bass, guitar, hearing
from soundbench.scripts.models.string_fit.partials import load
from soundbench.scripts.paths import preset_path

SPREAD = .5                      # weight of plucks varying more or less than the player's takes do
BALANCE = .3                     # weight of the balance of all notes together against each note's own distance
SPREADS = {"rough": (.002, .06, True), "dead_spots": (.02, .7, True), "place_spread": (.01, .6, True), "angle_spread": (.02, 1.2, True),
           "swing_spread": (.01, .5, True), "release_spread": (.02, 1.2, True)}
# Numbers that a knob replaces outright: table, key and range.
DIRECT = {
    "action_mm": ("frets", (.8, 3.5, True)), "nut_mm": ("frets", (.1, 1, True)), "relief_mm": ("frets", (0, .9, False)),
    "softness": ("frets", (1e-3, 10, True)), "detune_hz": ("frets", (.02, 1.5, True)), "stretch": ("frets", (1e-6, 1.2e-2, True)), "aside": ("frets", (.1, 3, True)),
    "tilt": ("pluck", (0, .8, False)), "width": ("pluck", (.001, .05, True)), "pull_ms": ("pluck", (.5, 12, True)),
    "slant": ("pluck", (-.5, .5, False)), "lean": ("pluck", (-.5, .5, False)), "release_lean": ("pluck", (-1.2, .4, False)), "width_lean": ("pluck", (-.8, .5, False)),
    "position": ("excitation", (.02, .35, True)), "sideways": ("pickup", (0, .6, False)), "magnet_mm": ("pickup", (1, 30, True)),
    "resonant_hz": ("pickup", (1500, 13000, True)), "resonant_q": ("pickup", (.65, 4, True)),
}
DAMPING_HZ = (80, 400, 1500, 5000)
FACTORS = {**{f"swing_{i}": (.1, 10, True) for i in range(4)}, "angle": (-1.5, 1.5, False), "turn": (-1, 1, False), "release": (.05, 20, True),
           "release_growth": (-1.5, 1.5, False), "reach_growth": (-.3, .3, False), "aperture": (.2, 5, True), "taps": (.9, 1.1, False),
           **{f"decay_{hz}": (.25, 4, True) for hz in DAMPING_HZ}, **{f"highs_{i}": (.3, 4, True) for i in range(6)}}


class Instrument:
    def __init__(self, name):
        self.module, self.adapter, self.render, self.amp, self.cut = {
            "electric-bass": (electric_bass, bass, lambda c, row: electric_bass.render(row, hearing.SECONDS+.3, config=c)[0],
                              dict(drive=0, cab_hz=19000, compressor_ratio=1, input_gain=1), ("amp", "highpass_hz", (15, 120, True))),
            "electric-guitar": (electric_guitar, guitar, lambda c, row: electric_guitar.render(row, hearing.SECONDS+.3, config=c)[0],
                                dict(bypass=True), ("pickup", "highpass_hz", (10, 120, True))),
        }[name]
        self.held = self.adapter.KIND.held

    def flat(self, preset):
        c = copy.deepcopy(preset)
        c["amp"].update(self.amp)
        c["engine"]["output_gain"] = 1
        return c

    def play(self, c, note, token):
        pitch, string, force = note
        y = hearing.onset(self.render(c, np.array([[480, 0, string, 0, pitch, c["pluck"]["velocity"][force], 0, 0, 0, 0, token]], float)), 0)
        return y, hearing.level(y)


def targets(notes, folder, held=()):
    """{(pitch, string, force): (level, blocks, hiss, distances of each take to the others)}, takes averaged. Notes on the `held` pitches do not decide the session's level or hiss."""
    groups = {}
    for n in notes:
        path = next(Path(folder).rglob(n["path"]))
        groups.setdefault((n["pitch"], n["string"], n["force"]), []).append(hearing.onset(load(path)))
    every = [(note[0] not in held, y) for note, takes in groups.items() for y in takes]
    middle = np.mean([hearing.level(y) for fitted, y in every if fitted])
    hiss = iter(hearing.hiss([y for _, y in every], [fitted for fitted, _ in every]))
    out = {}
    for note, takes in groups.items():
        levels = [hearing.level(y)-middle for y in takes]
        blocks = [hearing.blocks(y, db) for y, db in zip(takes, levels)]
        noise = [next(hiss)*hearing.power(y[:round(hearing.SECONDS*hearing.SR)], hearing.LEVEL+db)[1] for y, db in zip(takes, levels)]
        out[note] = np.mean(levels), np.mean(blocks, 0), np.mean(noise, 0), [hearing.distance(a, b) for i, a in enumerate(blocks) for b in blocks[:i]]
    return out


def moved(preset, knobs):
    """The preset with a fit's knobs applied."""
    c = copy.deepcopy(preset)
    f, k, s = c["frets"], c["pluck"], c["strings"]
    r = lambda v, digits=4: float(f"{v:.{digits}g}")
    for name, v in knobs.items():
        if name in DIRECT:
            c[DIRECT[name][0]][name] = r(v)
        elif name == "highpass_hz":
            c["amp" if name in c["amp"] else "pickup"][name] = r(v)
        elif name == "rough":
            f["rise_mm"] = [r(x) for x in np.random.default_rng(c["engine"]["seed"]).normal(0, v, len(f["rise_mm"]))]
        elif name in SPREADS:
            (f if name == "dead_spots" else k)[name] = r(v)
    get = lambda name, rest=1.: knobs.get(name, rest)
    count = len(k["swing_mm"])
    place = np.arange(count)-(count-1)/2
    k["swing_mm"] = [r(v*get(f"swing_{i}")) for i, v in enumerate(k["swing_mm"])]
    k["angle"] = [r(v+get("angle", 0)+get("turn", 0)*p/(count-1)) for v, p in zip(k["angle"], place)]
    k["release_ms"] = [r(v*get("release")*np.exp(get("release_growth", 0)*p)) for v, p in zip(k["release_ms"], place)]
    k["reach"] = [r(v*np.exp(get("reach_growth", 0)*p)) for v, p in zip(k["reach"], place)]
    c["pickup"]["aperture"] = [r(v*get("aperture")) for v in c["pickup"]["aperture"]]
    c["pickup"]["position"] = [r(v*get("taps")) for v in c["pickup"]["position"]]
    hz = np.log(s["decay_hz"])
    bend = np.interp(hz, np.log(DAMPING_HZ), np.log([get(f"decay_{h}") for h in DAMPING_HZ]))
    highs = np.clip((hz-np.log(250))/np.log(4), 0, 1)
    s["decay_t60"] = [[r(v) for v in np.array(row)*np.exp(bend+highs*np.log(get(f"highs_{i}")))] for i, row in enumerate(s["decay_t60"])]
    return c


def alike(preset):
    """The preset with every pluck the same and its frets level."""
    c = copy.deepcopy(preset)
    c["pluck"].update({n: 0. for n in SPREADS if n in c["pluck"]})
    c["frets"].update(dead_spots=0., rise_mm=[0.]*len(c["frets"]["rise_mm"]))
    return c


def score(instrument, preset, wanted, tokens, level=None):
    """Distance, distance between plucks and balance over the notes `wanted`, with the notes' own; and the model's level."""
    c = instrument.flat(preset)
    played = {n: [instrument.play(c, n, t) for t in tokens] for n in wanted}
    if level is None:
        level = np.median([db-wanted[n][0] for n, takes in played.items() for _, db in takes])
    near, apart, sums = {}, {}, {}
    for n, takes in played.items():
        blocks = [hearing.blocks(y, db-level, wanted[n][2]) for y, db in takes]
        near[n] = np.mean([hearing.distance(b, wanted[n][1]) for b in blocks])
        apart[n] = np.mean([hearing.distance(a, b) for i, a in enumerate(blocks) for b in blocks[:i]]) if len(blocks) > 1 else 0.
        # Low and high strings, soft and loud plucks are balanced separately.
        group = sums.setdefault((n[1] >= len(c["strings"]["open_midi"])/2, n[2] >= len(c["pluck"]["velocity"])/2), ([], []))
        group[0].append(np.mean(blocks, 0))
        group[1].append(wanted[n][1])
    return dict(near=np.mean(list(near.values())), apart=np.mean(list(apart.values())),
                balance=np.mean([hearing.balance(*g) for g in sums.values()])), near, level


_WORK = None


def _begin(name, preset, wanted):
    global _WORK
    _WORK = Instrument(name), preset, wanted


def _loss(job):
    knobs, tokens, spread = job
    instrument, preset, wanted = _WORK
    s = score(instrument, moved(preset, knobs), wanted, tokens)[0]
    value = s["near"]+BALANCE*s["balance"]
    if spread is not None:
        value += -.5*s["apart"]+SPREAD*abs(s["apart"]-spread)
    return value if np.isfinite(value) else 200.


def search(name, preset, wanted, space, plucks, spread, generations, width, seed):
    """The preset moved to the best knobs that a CMA-ES search finds, starting from where it is."""
    names = list(space)
    box = np.array([space[n][:2] for n in names], float)
    logs = np.array([space[n][2] for n in names])
    box[logs] = np.log(box[logs])
    knobs = lambda x: {n: float(np.exp(v) if lg else v) for n, v, lg in zip(names, x, logs)}

    def at(n):
        if n in DIRECT:
            return preset[DIRECT[n][0]][n]
        if n == "highpass_hz":
            return preset["amp"].get(n) or preset["pickup"].get(n) or 40
        if n == "rough":
            return np.std(preset["frets"]["rise_mm"])
        if n in SPREADS:
            return preset["frets"].get(n) or preset["pluck"].get(n) or 0
        return 1. if space[n][2] or n == "taps" else 0.
    start = np.array([np.log(max(at(n), space[n][0])) if lg else at(n) for n, lg in zip(names, logs)])
    tokens, population, began = range(1, plucks+1), 24 if spread is None else 12, time.time()
    with ProcessPoolExecutor(initializer=_begin, initargs=(name, preset, wanted)) as pool:
        batch = lambda xs: np.array(list(pool.map(_loss, [(knobs(x), tokens, spread) for x in xs])))

        def told(generation, best, _):
            if generation % 5 == 0:
                print(f"generation {generation}: {best:.2f} ({time.time()-began:.0f} s)", flush=True)
        best = batched_cmaes(batch, box, np.clip(start, *box.T), sigma0=width, popsize=population, batch_size=population,
                             generations=generations, seed=seed, callback=told)[0]
    return moved(preset, knobs(best))


def fit(name, preset, wanted, spread, generations, step=.1, seed=1):
    instrument = Instrument(name)
    count = len(preset["strings"]["open_midi"])
    first = {n: r for n, (_, r) in DIRECT.items()}
    first.update({n: r for n, r in FACTORS.items() if not (n[:6] in ("swing_", "highs_") and int(n[6:]) >= (len(preset["pluck"]["swing_mm"]) if n[0] == "s" else count))})
    first["highpass_hz"] = instrument.cut[2]
    spreads = {n: preset["pluck"].get(n) or preset["frets"].get(n) for n in SPREADS if n != "rough"}
    rise = preset["frets"]["rise_mm"]
    if generations[0]:
        preset = search(name, alike(preset), wanted, first, 1, None, generations[0], step, seed)
        preset["frets"]["rise_mm"] = rise
        for n, v in spreads.items():
            (preset["frets"] if n == "dead_spots" else preset["pluck"])[n] = v
    if generations[1]:
        preset = search(name, preset, wanted, SPREADS, 3, spread, generations[1], .15, seed)
    return preset


def report(name, preset, wanted, plucks=4):
    """Scores on the fitted and on the held-out pitches, at one level."""
    instrument = Instrument(name)
    tokens = range(1, plucks+1)
    out, level = {}, None
    for part, held in (("train", False), ("held_out", True)):
        notes = {n: t for n, t in wanted.items() if (n[0] in instrument.held) == held}
        s, near, level = score(instrument, preset, notes, tokens, level)
        s["score"] = s["near"]-.5*s["apart"]
        s["near_by_force"] = [float(np.mean([v for n, v in near.items() if n[2] == f])) for f in sorted({n[2] for n in near})]
        s = {k: float(v) if np.isscalar(v) else v for k, v in s.items()}
        out[part] = s
        print(part, json.dumps({k: np.round(v, 1).tolist() for k, v in s.items()}), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("instrument", choices=["electric-bass", "electric-guitar"])
    ap.add_argument("--recordings", type=Path, required=True)
    ap.add_argument("--start", required=True, help="a preset of the instrument with a [frets] table, or a path to one")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--generations", type=int, nargs=2, default=[150, 40], metavar=("SOUND", "SPREAD"), help="0 0 only scores the start")
    ap.add_argument("--pitches", type=int, nargs="+", help="which of the pitches to fit, all by default; the report scores all")
    ap.add_argument("--step", type=float, default=.1, help="how far the first stage looks at once, in shares of each range; .05 refines a start that is close")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    instrument = Instrument(args.instrument)
    path = Path(args.start) if args.start.endswith(".toml") else preset_path(args.instrument, args.start)
    preset = instrument.module.load_config(path)
    wanted = targets(instrument.adapter.recorded(args.recordings), args.recordings, instrument.held)
    training = {n: t for n, t in wanted.items() if n[0] not in instrument.held}
    takes = [d for t in training.values() for d in t[3]]
    # A pitch recorded only once at each strength says nothing about spread; 18 is a fingered bass's from fret to fret.
    spread = float(np.mean(takes)) if takes else 18.
    print(f"{len(training)} notes to train, {len(wanted)-len(training)} held out; takes of one note are {spread:.1f} apart", flush=True)
    preset = fit(args.instrument, preset, {n: t for n, t in training.items() if not args.pitches or n[0] in args.pitches}, spread, args.generations, args.step, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"report.json").write_text(json.dumps(report(args.instrument, preset, wanted), indent=1)+"\n")
    (args.out/"preset.toml").write_text(tomli_w.dumps(preset))


if __name__ == "__main__":
    main()
