"""Fit a chamber wind's preset to recorded notes by differential evolution.

    uv run python -m soundbench.scripts.models.chamber_fit.fit trumpet \\
        --notes references/audio/fit/iowa/trumpet/notes.json --out build/chamber-fit/trumpet

Every third semitone of the compass trains, at every dynamic; the rest are held
out. A note's loss compares the model's steady harmonic levels (dB re total,
floored at -50 dB), its breathiness (harmonics over the noise between them),
its attack time, and the level step between dynamics of the same pitch, with
the recording's own measurement. One spectral tilt above 1 kHz, shared by all
notes, absorbs the microphone and its placement, so the instrument doesn't.
A note that fails to speak within 50 cents of its pitch costs a fixed penalty.
Then the tuning table is set from the fitted model's measured pitch at mf, and
the output gain so that the loudest note at velocity 127 peaks at 0.5.
"""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import tomli_w
from scipy.optimize import differential_evolution, minimize, minimize_scalar
from soundbench.scripts.models import chamber_winds as cw
from soundbench.scripts.models.chamber_fit.features import note_features

VELOCITY = {"pp": 32, "mf": 72, "ff": 112}
FLOOR = -65.0
SPACE = {
    "trumpet": {"lip_ratio": (.895, .97), "lip_q": (2.5, 12), "zeta": (.1, 1.5), "bell_hz": (500, 2500),
                "bell_q": (.5, 1.5), "bell_gain": (.70, .90), "steepening": (0, 3), "tongue": (.5, 6),
                "pressure.0": (.03, .6), "pressure.1": (.4, 2.5), "pressure_slope": (-.3, 1.5),
                "formant_hz": (500, 3500), "formant_db": (-6, 12), "lowpass_hz": (1800, 8000),
                "attack_s": (.001, .012), "breath_noise": (0, .01), "noise": (0, .15)},
    "clarinet": {"zeta": (.1, .8), "loss_hz": (600, 5000), "loss_gain": (.85, .995), "register_hz": (300, 2500),
                 "register_loss": (.05, .95), "radiation": (0, 4), "pressure.0": (.25, .75), "pressure.1": (.45, 1.3),
                 "pressure_slope": (-.5, .5), "formant_hz": (500, 3500), "formant_db": (-6, 12),
                 "lowpass_hz": (1500, 8000), "attack_s": (.002, .05), "breath_noise": (0, .03), "noise": (0, .15)},
    "flute": {"jet_ratio": (.3, .7), "jet_gain": (.05, 1.0), "jet_offset": (0.0, 1.5), "jet_lowpass": (1.2, 8),
              "loss_hz": (800, 9000), "loss_gain": (.80, .995), "pressure.0": (.02, .6), "pressure.1": (.2, 2.5),
              "pressure_slope": (-.5, 1.5), "formant_hz": (500, 3500), "formant_db": (-6, 12),
              "lowpass_hz": (1500, 8000), "attack_s": (.002, .06), "breath_noise": (0, .05), "jet_noise": (0, .2)},
}


def configure(base, names, x):
    c = copy.deepcopy(base)
    for name, value in zip(names, x):
        key, _, index = name.partition(".")
        if index:
            c[key][int(index)] = float(value)
        else:
            c[key] = float(value)
    return c


def model_features(c, instrument, pitch, dynamic, seconds=1.0):
    audio = cw.render([dict(time=.05, off=.05+seconds, pitch=pitch, velocity=VELOCITY[dynamic])],
                      seconds+.3, c, instrument)
    return note_features(audio, 48000, 440*2**((pitch-69)/12))


def _tilted(harmonics, f0, tilt):
    """Apply a microphone tilt (dB/oct above 1 kHz) in power space and renormalize to total harmonic power."""
    h = np.asarray(harmonics, dtype=float)
    x = np.maximum(0.0, np.log2(np.arange(1, len(h)+1)*f0/1000.0))
    shifted = h + tilt*x
    shifted = shifted - 10.0*np.log10(np.sum(10.0**(shifted/10.0)) + 1e-30)
    return np.maximum(shifted, FLOOR)


def losses(c, instrument, notes, tilt=None, max_cents=50):
    """Per-note loss terms and the shared tilt (fitted if not given)."""
    rows = []
    for note in notes:
        m = model_features(c, instrument, note["pitch"], note["dynamic"])
        rows.append((note, m))
    # Shared tilt: minimize the exact renormalized harmonic loss over [-2, 2] dB/oct above 1 kHz.
    valid = [(note, m) for note, m in rows if m is not None and abs(m["cents"]) <= max_cents]
    if tilt is None:
        if valid:
            def tilt_obj(t):
                tot = 0.0
                for note, m in valid:
                    n = min(len(m["harmonics"]), len(note["harmonics"]))
                    tot += float(np.mean((np.maximum(note["harmonics"][:n], FLOOR) - _tilted(m["harmonics"][:n], note["f0"], t))**2))
                return tot
            tilt = float(minimize_scalar(tilt_obj, bounds=(-2.0, 2.0), method="bounded").x)
        else:
            tilt = 0.0
    level = {(note["pitch"], note["dynamic"]): (note["rms_db"], m["rms_db"]) for note, m in rows if m}
    out = []
    for note, m in rows:
        if m is None or abs(m["cents"]) > max_cents:
            out.append(dict(pitch=note["pitch"], dynamic=note["dynamic"], spoke=False, total=400.0))
            continue
        n = min(len(m["harmonics"]), len(note["harmonics"]))
        model_h = _tilted(m["harmonics"][:n], note["f0"], tilt)
        harm = float(np.mean((np.maximum(note["harmonics"][:n], FLOOR) - model_h)**2))
        valley = .25*(m["valley_db"]-note["valley_db"])**2 if m["valley_db"] is not None and note["valley_db"] is not None else 0.0
        # Capped at a factor of three, so a recorded note that swells in doesn't pull every attack slower.
        attack = 10*min(np.log(max(m["attack_s"], .01)/max(note["attack_s"], .01))**2, np.log(3)**2) \
            if note["attack_s"] is not None and m["attack_s"] is not None else 0.0
        mf = level.get((note["pitch"], "mf"))
        step = .5*((m["rms_db"]-mf[1]) - (note["rms_db"]-mf[0]))**2 if mf and note["dynamic"] != "mf" else 0.0
        out.append(dict(pitch=note["pitch"], dynamic=note["dynamic"], spoke=True, cents=m["cents"], harm=harm,
                        valley=valley, attack=float(attack), step=float(step),
                        total=float(harm+valley+attack+step), model=m))
    return out, tilt


def objective(x, base, names, instrument, notes):
    c = configure(base, names, x)
    try:
        rows, _ = losses(c, instrument, notes, max_cents=85)
    except (ValueError, FloatingPointError):
        return 1e4
    return float(np.mean([r["total"] for r in rows]))


def calibrate_tuning(c, instrument):
    """Cents per compass note that put the fitted model's mf pitch on equal temperament."""
    low, high = c["compass"]
    c = copy.deepcopy(c)
    c["tuning_cents"] = [0.0]*(high-low+1)
    for _ in range(2):
        for p in range(low, high+1):
            m = model_features(c, instrument, p, "mf")
            if m is not None and abs(m["cents"]) < 90:
                c["tuning_cents"][p-low] = round(c["tuning_cents"][p-low] - m["cents"], 1)
    return c


def set_level(c, instrument, peak=.5):
    """Output gain so that the loudest note of the compass at velocity 127 peaks at `peak`."""
    c = copy.deepcopy(c)
    c["output_gain"] = 1.0
    low, high = c["compass"]
    loudest = max(np.abs(cw.render([dict(time=.05, off=1.05, pitch=p, velocity=127)], 1.4, c, instrument)).max()
                  for p in range(low, high+1))
    c["output_gain"] = round(float(peak/loudest), 4)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instrument", choices=list(SPACE))
    ap.add_argument("--notes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--maxiter", type=int, default=80)
    ap.add_argument("--popsize", type=int, default=12)
    ap.add_argument("--workers", type=int, default=-1)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--polish", action="store_true", default=True)
    args = ap.parse_args()
    base = cw.load_config(args.instrument)
    uncalibrated = copy.deepcopy(base)
    uncalibrated["tuning_cents"] = [0.0] * len(base["tuning_cents"])
    notes = [n for n in json.loads(args.notes.read_text())
             if base["compass"][0] <= n["pitch"] <= base["compass"][1]]
    train = [n for n in notes if (n["pitch"]-base["compass"][0]) % 3 == 0]
    held = [n for n in notes if (n["pitch"]-base["compass"][0]) % 3 != 0]
    names = list(SPACE[args.instrument])
    bounds = [SPACE[args.instrument][k] for k in names]
    start = [float(np.clip(base[k.split(".")[0]][int(k.split(".")[1])] if "." in k else base[k], *b))
             for k, b in zip(names, bounds)]
    args.out.mkdir(parents=True, exist_ok=True)
    best_x, best_fun, total_nfev = None, float("inf"), 0
    for s in args.seeds:
        history = []
        def progress(xk, convergence):
            history.append(dict(seed=s, x=list(map(float, xk)), convergence=float(convergence)))
            (args.out/"progress.json").write_text(json.dumps(history[-1]))
            if len(history) % 10 == 0 or len(history) == 1:
                print(f"seed {s} gen {len(history)}: convergence {convergence:.3f}", flush=True)
        result = differential_evolution(objective, bounds, args=(uncalibrated, names, args.instrument, train),
                                        x0=start if s == args.seeds[0] else None,
                                        maxiter=args.maxiter, popsize=args.popsize, workers=args.workers,
                                        updating="deferred", polish=False, seed=s, callback=progress, tol=1e-4)
        total_nfev += int(result.nfev)
        print(f"seed {s} done: fun={result.fun:.2f} (nfev={result.nfev})", flush=True)
        if result.fun < best_fun:
            best_x, best_fun = result.x.copy(), float(result.fun)
    if args.polish:
        pol = minimize(objective, best_x, args=(uncalibrated, names, args.instrument, train),
                       method="Powell", bounds=bounds, options=dict(maxfev=800, ftol=1e-3))
        total_nfev += int(pol.nfev)
        if pol.fun < best_fun:
            best_x, best_fun = pol.x.copy(), float(pol.fun)
        print(f"polish done: fun={best_fun:.2f} (nfev={pol.nfev})", flush=True)
    fitted = configure(uncalibrated, names, best_x)
    fitted = set_level(calibrate_tuning(fitted, args.instrument), args.instrument)
    train_rows, tilt = losses(fitted, args.instrument, train)
    held_rows, _ = losses(fitted, args.instrument, held, tilt)
    start_rows, start_tilt = losses(base, args.instrument, train)
    (args.out/"preset.toml").write_text(tomli_w.dumps(fitted))
    summary = dict(instrument=args.instrument, parameters=dict(zip(names, map(float, best_x))), tilt_db_per_octave=tilt,
                   train_loss=float(np.mean([r["total"] for r in train_rows])),
                   held_loss=float(np.mean([r["total"] for r in held_rows])),
                   start_loss=float(np.mean([r["total"] for r in start_rows])),
                   silent_train=sum(not r["spoke"] for r in train_rows), silent_held=sum(not r["spoke"] for r in held_rows),
                   train=train_rows, held=held_rows, evaluations=total_nfev)
    (args.out/"fit.json").write_text(json.dumps(summary, indent=1)+"\n")
    print(f"{args.instrument}: train {summary['train_loss']:.1f} (start {summary['start_loss']:.1f}), "
          f"held out {summary['held_loss']:.1f}; tilt {tilt:+.2f} dB/oct; silent {summary['silent_train']}+{summary['silent_held']}")


if __name__ == "__main__":
    main()
