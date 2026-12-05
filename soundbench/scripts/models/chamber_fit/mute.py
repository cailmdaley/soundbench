"""Fit a trumpet mute (a cascade of peaking filters on the radiated sound) to muted notes.

    uv run python -m soundbench.scripts.models.chamber_fit.mute \\
        --notes references/audio/fit/vsco/harmon/notes.json --preset soundbench/presets/trumpet/default.toml \\
        --out build/chamber-fit/harmon --train 58 63 70 77

The open trumpet is rendered once per recorded pitch and dynamic; since the mute
is linear and after the bore, its effect on each steady harmonic is its gain at
that frequency, and the fit is least squares on the harmonic levels (dB re
total, floored at -50 dB) of the training pitches, with one shared tilt above
1 kHz for the recording's microphone and room. Writes preset.toml, which
inherits the trumpet default and sets `mute`.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.signal import freqz
from soundbench.scripts.models import chamber_winds as cw
from soundbench.scripts.models.mallorca_winds import reed_formant
from soundbench.scripts.models.chamber_fit.fit import model_features, set_level, FLOOR
from soundbench.scripts.paths import PRESETS

SR = 48000
START = [(300, 6, .8), (1250, -18, 1.5), (1300, -12, .7), (2600, 12, 2.0), (5500, -10, .8)]


def mute_db(params, hz):
    total = np.zeros(len(hz))
    for f, g, q in params.reshape(-1, 3):
        b, a = reed_formant(f, g, SR, q)
        total += 20*np.log10(np.abs(freqz(b, a, worN=hz, fs=SR)[1]) + 1e-12)
    return total


def spectral_residuals(params, tilt, rows):
    out = []
    for note, open_ in rows:
        n = min(len(note["harmonics"]), len(open_["harmonics"]))
        hz = np.arange(1, n+1)*open_["f0"]
        levels = np.array(open_["harmonics"][:n]) + mute_db(params, hz) + tilt*np.maximum(0, np.log2(hz/1000))
        levels -= 10*np.log10(np.sum(10**(levels/10)))
        out.append(np.maximum(levels, FLOOR) - np.maximum(note["harmonics"][:n], FLOOR))
    return np.concatenate(out)


def residuals(x, rows):
    params, tilt = x[:-1], x[-1]
    # Keep the cascade centered around unity overall gain so bands don't all drift to a rail.
    return np.concatenate([spectral_residuals(params, tilt, rows), [0.25 * np.sum(params.reshape(-1, 3)[:, 1])]])


def _base_ref(preset_path: Path) -> str:
    resolved = preset_path.resolve()
    try:
        rel = resolved.relative_to(PRESETS.resolve())
        return str(rel.with_suffix(""))
    except ValueError:
        return str(resolved)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes", type=Path, required=True)
    ap.add_argument("--preset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train", type=int, nargs="+", required=True)
    args = ap.parse_args()
    c = cw.load_config("trumpet", args.preset)
    rows = [(n, model_features(c, "trumpet", n["pitch"], n["dynamic"])) for n in json.loads(args.notes.read_text())]
    train = [r for r in rows if r[0]["pitch"] in args.train]
    held = [r for r in rows if r[0]["pitch"] not in args.train]
    x0 = np.r_[np.ravel(START), 0.0]
    lo = np.r_[np.ravel([(150, -24, .3)]*len(START)), -2]
    hi = np.r_[np.ravel([(12000, 18, 6)]*len(START)), 2]
    fit = least_squares(residuals, x0, bounds=(lo, hi), args=(train,))
    flat = np.ravel([(1000, 0, 1)]*len(START))
    open_tilt = float(minimize_scalar(lambda t: float(np.mean(spectral_residuals(flat, t, train)**2)),
                                      bounds=(-2.0, 2.0), method="bounded").x)
    rms = lambda r: float(np.sqrt(np.mean(spectral_residuals(fit.x[:-1], fit.x[-1], r)**2)))
    open_rms = lambda r: float(np.sqrt(np.mean(spectral_residuals(flat, open_tilt, r)**2)))
    mute = [[round(float(f), 1), round(float(g), 2), round(float(q), 3)] for f, g, q in fit.x[:-1].reshape(-1, 3)]
    c_muted = dict(c, mute=mute)
    c_muted = set_level(c_muted, "trumpet", peak=.35)
    args.out.mkdir(parents=True, exist_ok=True)
    base_ref = _base_ref(args.preset)
    (args.out/"preset.toml").write_text(
        '# A harmon mute: peaking filters fitted to muted sustains; the trumpet beneath is the default.\n'
        f'inherits = "{base_ref}"\noutput_gain = {c_muted["output_gain"]}\nmute = {json.dumps(mute)}\n')
    summary = dict(mute=mute, tilt_db_per_octave=float(fit.x[-1]), open_tilt_db_per_octave=open_tilt,
                   train_rms_db=rms(train), held_rms_db=rms(held),
                   open_train_rms_db=open_rms(train), open_held_rms_db=open_rms(held))
    (args.out/"fit.json").write_text(json.dumps(summary, indent=1)+"\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
