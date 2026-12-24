#!/usr/bin/env python3
"""Fit the flugelhorn to one player's phrase on a flugelhorn and then on a trumpet.

Player, room and microphone are the same in both takes, so the difference
between them, harmonic by harmonic, belongs to the instruments. The fit asks for
that difference from the fitted trumpet: its target at every note is the trumpet
preset's own spectrum plus the recorded difference. The trumpet preset plays at
the velocity whose spectrum comes nearest the recorded trumpet.

Only the horn itself moves (bell, bore, mouthpiece and body filters); lips, air
and player stay the trumpet's. A mild pull toward the trumpet settles what the
notes leave open.

    # the preview of https://freesound.org/s/656169/, as wav
    uv run python -m soundbench.scripts.models.chamber_fit.flugelhorn_fit \\
        --recording references/audio/fit/flugelhorn/656169.wav --out build/flugelhorn-fit
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.fft import rfft
from scipy.signal import resample_poly
import soundfile as sf
import tomli_w

from soundbench.scripts.models import chamber_winds as cw
from soundbench.scripts.models.chamber_fit import wind_fit as w
from soundbench.scripts.models.chamber_fit.fit import calibrate_tuning
from soundbench.scripts.models.jax_fit.optimize import batched_cmaes

SR = w.SR
# Pitch, then start and length in seconds of the note on the flugelhorn and on the trumpet.
PHRASE = ((67, (1.70, 1.5), (11.50, 1.5)), (70, (3.30, 1.8), (13.15, 1.8)), (74, (5.40, 1.2), (15.10, 1.3)),
          (75, (6.64, .3), (16.44, .3)), (67, (7.10, 2.2), (16.90, 2.3)))
HELD = 70
COUNT = 16
FREE = ("bell_hz", "bell_q", "bell_gain", "steepening", "formant_hz", "formant_db", "lowpass_hz",
        "resonance.0", "resonance.1", "resonance.2")


def recorded(path):
    """Harmonic levels, dB re the note's total, of each note on the flugelhorn and on the trumpet."""
    x, sr = sf.read(path, always_2d=True)
    x = resample_poly(x.mean(1), SR//np.gcd(sr, SR), sr//np.gcd(sr, SR))
    rows = []
    for pitch, *takes in PHRASE:
        pair = []
        for start, length in takes:
            s = x[int((start+.15*length)*SR):int((start+.85*length)*SR)]
            tunings = w.hertz(pitch)*2**(np.arange(-60, 61, 3)/1200)
            power = max((w.harmonic_power(s, f, COUNT) for f in tunings), key=lambda p: np.log(p[:6]).sum())
            pair.append(10*np.log10(power/power.sum()))
        k = min(map(len, pair))
        rows.append(dict(pitch=pitch, flugelhorn=pair[0][:k], trumpet=pair[1][:k]))
    return rows


def spectra(params, notes):
    """Harmonic levels of every note of every candidate, dB re its total, and whether each note spoke."""
    f0, y = w.oscillate(params, notes, "trumpet", int(w.NOTE_S*SR))
    steady = np.nan_to_num(y, posinf=0, neginf=0)[:, -w.STEADY:]
    lines = np.abs(rfft((steady*np.hanning(w.STEADY)).astype(np.float32), w.NFFT, axis=1))
    power, ratio, total = w._harmonics(lines, f0, w.CENTS, w.HARMONICS, SR/w.NFFT)
    spoke = (power.sum(1)/(total+1e-20) > .9) & (np.abs(1200*np.log2(ratio)) < 80)
    gain = np.concatenate([w.output_gain(p, np.outer(f0[:len(notes)], np.arange(1, w.HARMONICS+1))) for p in params])
    radiated = power*gain**2
    return 10*np.log10(radiated/(radiated.sum(1, keepdims=True)+1e-20)+1e-9)[:, :COUNT], spoke


def gap(real, model):
    """Level-weighted rms difference in dB."""
    real, model = np.maximum(real, -50), np.maximum(model[:len(real)], -50)
    weight = np.clip((np.maximum(real, model)+50)/30, .05, 1)
    return float(np.sqrt((weight*(real-model)**2).sum()/weight.sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recording", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--generations", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    base = cw.load_config("trumpet")
    start, box, names = w.encode(base, "trumpet"), w.bounds("trumpet"), list(w.space("trumpet"))
    free = np.array([names.index(n) for n in FREE])
    trumpet = w.decode(start, "trumpet")
    rows = recorded(args.recording)
    velocities = np.arange(20, 128, 6)
    levels, _ = spectra([trumpet], [dict(pitch=r["pitch"], velocity=int(v)) for r in rows for v in velocities])
    levels = levels.reshape(len(rows), len(velocities), COUNT)
    for r, own in zip(rows, levels):
        gaps = [gap(r["trumpet"], m) for m in own]
        best = int(np.argmin(gaps))
        r["velocity"] = int(velocities[best])
        r["target"] = own[best][:len(r["trumpet"])] + r["flugelhorn"] - r["trumpet"]
        print(r["pitch"], "played like velocity", r["velocity"], f"({gaps[best]:.1f} dB from the trumpet preset);",
              "flugelhorn less trumpet:", (r["flugelhorn"]-r["trumpet"])[:10].round(1).tolist())
    train, speaking = [r for r in rows if r["pitch"] != HELD], w.speaking_notes("trumpet")

    def full(x):
        whole = np.tile(start, (len(x), 1))
        whole[:, free] = x
        return whole

    def objective(x):
        params = [w.decode(v, "trumpet") for v in full(x)]
        model, spoke = spectra(params, train)
        fits = [np.mean([gap(r["target"], model[i*len(train)+j])**2 if spoke[i*len(train)+j] else 300
                         for j, r in enumerate(train)]) for i in range(len(params))]
        far = (((np.asarray(x)-start[free])/np.ptp(box[free], axis=1))**2).sum(1)
        return np.array(fits) + 10*far + w.losses(full(x), speaking, "trumpet")

    best = min((batched_cmaes(objective, box[free], start[free], sigma0=.12, popsize=24, generations=args.generations,
                              batch_size=24, seed=seed)[:2] for seed in range(1, args.seeds+1)), key=lambda v: v[1])
    x = full(np.asarray(best[0])[None])[0]
    model, _ = spectra([w.decode(x, "trumpet")], rows)
    report = [dict(pitch=r["pitch"], held_out=r["pitch"] == HELD, error_db=round(gap(r["target"], m), 2),
                   unfitted_db=round(gap(r["target"], own[list(velocities).index(r["velocity"])]), 2))
              for r, m, own in zip(rows, model, levels)]
    print(f"loss {best[1]:.1f}", *report, sep="\n")
    c = calibrate_tuning(w.configure(base, {k: v for k, v in w.decode(x, "trumpet").items() if k in FREE}, base["compass"])
                         | {"pressure": base["pressure"]}, "trumpet")
    keys = sorted({n.partition(".")[0] for n in FREE}) + ["tuning_cents"]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"preset.toml").write_text(tomli_w.dumps({"inherits": "trumpet/default", **{k: c[k] for k in keys}}))
    (args.out/"report.json").write_text(json.dumps(report, indent=1)+"\n")


if __name__ == "__main__":
    main()
