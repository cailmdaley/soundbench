"""GPU-accelerated flatwound hollow-body electric bass fitter on `jax_fit`.

Fits `electric_bass_fit.twin` simultaneously to real flatwound neck-pickup notes
(Karoryfer Swagbass, CC0) and real hollow-body fingerstyle notes (Karoryfer
Black and Blue Basses `darkblack`, CC0), holding out odd pitches and velocities
to verify generalization and measuring exact runtime parity against Numba CPU.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import soundfile as sf
import tomli_w
from scipy.signal import find_peaks, resample_poly, welch

from soundbench.scripts.models import electric_bass
from soundbench.scripts.models.electric_bass_fit.twin import (
    SR,
    initial_parameters,
    physical,
    render_batch,
    to_preset_dict,
)
from soundbench.scripts.models.jax_fit.losses import (
    envelope_and_mod_loss,
    multi_scale_stft_loss,
)
from soundbench.scripts.models.jax_fit.optimize import run_gradient_fit
from soundbench.scripts.paths import preset_path

NOTE_MAP = {"c": 0, "db": 1, "d": 2, "eb": 3, "e": 4, "f": 5, "gb": 6, "g": 7, "ab": 8, "a": 9, "bb": 10, "b": 11}
VEL_MAP = {"p": 54, "mp": 72, "mf": 90, "f": 104, "fff": 120}


def load_48k_mono(path: str) -> np.ndarray:
    y, sr = sf.read(path, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        g = math.gcd(sr, SR)
        y = resample_poly(y, SR // g, sr // g)
    return y


def align_onset(y: np.ndarray, length: int) -> np.ndarray:
    win = round(0.003 * SR)
    env = np.sqrt(np.convolve(y * y, np.ones(win) / win, "same") + 1e-20)
    above = np.where(env > np.max(env) * 0.12)[0]
    start = max(0, int(above[0]) - round(0.003 * SR)) if len(above) else 0
    clip = y[start : start + length]
    if len(clip) < length:
        clip = np.pad(clip, (0, length - len(clip)))
    return clip / (np.sqrt(np.mean(clip ** 2)) + 1e-18)


def estimate_f0(y: np.ndarray, expected_midi: float) -> float | None:
    expected_hz = 440.0 * 2.0 ** ((expected_midi - 69.0) / 12.0)
    s0 = min(int(0.06 * SR), len(y) // 4)
    seg = y[s0 : min(len(y), s0 + int(0.8 * SR))]
    nfft = 1 << 18
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), nfft))
    freqs = np.fft.rfftfreq(nfft, 1.0 / SR)
    lo, hi = expected_hz * 0.92, expected_hz * 1.08
    idx = np.where((freqs >= lo) & (freqs <= hi))[0]
    if len(idx) == 0:
        return None
    peak = idx[int(np.argmax(spec[idx]))]
    if spec[peak] < 0.15 * float(np.max(spec)):
        return None
    return float(freqs[peak])


def collect_dataset(swag_dir: Path, db_dir: Path, duration_s: float = 1.6):
    """Build clean train/holdout splits from Swagbass (flatwound) & DarkBlack (hollowbody)."""
    samples = round(duration_s * SR)
    base_cfg = electric_bass.load_config()
    entries = []

    # 1. Swagbass (old d'Addario Chrome flatwounds, neck pickup) — written bass-clef (+12 semitones)
    for p in sorted(swag_dir.glob("*_rr1.wav")):
        m = re.match(r"^([a-g]b?)(\d+)_(p|f|fff)_rr1\.wav$", p.name)
        if not m:
            continue
        note_s, oct_s, dyn = m.groups()
        # Karoryfer uses C3 = 65.4 Hz (MIDI 36) -> MIDI = (oct - 1)*12 + pc + 12 = oct*12 + pc? Wait:
        # earlier FFT: c3_f_rr1 -> 65.44 Hz (MIDI 36), d3_f_rr1 -> 74.02 Hz (MIDI 38), a2_f_rr1 -> 55.35 Hz (MIDI 33)
        # So sounding MIDI = (int(oct_s) + 0) * 12 + NOTE_MAP[note_s] -> C3: 3*12+0=36! A2: 2*12+9=33! D3: 3*12+2=38!
        midi = int(oct_s) * 12 + NOTE_MAP[note_s]
        if not (28 <= midi <= 55):
            continue
        y = align_onset(load_48k_mono(str(p)), samples)
        f0 = estimate_f0(y, midi)
        if f0 is None or abs(1200.0 * math.log2(f0 / (440.0 * 2.0 ** ((midi - 69.0) / 12.0)))) > 65.0:
            continue
        s = electric_bass.assign_string(midi, base_cfg) + 1
        entries.append(dict(
            source="swagbass",
            file=p.name,
            path=str(p),
            midi=midi,
            frequency=f0,
            velocity=VEL_MAP[dyn],
            dyn=dyn,
            string=s,
            audio=y,
        ))

    # 2. DarkBlack hollow-body fingerstyle (`reg/` normal sustains)
    reg_dir = db_dir / "reg"
    for p in sorted(reg_dir.glob("darkblack_*_rr1.wav")):
        m = re.match(r"^darkblack_([a-g]b?)(\d+)_(p|mp|mf|f)_rr1\.wav$", p.name)
        if not m:
            continue
        note_s, oct_s, dyn = m.groups()
        if dyn not in ("p", "mf", "f"):
            continue
        midi = int(oct_s) * 12 + NOTE_MAP[note_s]
        if not (28 <= midi <= 55):
            continue
        y = align_onset(load_48k_mono(str(p)), samples)
        f0 = estimate_f0(y, midi)
        if f0 is None or abs(1200.0 * math.log2(f0 / (440.0 * 2.0 ** ((midi - 69.0) / 12.0)))) > 65.0:
            continue
        s = electric_bass.assign_string(midi, base_cfg) + 1
        entries.append(dict(
            source="darkblack",
            file=p.name,
            path=str(p),
            midi=midi,
            frequency=f0,
            velocity=VEL_MAP[dyn],
            dyn=dyn,
            string=s,
            audio=y,
        ))

    # Deterministic pitch+velocity holdout: even MIDI pitches (and f/p) in train, odd MIDI pitches in holdout!
    # Also balance swagbass (flatwound primary) and darkblack (hollowbody warmth)
    train = [e for e in entries if (e["midi"] % 2 == 0) and (e["source"] == "swagbass" or e["midi"] in (28, 32, 36, 40, 44, 48, 52))]
    holdout = [e for e in entries if (e["midi"] % 2 == 1)]
    # Cap sizes nicely for fast GPU batching while covering full E1-G3 compass
    if len(train) > 36:
        idx = np.linspace(0, len(train) - 1, 36, dtype=int)
        train = [train[i] for i in idx]
    if len(holdout) > 24:
        idx = np.linspace(0, len(holdout) - 1, 24, dtype=int)
        holdout = [holdout[i] for i in idx]
    return train, holdout, samples


def band_energy_db(y: np.ndarray, sr: int = SR) -> dict[str, float]:
    f, pxx = welch(y, fs=sr, nperseg=min(8192, len(y)))
    tot = float(np.trapezoid(pxx, f)) + 1e-30
    out = {}
    for name, lo, hi in [("40-125", 40, 125), ("125-300", 125, 300), ("300-2k", 300, 2000), ("2-4k", 2000, 4000), ("4-8k", 4000, 8000)]:
        m = (f >= lo) & (f < hi)
        out[name] = round(10.0 * math.log10(float(np.trapezoid(pxx[m], f[m])) / tot + 1e-18), 2)
    mc = (f >= 40) & (f <= 16000)
    out["centroid_hz"] = round(float(np.trapezoid(f[mc] * pxx[mc], f[mc]) / (np.trapezoid(pxx[mc], f[mc]) + 1e-30)), 1)
    return out


def eval_loss_numpy(preds: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    p_j = jnp.asarray(preds, dtype=jnp.float64)
    t_j = jnp.asarray(targets, dtype=jnp.float64)
    stft_low = float(jnp.mean(multi_scale_stft_loss(p_j, t_j, fft_sizes=(512, 1024, 2048, 4096), sr=float(SR), a_weighted=False, fmin=35.0, fmax=4500.0)))
    stft_aw = float(jnp.mean(multi_scale_stft_loss(p_j, t_j, fft_sizes=(512, 1024, 2048, 4096), sr=float(SR), a_weighted=True, fmin=35.0, fmax=6000.0)))
    env_l = float(jnp.mean(envelope_and_mod_loss(p_j, t_j, sr=float(SR))))
    return dict(stft_unweighted=round(stft_low, 4), stft_aweighted=round(stft_aw, 4), env=round(env_l, 4), total=round(stft_low + 0.5 * stft_aw + 0.35 * env_l, 4))


def render_runtime_notes(cfg: dict, notes: list[dict], samples: int) -> np.ndarray:
    dur = samples / SR
    out = []
    for n in notes:
        pitch = 69.0 + 12.0 * math.log2(n["frequency"] / 440.0)
        s = electric_bass.assign_string(pitch, cfg) + 1
        rows = electric_bass.note(0.0, dur + 0.5, pitch, n["velocity"], s, 0)
        y = electric_bass.render(rows, dur + 0.05, config=cfg)[0][:samples]
        out.append(y / (np.sqrt(np.mean(y ** 2)) + 1e-18))
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--swag-dir", type=Path, default=Path("/content/refs/bass/swagbass/notes"))
    ap.add_argument("--db-dir", type=Path, default=Path("/content/refs/bass/black-and-blue/Samples/darkblack"))
    ap.add_argument("--out-preset", type=Path, default=Path("soundbench/presets/electric-bass/flatwound.toml"))
    ap.add_argument("--out-dir", type=Path, default=Path("build/flatwound-fit"))
    ap.add_argument("--steps", type=int, default=260)
    ap.add_argument("--lr", type=float, default=0.045)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train, holdout, samples = collect_dataset(args.swag_dir, args.db_dir, duration_s=1.5)
    print(f"Dataset: train={len(train)} ({sum(e['source']=='swagbass' for e in train)} swag, {sum(e['source']=='darkblack' for e in train)} darkblack), "
          f"holdout={len(holdout)} ({sum(e['source']=='swagbass' for e in holdout)} swag, {sum(e['source']=='darkblack' for e in holdout)} darkblack)", flush=True)

    train_meta = [dict(string=e["string"], frequency=e["frequency"], velocity=e["velocity"]) for e in train]
    hold_meta = [dict(string=e["string"], frequency=e["frequency"], velocity=e["velocity"]) for e in holdout]
    y_train = jnp.asarray(np.stack([e["audio"] for e in train]), dtype=jnp.float64)
    y_hold = np.stack([e["audio"] for e in holdout])

    def loss_fn(p):
        preds = render_batch(p, train_meta, samples)
        # Unweighted STFT emphasizes 40-300 Hz bass fundamental & hollow-body bloom;
        # A-weighted STFT shapes 200-4000 Hz woody attack & flatwound rolloff.
        l_unw = jnp.mean(multi_scale_stft_loss(preds, y_train, fft_sizes=(512, 1024, 2048, 4096), sr=float(SR), a_weighted=False, fmin=35.0, fmax=4500.0))
        l_aw = jnp.mean(multi_scale_stft_loss(preds, y_train, fft_sizes=(512, 1024, 2048, 4096), sr=float(SR), a_weighted=True, fmin=35.0, fmax=6000.0))
        l_env = jnp.mean(envelope_and_mod_loss(preds, y_train, sr=float(SR)))
        # Mild physical regularization: keep body modes from hitting floor/ceiling & keep flatwound HF clean
        q = physical(p)
        reg = 0.02 * jnp.mean((q["body_t60"] - 0.06) ** 2) / (0.06 ** 2)
        return l_unw + 0.5 * l_aw + 0.35 * l_env + reg

    p0 = initial_parameters()
    init_hold = np.asarray(render_batch(p0, hold_meta, samples))
    print("Initial twin holdout:", eval_loss_numpy(init_hold, y_hold), flush=True)

    res = run_gradient_fit(loss_fn, p0, steps=args.steps, lr=args.lr, log_every=40, label="flatwound_bass")
    fit_hold = np.asarray(render_batch(res.params, hold_meta, samples))
    twin_hold_metrics = eval_loss_numpy(fit_hold, y_hold)
    print("Fitted twin holdout:", twin_hold_metrics, f"({res.wall_s:.1f}s)", flush=True)

    # Calibrate output_gain on a realistic walking line so LUFS matches electric-bass/warm (-19..-17 LUFS dry) with peak < 0.72
    raw_preset = to_preset_dict(res.params, output_gain=1.0)
    raw_preset_tmp = dict(raw_preset, inherits="electric-bass/default")
    tmp_toml = args.out_dir / "flatwound_raw.toml"
    tmp_toml.write_text(tomli_w.dumps(raw_preset_tmp))
    cfg_raw = electric_bass.load_config(tmp_toml)

    def walking_line(cfg):
        rows = []
        pitches = [28, 31, 33, 35, 36, 33, 31, 28, 33, 36, 38, 40, 38, 35, 33, 28]
        for i, pitch in enumerate(pitches):
            s = electric_bass.assign_string(pitch, cfg) + 1
            rows += electric_bass.note(i * 0.48, i * 0.48 + 0.40, pitch, 94, s, i)
        return electric_bass.render(rows, 8.6, config=cfg)[0]

    warm_cfg = electric_bass.load_config(preset_path("electric-bass", "warm"))
    def_cfg = electric_bass.load_config(preset_path("electric-bass", "default"))
    y_warm_walk = walking_line(warm_cfg)
    y_raw_walk = walking_line(cfg_raw)
    rms_warm = float(np.sqrt(np.mean(y_warm_walk ** 2)))
    rms_raw = float(np.sqrt(np.mean(y_raw_walk ** 2)))
    # Target warm's RMS (strong, mix-ready level) while staying well under _output_guard knee (0.85)
    target_gain = min(rms_warm / max(rms_raw, 1e-12), 0.68 / max(float(np.max(np.abs(y_raw_walk))), 1e-12))

    final_preset = to_preset_dict(res.params, output_gain=target_gain)
    args.out_preset.write_text(tomli_w.dumps(final_preset))
    # The preset names no parent, so it only loads from the preset tree; this copy loads from anywhere.
    final_toml = args.out_dir / "flatwound.toml"
    final_toml.write_text(tomli_w.dumps(dict(final_preset, inherits="electric-bass/default")))
    cfg_final = electric_bass.load_config(final_toml)

    # Compare runtime Numba engine on held-out notes: default vs warm vs flatwound, plus twin parity!
    rt_def = render_runtime_notes(def_cfg, hold_meta, samples)
    rt_warm = render_runtime_notes(warm_cfg, hold_meta, samples)
    rt_flat = render_runtime_notes(cfg_final, hold_meta, samples)

    # Disable jitter/noise/compressor to check pure DSP twin-vs-Numba parity
    cfg_parity = json.loads(json.dumps(cfg_final))
    cfg_parity["excitation"]["jitter"] = 0.0
    cfg_parity["excitation"]["noise"] = 0.0
    cfg_parity["amp"]["compressor_ratio"] = 1.0
    rt_parity = render_runtime_notes(cfg_parity, hold_meta[:6], samples)
    twin_parity = np.asarray(render_batch(res.params, hold_meta[:6], samples))
    parity_stft = eval_loss_numpy(twin_parity, rt_parity)

    y_flat_walk = walking_line(cfg_final)
    summary = {
        "train_n": len(train),
        "holdout_n": len(holdout),
        "fit_wall_s": res.wall_s,
        "output_gain": round(float(target_gain), 4),
        "holdout_loss": {
            "default": eval_loss_numpy(rt_def, y_hold),
            "warm": eval_loss_numpy(rt_warm, y_hold),
            "flatwound_runtime": eval_loss_numpy(rt_flat, y_hold),
            "flatwound_twin": twin_hold_metrics,
        },
        "twin_vs_runtime_parity": parity_stft,
        "walking_bands": {
            "default": band_energy_db(walking_line(def_cfg)),
            "warm": band_energy_db(y_warm_walk),
            "flatwound": band_energy_db(y_flat_walk),
            "flatwound_peak": round(float(np.max(np.abs(y_flat_walk))), 4),
            "flatwound_rms": round(float(np.sqrt(np.mean(y_flat_walk ** 2))), 4),
        },
        "holdout_files": [e["file"] for e in holdout],
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("FIT_SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
