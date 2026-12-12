"""JAX GPU spectral & formant calibrator for `organ/combo` and `organ/harmonium`.

Uses `jax_fit.dsp` (exact bilinear peaking EQ & 3rd-order Butterworth LP) and
`jax_fit.optimize.run_gradient_fit` (Optax Adam + cosine schedule) to calibrate
harmonic rolloff, rank balance, passive LC / wooden-chest formants, and HF
rolloff against Wikimedia Commons recordings of real combo organs (Vox
Continental, Farfisa) and parlor reed organs (César Franck harmonium, C-major
harmonium, C1/C#1 reeds), then calibrates `output_gain` and verifies zero
clipping, clean release decay, and low sharpness on the runtime engine.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import tomli_w
from scipy.signal import welch

from soundbench.scripts.models import organ
from soundbench.scripts.models.jax_fit.dsp import (
    butter1_hp_response,
    butter3_lp_response,
    peaking_eq_response,
)
from soundbench.scripts.models.jax_fit.optimize import run_gradient_fit
from soundbench.scripts.models.jax_fit.losses import partial_beating_metrics

jax.config.update("jax_enable_x64", True)

SR = 48000
BAND_EDGES = np.array([
    [60.0, 125.0],
    [125.0, 250.0],
    [250.0, 500.0],
    [500.0, 1000.0],
    [1000.0, 2000.0],
    [2000.0, 4000.0],
    [4000.0, 8000.0],
    [8000.0, 16000.0],
])


def read_mono_48k(path: Path) -> np.ndarray:
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(path),
        "-f", "f64le", "-ar", str(SR), "-ac", "1", "-",
    ])
    return np.frombuffer(raw, dtype=np.float64)


def octave_band_db(y: np.ndarray, sr: int = SR) -> np.ndarray:
    if y.ndim > 1:
        y = y.mean(axis=1)
    f, pxx = welch(y, fs=sr, nperseg=16384)
    tot = float(np.trapezoid(pxx, f)) + 1e-30
    vals = []
    for lo, hi in BAND_EDGES:
        m = (f >= lo) & (f < hi)
        vals.append(10.0 * math.log10(float(np.trapezoid(pxx[m], f[m])) / tot + 1e-18))
    return np.array(vals, dtype=np.float64)


def sharpness_proxy(y: np.ndarray, sr: int = SR) -> float:
    """Zwicker-style spectral sharpness proxy (weighted high-Bark energy ratio)."""
    if y.ndim > 1:
        y = y.mean(axis=1)
    f, pxx = welch(y, fs=sr, nperseg=8192)
    mask = (f >= 40.0) & (f <= 16000.0)
    f = f[mask]
    p = np.sqrt(np.maximum(pxx[mask], 1e-30))  # loudness-like amplitude proxy
    z = 13.0 * np.arctan(0.00076 * f) + 3.5 * np.arctan((f / 7500.0) ** 2)
    g = np.where(z <= 15.8, 1.0, 0.15 * np.exp(0.42 * (z - 15.8)) + 0.85)
    return round(float(0.11 * np.sum(p * g * z) / (np.sum(p) + 1e-30)), 3)


def _inv_sig(val, lo, hi):
    frac = np.clip((np.asarray(val, dtype=float) - np.asarray(lo, dtype=float)) / (np.asarray(hi, dtype=float) - np.asarray(lo, dtype=float)), 1e-4, 1.0 - 1e-4)
    return np.log(frac / (1.0 - frac))


def _fit_spectral_model(
    target_bands_db: np.ndarray,
    chord_pitches: list[int],
    rank_semis: list[float],
    init_spec: dict,
    bounds: dict,
    *,
    band_weights: np.ndarray,
    steps: int = 400,
    lr: float = 0.04,
    label: str = "organ_fit",
):
    """Differentiable JAX frequency-domain harmonic + formant + LP fitter."""
    # Precompute harmonic frequencies per (note, rank, h)
    max_h = 20
    n_notes = len(chord_pitches)
    n_ranks = len(rank_semis)
    h_idx = jnp.arange(1, max_h + 1, dtype=jnp.float64)  # (H,)
    even_mask = ((h_idx % 2) == 0).astype(jnp.float64)

    f0_mat = np.zeros((n_notes, n_ranks), dtype=np.float64)
    for ni, p in enumerate(chord_pitches):
        for ri, semi in enumerate(rank_semis):
            rp = p + semi
            while rp > 96:
                rp -= 12
            while rp < 24:
                rp += 12
            f0_mat[ni, ri] = 440.0 * (2.0 ** ((rp - 69.0) / 12.0))
    f0_j = jnp.asarray(f0_mat)  # (N, R)
    fh_j = f0_j[:, :, None] * h_idx[None, None, :]  # (N, R, H)
    valid_j = (fh_j < SR * 0.44).astype(jnp.float64)
    z_j = jnp.exp(-2j * jnp.pi * fh_j / float(SR))

    band_masks = jnp.asarray([
        ((np.asarray(fh_j) >= lo) & (np.asarray(fh_j) < hi)).astype(np.float64)
        for lo, hi in BAND_EDGES
    ])  # (B, N, R, H)
    target_j = jnp.asarray(target_bands_db, dtype=jnp.float64)
    w_j = jnp.asarray(band_weights, dtype=jnp.float64)

    def unpack(p):
        q = {}
        for k, (lo, hi) in bounds.items():
            lo_j = jnp.asarray(lo, dtype=jnp.float64)
            hi_j = jnp.asarray(hi, dtype=jnp.float64)
            q[k] = lo_j + (hi_j - lo_j) * jax.nn.sigmoid(p[k])
        return q

    p0 = {k: jnp.asarray(_inv_sig(init_spec[k], bounds[k][0], bounds[k][1]), dtype=jnp.float64) for k in bounds}

    def predict_bands(p):
        q = unpack(p)
        # Per-rank harmonic amplitudes: (N, R, H)
        roll = q["rolloff"][None, :, None]
        even = q["even_scale"][None, :, None]
        cut = q["cutoff_hz"][None, :, None]
        rk_gain = q["rank_gains"][None, :, None]

        a = (h_idx[None, None, :] ** (-roll)) / jnp.sqrt(1.0 + (fh_j / cut) ** 4)
        a = a * (1.0 + even_mask[None, None, :] * (even - 1.0)) * valid_j
        # Unit-RMS normalize each rank harmonic spectrum (matching _reed_harmonics)
        norm = jnp.sqrt(jnp.sum(a * a, axis=-1, keepdims=True) * 0.5 + 1e-12)
        a_norm = (a / norm) * rk_gain

        # Filter transfer function H(z) at each harmonic frequency
        H = butter1_hp_response(z_j, q["highpass_hz"], float(SR)) ** 2
        for fi in range(3):
            H = H * peaking_eq_response(z_j, q["formant_hz"][fi], q["formant_db"][fi], q["formant_q"][fi], float(SR))
        H = H * butter3_lp_response(z_j, q["lowpass_hz"], float(SR))

        power = (a_norm ** 2) * (jnp.abs(H) ** 2) * valid_j  # (N, R, H)
        tot = jnp.sum(power) + 1e-24
        band_p = jnp.sum(band_masks * power[None, :, :, :], axis=(1, 2, 3))
        return 10.0 * jnp.log10(band_p / tot + 1e-18)

    def loss_fn(p):
        pred = predict_bands(p)
        err = (pred - target_j) * w_j
        q = unpack(p)
        # Mild smoothness regularization on formant dB so formants stay musical, not extreme spikes
        reg = 0.015 * jnp.mean((q["formant_db"] / 6.0) ** 2)
        return jnp.mean(err ** 2) + reg

    res = run_gradient_fit(loss_fn, p0, steps=steps, lr=lr, log_every=100, label=label)
    q_fit = {k: np.asarray(v, dtype=float) for k, v in unpack(res.params).items()}
    pred_db = np.asarray(predict_bands(res.params), dtype=float)
    return q_fit, pred_db, float(res.fun)


def calibrate_output_gain(preset_dict: dict, tmp_path: Path, target_rms: float = 0.145) -> float:
    """Calibrate output_gain on a musical chord progression while keeping 8-note dense chords < 0.78 peak."""
    tmp_dict = dict(preset_dict, inherits="organ/default")
    tmp_path.write_text(tomli_w.dumps(tmp_dict))
    cfg = organ.load_config(tmp_path)

    # Musical 4-voice chord progression (Em7 - G - D - A)
    prog = []
    chords = [
        (0.0, 1.2, [40, 52, 59, 64, 67]),
        (1.3, 2.5, [43, 55, 59, 62, 67]),
        (2.6, 3.8, [38, 50, 57, 62, 66]),
        (3.9, 5.1, [45, 52, 57, 61, 64]),
    ]
    for t0, t1, pitches in chords:
        for p in pitches:
            prog.append({"pitch": p, "velocity": 84, "time": t0, "off": t1})
    y_prog = organ.render(prog, 5.8, cfg)
    rms = float(np.sqrt(np.mean(y_prog ** 2))) + 1e-12

    # Stress test: 8-note dense chord matching test_preset_stability
    stress = [{"pitch": p, "velocity": 127, "time": 0.0, "off": 0.5} for p in (36, 48, 55, 60, 64, 67, 72, 76)]
    y_stress = organ.render(stress, 1.5, cfg)
    peak_stress = float(np.max(np.abs(y_stress))) + 1e-12

    gain = min(target_rms / rms, 0.76 / peak_stress)
    return round(float(np.clip(gain, 0.05, 3.8)), 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refs-dir", type=Path, default=Path("/content/refs/organ"))
    ap.add_argument("--presets-dir", type=Path, default=Path("soundbench/presets/organ"))
    ap.add_argument("--out-dir", type=Path, default=Path("build/organ-fit"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load real reference spectral targets
    vox_db = octave_band_db(read_mono_48k(args.refs_dir / "vox_continental.ogg"))
    farf_db = octave_band_db(read_mono_48k(args.refs_dir / "ns2_farfisa.ogg"))
    franck_db = octave_band_db(read_mono_48k(args.refs_dir / "franck_harmonium.ogg"))
    c1_db = octave_band_db(read_mono_48k(args.refs_dir / "harmonium_c1_cis1.ogg"))
    cmaj_db = octave_band_db(read_mono_48k(args.refs_dir / "harmonium_cmaj.wav"))

    print("Refs octave bands (60..16k Hz):")
    print("  vox_continental:", np.round(vox_db, 1))
    print("  ns2_farfisa:    ", np.round(farf_db, 1))
    print("  franck_harmonium:", np.round(franck_db, 1))
    print("  harmonium_cmaj: ", np.round(cmaj_db, 1))

    # ------------------------------------------------------------------
    # 1. Fit `organ/combo` (1960s Farfisa / Vox Continental transistor-reed combo)
    # ------------------------------------------------------------------
    # Target blends Vox Continental full-range warmth (60-500 Hz) with Vox+Farfisa
    # reedy midrange & controlled HF rolloff (never shrill above 4 kHz).
    combo_target = np.array([
        vox_db[0],                         # 60-125: warm 16' foundation
        vox_db[1],                         # 125-250: warm bass/low-mid
        0.55 * vox_db[2] + 0.45 * farf_db[2],  # 250-500
        0.50 * vox_db[3] + 0.50 * farf_db[3],  # 500-1k: reedy presence
        0.55 * vox_db[4] + 0.45 * farf_db[4],  # 1-2k: bright-yet-warm reed
        0.55 * vox_db[5] + 0.45 * farf_db[5],  # 2-4k: Vox/Farfisa bite (-13..-14 dB)
        0.65 * vox_db[6] + 0.35 * farf_db[6],  # 4-8k: smooth vintage rolloff (-30 dB)
        min(vox_db[7], -38.0),             # 8-16k: clean zero-hiss rolloff
    ])
    combo_pitches = [45, 48, 52, 55, 57, 60, 64, 67, 69, 72]
    combo_semis = [-12.0, 0.0, 12.0, 19.0]  # 16' flute, 8' reed+flute, 4' reed, 2-2/3' mixture
    combo_init = dict(
        rolloff=np.array([1.75, 1.05, 1.15, 1.35]),
        even_scale=np.array([0.35, 0.85, 0.90, 0.70]),
        cutoff_hz=np.array([950.0, 2900.0, 3200.0, 3400.0]),
        rank_gains=np.array([0.85, 1.00, 0.65, 0.32]),
        highpass_hz=55.0,
        lowpass_hz=3100.0,
        formant_hz=np.array([420.0, 1250.0, 2450.0]),
        formant_q=np.array([1.1, 1.35, 1.4]),
        formant_db=np.array([2.5, 3.0, 2.0]),
    )
    combo_bounds = dict(
        rolloff=(np.array([1.2, 0.70, 0.75, 0.90]), np.array([2.4, 1.65, 1.80, 2.10])),
        even_scale=(np.array([0.15, 0.45, 0.45, 0.35]), np.array([0.85, 1.25, 1.25, 1.15])),
        cutoff_hz=(np.array([450.0, 1600.0, 1800.0, 1800.0]), np.array([1800.0, 4800.0, 5200.0, 5200.0])),
        rank_gains=(np.array([0.35, 0.70, 0.25, 0.10]), np.array([1.45, 1.40, 1.15, 0.75])),
        highpass_hz=(35.0, 95.0),
        lowpass_hz=(1800.0, 4400.0),
        formant_hz=(np.array([260.0, 750.0, 1750.0]), np.array([720.0, 1700.0, 3200.0])),
        formant_q=(np.array([0.7, 0.8, 0.8]), np.array([2.2, 2.6, 2.6])),
        formant_db=(np.array([-5.0, -4.0, -5.0]), np.array([7.5, 8.0, 7.0])),
    )
    combo_q, combo_pred, combo_loss = _fit_spectral_model(
        combo_target, combo_pitches, combo_semis, combo_init, combo_bounds,
        band_weights=np.array([0.9, 1.0, 1.2, 1.3, 1.3, 1.3, 1.2, 0.8]),
        steps=450, lr=0.04, label="organ_combo",
    )

    combo_preset = {
        "inherits": "default",
        "engine": {
            "output_gain": 1.0,
            "tail_seconds": 1.2,
        },
        "drawbars": {
            "registration": "608640000",
        },
        "contacts": {
            "click_gain": 0.016,
            "click_decay_s": 0.0028,
            "release_s": 0.022,
        },
        "preamp": {
            "drive": 1.15,
        },
        "leslie": {
            "enabled": False,
        },
        "voice": {
            "kind": "combo",
            "attack_s": 0.0045,
            "release_s": 0.024,
            "vibrato_hz": 5.85,
            "vibrato_cents": 16.5,
            "vibrato_am": 0.055,
            "tuning_scatter_cents": 0.6,
            "ripple_db": 0.8,
            "stereo_width": 0.22,
            "harmonic_attack_lag": 0.0,
            "click_lo_hz": 850.0,
            "click_hi_hz": 2400.0,
            "breath_gain": 0.0,
            "highpass_hz": round(float(combo_q["highpass_hz"]), 1),
            "lowpass_hz": round(float(combo_q["lowpass_hz"]), 1),
            "lowpass_order": 3,
            "preamp_asymmetry": 0.14,
            "formant_hz": [round(float(x), 1) for x in combo_q["formant_hz"]],
            "formant_q": [round(float(x), 3) for x in combo_q["formant_q"]],
            "formant_db": [round(float(x), 2) for x in combo_q["formant_db"]],
            "ranks": [
                {
                    "semitones": float(combo_semis[i]),
                    "detune_cents": float([0.0, 0.0, 0.4, -0.5][i]),
                    "gain": round(float(combo_q["rank_gains"][i]), 4),
                    "rolloff": round(float(combo_q["rolloff"][i]), 4),
                    "even_scale": round(float(combo_q["even_scale"][i]), 4),
                    "cutoff_hz": round(float(combo_q["cutoff_hz"][i]), 1),
                    "drawbar": int([0, 2, 3, 4][i]),
                }
                for i in range(4)
            ],
        },
    }
    combo_preset["engine"]["output_gain"] = calibrate_output_gain(combo_preset, args.out_dir / "combo_tmp.toml", target_rms=0.145)
    (args.presets_dir / "combo.toml").write_text(tomli_w.dumps(combo_preset))

    # ------------------------------------------------------------------
    # 2. Fit `organ/harmonium` (warm breathing chamber parlor reed organ)
    # ------------------------------------------------------------------
    # Anchor primarily on César Franck French parlor harmonium (rich wooden body,
    # smooth 2-4 kHz rolloff) with gentle upper-reed presence from C-major harmonium.
    harm_target = np.array([
        min(franck_db[0], -16.0),                  # 60-125: subtle parlor warmth
        0.75 * franck_db[1] + 0.25 * (-9.5),       # 125-250: warm chest body
        franck_db[2],                              # 250-500: woody fundamental chest (-3.3 dB)
        franck_db[3],                              # 500-1k: warm free-reed heart (-4.1 dB)
        0.75 * franck_db[4] + 0.25 * cmaj_db[4],   # 1-2k: gentle reed sheen (-9.6 dB)
        0.80 * franck_db[5] + 0.20 * cmaj_db[5],   # 2-4k: mellow parlor wood (-21 dB)
        0.85 * franck_db[6] + 0.15 * cmaj_db[6],   # 4-8k: dark warm wood (-38 dB)
        min(franck_db[7], -46.0),                  # 8-16k: soft silence
    ])
    harm_pitches = [48, 52, 55, 57, 60, 62, 64, 67, 69, 72]
    harm_semis = [-12.0, 0.0, 0.0, 12.0]  # warm 16' bourdon, 8' principal reed, 8' celeste/detuned reed, soft 4'
    harm_init = dict(
        rolloff=np.array([1.55, 1.15, 1.25, 1.50]),
        even_scale=np.array([0.85, 0.92, 0.90, 0.80]),
        cutoff_hz=np.array([1100.0, 1900.0, 1750.0, 2200.0]),
        rank_gains=np.array([0.45, 1.00, 0.78, 0.24]),
        highpass_hz=68.0,
        lowpass_hz=2100.0,
        formant_hz=np.array([340.0, 820.0, 1650.0]),
        formant_q=np.array([1.15, 1.25, 1.3]),
        formant_db=np.array([3.5, 2.5, -1.5]),
    )
    harm_bounds = dict(
        rolloff=(np.array([1.0, 0.80, 0.85, 1.00]), np.array([2.2, 1.85, 1.95, 2.30])),
        even_scale=(np.array([0.45, 0.55, 0.55, 0.45]), np.array([1.25, 1.25, 1.25, 1.15])),
        cutoff_hz=(np.array([500.0, 1000.0, 950.0, 1100.0]), np.array([2000.0, 3200.0, 3000.0, 3600.0])),
        rank_gains=(np.array([0.18, 0.70, 0.45, 0.08]), np.array([0.85, 1.35, 1.15, 0.55])),
        highpass_hz=(40.0, 120.0),
        lowpass_hz=(1250.0, 3000.0),
        formant_hz=(np.array([220.0, 560.0, 1200.0]), np.array([540.0, 1200.0, 2400.0])),
        formant_q=(np.array([0.7, 0.8, 0.8]), np.array([2.2, 2.4, 2.4])),
        formant_db=(np.array([-4.0, -4.0, -7.0]), np.array([7.5, 7.5, 5.0])),
    )
    harm_q, harm_pred, harm_loss = _fit_spectral_model(
        harm_target, harm_pitches, harm_semis, harm_init, harm_bounds,
        band_weights=np.array([0.6, 1.0, 1.3, 1.3, 1.3, 1.2, 1.0, 0.7]),
        steps=450, lr=0.04, label="organ_harmonium",
    )

    harm_preset = {
        "inherits": "default",
        "engine": {
            "output_gain": 1.0,
            "tail_seconds": 1.4,
        },
        "drawbars": {
            "registration": "408300000",
        },
        "contacts": {
            "click_gain": 0.0022,
            "click_decay_s": 0.009,
            "release_s": 0.072,
        },
        "preamp": {
            "drive": 0.65,
        },
        "leslie": {
            "enabled": False,
        },
        "voice": {
            "kind": "harmonium",
            "attack_s": 0.036,
            "release_s": 0.072,
            "vibrato_hz": 0.0,
            "vibrato_cents": 0.0,
            "vibrato_am": 0.0,
            "bellows_hz": 0.44,
            "bellows_depth": 0.11,
            "chest_sag": 0.018,
            "pitch_sag_cents": 3.2,
            "swell_dark_hz": 950.0,
            "tuning_scatter_cents": 2.1,
            "ripple_db": 1.4,
            "stereo_width": 0.28,
            "harmonic_attack_lag": 0.42,
            "click_lo_hz": 240.0,
            "click_hi_hz": 950.0,
            "breath_gain": 0.0026,
            "highpass_hz": round(float(harm_q["highpass_hz"]), 1),
            "lowpass_hz": round(float(harm_q["lowpass_hz"]), 1),
            "lowpass_order": 3,
            "preamp_asymmetry": 0.06,
            "formant_hz": [round(float(x), 1) for x in harm_q["formant_hz"]],
            "formant_q": [round(float(x), 3) for x in harm_q["formant_q"]],
            "formant_db": [round(float(x), 2) for x in harm_q["formant_db"]],
            "ranks": [
                {
                    "semitones": float(harm_semis[i]),
                    "detune_cents": float([-1.4, 0.0, 3.6, 1.8][i]),
                    "gain": round(float(harm_q["rank_gains"][i]), 4),
                    "rolloff": round(float(harm_q["rolloff"][i]), 4),
                    "even_scale": round(float(harm_q["even_scale"][i]), 4),
                    "cutoff_hz": round(float(harm_q["cutoff_hz"][i]), 1),
                    "drawbar": int([0, 2, 2, 3][i]),
                }
                for i in range(4)
            ],
        },
    }
    harm_preset["engine"]["output_gain"] = calibrate_output_gain(harm_preset, args.out_dir / "harm_tmp.toml", target_rms=0.145)
    (args.presets_dir / "harmonium.toml").write_text(tomli_w.dumps(harm_preset))

    # Runtime verification & metrics on musical chord progression + held note beating
    def eval_preset(name: str):
        cfg = organ.load_config(args.presets_dir / f"{name}.toml")
        prog = []
        for t0, t1, pitches in [
            (0.0, 1.4, [45, 52, 57, 60, 64]),
            (1.5, 2.9, [48, 55, 60, 64, 67]),
            (3.0, 4.4, [43, 50, 55, 59, 62]),
            (4.5, 5.9, [40, 52, 55, 59, 64]),
        ]:
            for p in pitches:
                prog.append({"pitch": p, "velocity": 84, "time": t0, "off": t1})
        y = organ.render(prog, 6.8, cfg)
        held = organ.render([{"pitch": 60, "velocity": 84, "time": 0.0, "off": 2.4}], 2.8, cfg).mean(axis=1)
        beat = partial_beating_metrics(held[int(0.2 * SR) : int(2.2 * SR)], 261.63, SR)
        stress = organ.render([{"pitch": p, "velocity": 127, "time": 0.0, "off": 0.5} for p in (36, 48, 55, 60, 64, 67, 72, 76)], 1.5, cfg)
        return dict(
            output_gain=cfg["engine"]["output_gain"],
            prog_bands_db=[round(float(x), 1) for x in octave_band_db(y)],
            prog_sharpness=sharpness_proxy(y),
            prog_peak=round(float(np.max(np.abs(y))), 4),
            prog_rms=round(float(np.sqrt(np.mean(y ** 2))), 4),
            stress_peak=round(float(np.max(np.abs(stress))), 4),
            stress_tail_rms=float(np.std(stress[-4800:])),
            held_beating=beat,
        )

    summary = {
        "references": {
            "vox_continental_bands": [round(float(x), 1) for x in vox_db],
            "ns2_farfisa_bands": [round(float(x), 1) for x in farf_db],
            "franck_harmonium_bands": [round(float(x), 1) for x in franck_db],
            "harmonium_cmaj_bands": [round(float(x), 1) for x in cmaj_db],
            "vox_sharpness": sharpness_proxy(read_mono_48k(args.refs_dir / "vox_continental.ogg")),
            "farfisa_sharpness": sharpness_proxy(read_mono_48k(args.refs_dir / "ns2_farfisa.ogg")),
            "franck_sharpness": sharpness_proxy(read_mono_48k(args.refs_dir / "franck_harmonium.ogg")),
        },
        "combo": {
            "fit_loss": round(combo_loss, 4),
            "target_bands": [round(float(x), 1) for x in combo_target],
            "fitted_twin_bands": [round(float(x), 1) for x in combo_pred],
            "runtime": eval_preset("combo"),
        },
        "harmonium": {
            "fit_loss": round(harm_loss, 4),
            "target_bands": [round(float(x), 1) for x in harm_target],
            "fitted_twin_bands": [round(float(x), 1) for x in harm_pred],
            "runtime": eval_preset("harmonium"),
        },
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("ORGAN_FIT_SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
