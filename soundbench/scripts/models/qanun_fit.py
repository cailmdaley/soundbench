"""Differentiable JAX GPU fitter, held-out evaluator, and audition builder for `qanun`.

Fits shared triple-course nylon/PVDF zither physics (contractive 33-tap FIR loop
loss across six register anchors, two-stage allpass dispersion, symmetric triple-
course detuning and risha sweep delay, fractional pluck-point comb, dual skin-snap
and horn-plectrum attack transients, parchment bridge nonlinearity, and a signed-
residue 24-mode stretched-skin bridge + trapezoidal wooden soundbox resonator bank)
to curated isolated studio kanun notes, holding out >=30% of pitches across all
registers.

Verifies exact 48 kHz Numba runtime parity against the JAX twin and exports
loudness-matched (-23 LUFS) held-out audition WAVs, a 14s Cairo Maqam Rast/Bayati
etude (mandal quarter tones, tremolos, and glissandos), a 4-panel diagnostic PNG,
and `metrics.json`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import shutil
import time

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mido
import numpy as np
import optax
import pyloudnorm
from scipy.signal import resample_poly
import soundfile as sf

from soundbench.scripts.models import qanun
from soundbench.scripts.models.jax_fit.losses import a_weight_linear, stft_mag_jax
from soundbench.scripts.models.jax_fit.report import match_lufs
from soundbench.scripts.models.qanun import (
    DC_HP_HZ,
    MAX_PITCH,
    MIN_DECAY_RATE,
    MIN_PITCH,
    SR,
    TAPS,
    load_config,
)
from soundbench.scripts.models.string_fit import hearing

jax.config.update("jax_enable_x64", True)

REG_MIDI = np.array([45.0, 53.0, 62.0, 71.0, 80.0, 88.0], dtype=np.float64)
DECAY_HZ = np.array([120.0, 240.0, 480.0, 960.0, 1920.0, 3840.0, 7680.0, 14000.0, 24000.0], dtype=np.float64)
THIRD_OCT_CENTERS = 1000.0 * 2.0 ** (np.arange(-9, 12) / 3.0)  # ~125 Hz .. 12.7 kHz


# ---------------------------------------------------------------------------
# Dataset loading & consistent 5 ms pre-roll onset alignment
# ---------------------------------------------------------------------------

def load_mono_48k(path: Path) -> np.ndarray:
    y, sr = sf.read(path, dtype="float64", always_2d=True)
    x = y.mean(axis=1)
    if sr != SR:
        g = math.gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g)
    return np.asarray(x, dtype=np.float64)


def align_onset(x: np.ndarray, pre_ms: float = 5.0, sr: int = SR) -> np.ndarray:
    """Align a note clip so the pluck attack rises cleanly at `pre_ms` from sample 0."""
    win = max(16, round(0.002 * sr))
    e = np.sqrt(np.convolve(x * x, np.ones(win) / win, mode="same"))
    head = min(len(e), round(0.16 * sr))
    pk_idx = int(np.argmax(e[:head]))
    pk_val = float(e[pk_idx]) + 1e-12
    floor = float(np.percentile(e[: max(1, pk_idx)], 15)) if pk_idx > 16 else 0.0
    thresh = floor + 0.06 * (pk_val - floor)
    below = np.flatnonzero(e[:pk_idx] <= thresh)
    i_on = int(below[-1]) if len(below) else 0
    pre = round(pre_ms * 1e-3 * sr)
    if i_on >= pre:
        return x[i_on - pre :].copy()
    return np.pad(x, (pre - i_on, 0))


def load_curated_dataset(dataset_dir: Path, *, fit_seconds: float = 1.20, eval_seconds: float = 1.50):
    """Load the staged chromatic kanun dataset with strictly disjoint train/held-out splits."""
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing curated dataset manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    fit_samples = round(fit_seconds * SR)
    eval_samples = round(eval_seconds * SR)

    train_notes, held_notes = [], []
    for entry in manifest["notes"]:
        wav_path = dataset_dir / entry["wav"]
        if not wav_path.exists():
            raise FileNotFoundError(f"missing curated clip: {wav_path}")
        aligned = align_onset(load_mono_48k(wav_path), pre_ms=5.0, sr=SR)

        # Prepare fixed-length training clip (fade out last 10 ms to avoid truncation click).
        valid_fit = min(len(aligned), fit_samples)
        y_fit = aligned[:valid_fit].copy()
        fade_f = min(480, valid_fit // 6)
        if fade_f > 8:
            y_fit[-fade_f:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_f)))
        rms_fit = float(np.sqrt(np.mean(y_fit ** 2)) + 1e-12)
        y_fit = y_fit * (0.05 / rms_fit)
        if valid_fit < fit_samples:
            y_fit = np.pad(y_fit, (0, fit_samples - valid_fit))

        # Prepare evaluation clip (up to 1.50 s for full ERB hearing + Schroeder T20/T30).
        valid_eval = min(len(aligned), eval_samples)
        y_eval = aligned[:valid_eval].copy()
        fade_e = min(640, valid_eval // 6)
        if fade_e > 8:
            y_eval[-fade_e:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_e)))
        rms_eval = float(np.sqrt(np.mean(y_eval ** 2)) + 1e-12)
        y_eval = y_eval * (0.05 / rms_eval)
        if valid_eval < eval_samples:
            y_eval = np.pad(y_eval, (0, eval_samples - valid_eval))

        item = dict(
            id=int(entry["id"]),
            wav=entry["wav"],
            split=entry["split"],
            nominal_midi=int(entry["nominal_midi"]),
            midi=float(entry["midi_exact"]),
            frequency=float(entry["f0_hz"]),
            stiffness_B=float(entry.get("stiffness_B", 0.0)),
            snr_db=float(entry.get("snr_db", 50.0)),
            duration_s=round(valid_eval / SR, 4),
            valid_samples=valid_fit,
            valid_eval_samples=valid_eval,
            audio=y_fit,
            audio_eval=y_eval,
        )
        if entry["split"] == "heldout":
            held_notes.append(item)
        else:
            train_notes.append(item)

    train_notes.sort(key=lambda r: r["midi"])
    held_notes.sort(key=lambda r: r["midi"])
    # Verify strict train/held-out disjointness across clips and nominal pitches.
    train_midis = {r["nominal_midi"] for r in train_notes}
    held_midis = {r["nominal_midi"] for r in held_notes}
    if train_midis & held_midis:
        raise ValueError(f"train/heldout pitch overlap detected: {sorted(train_midis & held_midis)}")
    if len(held_notes) / max(1, len(train_notes) + len(held_notes)) < 0.30:
        raise ValueError("held-out split must contain >=30% of notes")
    return train_notes, held_notes, manifest


# ---------------------------------------------------------------------------
# Differentiable JAX Physical Twin (exact match to `qanun.py`)
# ---------------------------------------------------------------------------

def _fft_size(seconds: float) -> int:
    return 1 << math.ceil(math.log2(max(seconds + 0.5, 2.7) * SR))


def _interp_reg_1d_jax(pitch: jnp.ndarray, reg_midi: jnp.ndarray, values: jnp.ndarray) -> jnp.ndarray:
    return jnp.interp(pitch, reg_midi, values)


def _interp_reg_2d_jax(pitch: jnp.ndarray, reg_midi: jnp.ndarray, values: jnp.ndarray) -> jnp.ndarray:
    return jax.vmap(lambda col: jnp.interp(pitch, reg_midi, col), in_axes=1)(values)


def fir_loss_33_jax(rates: jnp.ndarray, f0: jnp.ndarray, log_decay_hz: jnp.ndarray) -> jnp.ndarray:
    """Differentiable 33-tap contractive minimum-phase FIR matching `qanun._design_loss_33`."""
    grid = jnp.linspace(0.0, SR / 2.0, 257)
    rate = jnp.interp(jnp.log(jnp.maximum(grid, 1.0)), log_decay_hz, rates)
    rate = jnp.maximum(rate, MIN_DECAY_RATE)
    target = jnp.exp(-2.0 * rate / jnp.maximum(f0, 20.0))
    center = float(TAPS - 1)
    n_lin = 2 * TAPS - 1
    spectrum = target * jnp.exp(-2j * jnp.pi * grid * center / SR)
    linear = jnp.fft.irfft(spectrum, 512)[:n_lin] * jnp.hamming(n_lin)
    n_cep = 16384
    spec_c = jnp.fft.fft(linear, n_cep)
    mag = jnp.sqrt(spec_c.real * spec_c.real + spec_c.imag * spec_c.imag + 1e-18)
    log_m = 0.5 * jnp.log(mag + 1e-7 * jnp.min(mag))
    cep = jnp.fft.ifft(log_m).real
    causal = jnp.concatenate((
        jnp.ones(1),
        jnp.full(n_cep // 2 - 1, 2.0),
        jnp.ones(1),
        jnp.zeros(n_cep // 2 - 1),
    ))
    h = jnp.fft.ifft(jnp.exp(jnp.fft.fft(cep * causal))).real[:TAPS]
    spec_h = jnp.fft.fft(h, n_cep)
    resp = jnp.sqrt(spec_h.real * spec_h.real + spec_h.imag * spec_h.imag + 1e-18)
    bound = jnp.max(resp) + (jnp.pi / float(n_cep)) * jnp.sum(jnp.arange(TAPS) * jnp.abs(h))
    return h * jnp.minimum(1.0, (1.0 - 1e-7) / bound)


def discrete_loop_jax(
    f: jnp.ndarray,
    z: jnp.ndarray,
    pitch: jnp.ndarray,
    rates_reg: jnp.ndarray,
    stages_reg: jnp.ndarray,
    member_rate: jnp.ndarray,
    reg_midi: jnp.ndarray,
    log_decay_hz: jnp.ndarray,
) -> jnp.ndarray:
    """Exact 33-tap FIR, 2-stage allpass dispersion, and Thiran loop matching `qanun._loop_coeffs`."""
    p_clamped = jnp.clip(pitch, MIN_PITCH, MAX_PITCH)
    low = jnp.floor(p_clamped)
    frac = p_clamped - low
    f_lo = 440.0 * (2.0 ** ((low - 69.0) / 12.0))
    f_hi = 440.0 * (2.0 ** ((low + 1.0 - 69.0) / 12.0))
    rates_lo = _interp_reg_2d_jax(low, reg_midi, rates_reg) * member_rate
    rates_hi = _interp_reg_2d_jax(low + 1.0, reg_midi, rates_reg) * member_rate
    h = (1.0 - frac) * fir_loss_33_jax(rates_lo, f_lo, log_decay_hz) + frac * fir_loss_33_jax(rates_hi, f_hi, log_decay_hz)
    stages = (1.0 - frac) * _interp_reg_2d_jax(low, reg_midi, stages_reg) + frac * _interp_reg_2d_jax(low + 1.0, reg_midi, stages_reg)

    f0 = 440.0 * (2.0 ** ((pitch - 69.0) / 12.0))
    w0 = 2.0 * jnp.pi * f0 / SR
    phase = -jnp.angle(jnp.sum(h * jnp.exp(-1j * w0 * jnp.arange(TAPS))))
    t_half = jnp.tan(0.5 * w0)
    phase = phase + jnp.sum(2.0 * jnp.arctan(((1.0 - stages) / (1.0 + stages)) * t_half))
    delay = jnp.maximum(1.5, SR / f0 - phase / w0)
    integer = jnp.floor(delay - 0.5)
    u = jnp.tan(0.5 * w0 * (delay - integer))
    ap = (t_half - u) / (t_half + u)

    nfft = (f.shape[0] - 1) * 2
    loop = (
        (z ** integer)
        * ((ap + z) / (1.0 + ap * z))
        * ((stages[0] + z) / (1.0 + stages[0] * z))
        * ((stages[1] + z) / (1.0 + stages[1] * z))
        * jnp.fft.rfft(h, nfft)
    )
    return loop


def body_response_jax(
    z: jnp.ndarray,
    mode_hz: jnp.ndarray,
    mode_t60: jnp.ndarray,
    mode_w: jnp.ndarray,
    direct: jnp.ndarray,
) -> jnp.ndarray:
    """Parallel peak-normalized causal skin-bridge + soundbox bank matching `qanun.modal_bank`."""
    def step(acc, mode):
        hz, t60, w = mode
        r = jnp.exp(-jnp.log(1000.0) / (SR * t60))
        ang = 2.0 * jnp.pi * hz / SR
        b0 = (1.0 - r) * jnp.abs(1.0 - r * jnp.exp(-2j * ang))
        return acc + w * b0 / (1.0 - 2.0 * r * jnp.cos(ang) * z + (r * r) * (z * z)), None

    total, _ = jax.lax.scan(step, jnp.zeros_like(z), (mode_hz, mode_t60, mode_w))
    return direct + total


def transient_biquad_jax(z: jnp.ndarray, hz: jnp.ndarray, t60: jnp.ndarray) -> jnp.ndarray:
    """Peak-normalized 2-pole resonator matching `qanun._transient_biquad`."""
    r = jnp.exp(-jnp.log(1000.0) / (SR * t60))
    w = 2.0 * jnp.pi * hz / SR
    b0 = (1.0 - r) * jnp.abs(1.0 - r * jnp.exp(-2j * w))
    return b0 / (1.0 - 2.0 * r * jnp.cos(w) * z + (r * r) * (z * z))


def init_fit_params(config: dict, train_notes: list[dict]):
    """Initialize unconstrained JAX latents from the physical qanun preset prior."""
    s, x, sb, bx = config["strings"], config["excitation"], config["skin_bridge"], config["soundbox"]
    reg_midi = np.asarray(s["register_midi"], dtype=np.float64)
    decay_hz = np.asarray(s["decay_hz"], dtype=np.float64)
    rates_init = np.log(1000.0) / np.asarray(s["decay_t60"], dtype=np.float64)  # (6, 9)

    # Anchor base frequency curve to mid-register (index 2 = MIDI 62) and represent register scaling smoothly.
    ref_rates = rates_init[2]
    base_inc = np.maximum(np.diff(np.r_[MIN_DECAY_RATE, ref_rates]), 0.05)
    base_loss = np.log(base_inc)
    reg_scale = np.log(np.clip(rates_init[:, 0] / ref_rates[0], 0.25, 5.0))
    reg_tilt = np.zeros(len(reg_midi), dtype=np.float64)

    stages_init = np.asarray(s["dispersion_stages"], dtype=np.float64)
    stages_logit = np.log(np.clip(-stages_init / np.maximum(0.45 + stages_init, 0.02), 0.05, 10.0))

    d_init = float(np.clip(abs(s["course_detune_cents"][2]), 1.6, 3.9))
    detune_logit = math.log((d_init - 1.5) / max(4.0 - d_init, 0.05))
    taper_init = float(np.clip(s.get("detune_register_taper", 0.25), 0.02, 0.43))
    taper_logit = math.log(taper_init / max(0.45 - taper_init, 0.02))
    w_out_init = float(np.clip(s["course_weights"][0], 0.27, 0.37))
    w_out_logit = math.log((w_out_init - 0.26) / max(0.38 - w_out_init, 0.01))

    pos_init = np.clip(np.asarray(x["position"], dtype=np.float64), 0.07, 0.39)
    pos_logit = np.log((pos_init - 0.06) / (0.40 - pos_init))
    comb_init = float(np.clip(x["pluck_comb"], 0.28, 0.94))
    comb_logit = math.log((comb_init - 0.25) / (0.97 - comb_init))
    spread_init = float(np.clip(x["course_position_spread"], 0.005, 0.028))
    spread_logit = math.log((spread_init - 0.004) / (0.030 - spread_init))

    n_sb = len(sb["frequency_hz"])
    n_bx = len(bx["frequency_hz"])
    base_mode_hz = np.concatenate((np.asarray(sb["frequency_hz"], dtype=np.float64), np.asarray(bx["frequency_hz"], dtype=np.float64)))
    base_mode_t60 = np.concatenate((np.asarray(sb["t60_seconds"], dtype=np.float64), np.asarray(bx["t60_seconds"], dtype=np.float64)))
    base_mode_w = np.concatenate((np.asarray(sb["weights"], dtype=np.float64), np.asarray(bx["weights"], dtype=np.float64)))
    init_mode_w = np.arctanh(np.clip(base_mode_w / 6.0, -0.85, 0.85))
    is_skin_mode = np.concatenate((np.ones(n_sb, dtype=bool), np.zeros(n_bx, dtype=bool)))

    n_notes = len(train_notes)
    params = dict(
        base_loss=jnp.asarray(base_loss, dtype=jnp.float64),
        reg_scale=jnp.asarray(reg_scale, dtype=jnp.float64),
        reg_tilt=jnp.asarray(reg_tilt, dtype=jnp.float64),
        stages=jnp.asarray(stages_logit, dtype=jnp.float64),
        course_detune=jnp.asarray(detune_logit, dtype=jnp.float64),
        detune_taper=jnp.asarray(taper_logit, dtype=jnp.float64),
        course_outer_w=jnp.asarray(w_out_logit, dtype=jnp.float64),
        course_decay_ends=jnp.asarray([math.log(s["course_decay_rates"][0]), math.log(s["course_decay_rates"][2])], dtype=jnp.float64),
        pick_ms=jnp.asarray(np.log(np.asarray(x["pick_ms"], dtype=np.float64)), dtype=jnp.float64),
        lowpass_hz=jnp.asarray(np.log(np.asarray(x["lowpass_hz"], dtype=np.float64)), dtype=jnp.float64),
        position=jnp.asarray(pos_logit, dtype=jnp.float64),
        pluck_comb=jnp.asarray(comb_logit, dtype=jnp.float64),
        course_delay=jnp.asarray(math.log(float(np.clip(x["course_delay_ms"], 0.45, 2.2))), dtype=jnp.float64),
        course_spread=jnp.asarray(spread_logit, dtype=jnp.float64),
        skin_snap_hz=jnp.asarray(math.log(float(x["skin_snap_hz"])), dtype=jnp.float64),
        skin_snap_t60=jnp.asarray(math.log(float(x["skin_snap_t60"])), dtype=jnp.float64),
        skin_snap_gain=jnp.asarray(math.log(max(float(x["skin_snap_gain"]), 1e-4)), dtype=jnp.float64),
        pick_click_hz=jnp.asarray(math.log(float(x["pick_click_hz"])), dtype=jnp.float64),
        pick_click_t60=jnp.asarray(math.log(float(x["pick_click_t60"])), dtype=jnp.float64),
        pick_click_gain=jnp.asarray(math.log(max(float(x["pick_click_gain"]), 1e-4)), dtype=jnp.float64),
        mode_freq=jnp.zeros(n_sb + n_bx, dtype=jnp.float64),
        mode_t60=jnp.zeros(n_sb + n_bx, dtype=jnp.float64),
        mode_weight=jnp.asarray(init_mode_w, dtype=jnp.float64),
        direct=jnp.asarray(math.log(max(float(sb["direct"]), 1e-4)), dtype=jnp.float64),
        # Per-note nuisances absorbed during training and discarded at export.
        note_level=jnp.zeros(n_notes, dtype=jnp.float64),
        note_detune=jnp.zeros(n_notes, dtype=jnp.float64),
        note_beta_off=jnp.zeros(n_notes, dtype=jnp.float64),
        note_onset=jnp.zeros(n_notes, dtype=jnp.float64),
        note_corner=jnp.zeros(n_notes, dtype=jnp.float64),
    )
    meta = dict(
        reg_midi=reg_midi,
        decay_hz=decay_hz,
        n_sb=n_sb,
        n_bx=n_bx,
        is_skin_mode=is_skin_mode,
        init_base_loss=base_loss.copy(),
        init_reg_scale=reg_scale.copy(),
        init_stages=stages_logit.copy(),
        init_mode_w=init_mode_w.copy(),
        base_mode_hz=base_mode_hz,
        base_mode_t60=base_mode_t60,
        vel_exp=float(x["velocity_exponent"]),
        vel_c_exp=float(x["velocity_corner_exponent"]),
        parchment_drive=float(sb["parchment_drive"]),
    )
    return params, meta


def decode_physical(p: dict, meta: dict) -> dict:
    """Map unconstrained JAX latents into bounded physical qanun parameters."""
    base_rates = MIN_DECAY_RATE + jnp.cumsum(jnp.exp(jnp.clip(p["base_loss"], -8.0, 6.0)))
    k_norm = jnp.linspace(0.0, 1.0, len(meta["decay_hz"]))
    scales = jnp.exp(jnp.clip(p["reg_scale"], -1.6, 1.8))[:, None]
    tilts = jnp.exp(jnp.clip(p["reg_tilt"], -0.50, 0.50)[:, None] * k_norm[None, :])
    rates = jnp.maximum(MIN_DECAY_RATE, base_rates[None, :] * scales * tilts)

    # Symmetric triple-course detuning clamped to realistic 1.5..4.0 cents.
    detune_c = 1.5 + 2.5 * jax.nn.sigmoid(p["course_detune"])
    course_detune_cents = jnp.array([-detune_c, 0.0, detune_c])
    detune_taper = 0.45 * jax.nn.sigmoid(p["detune_taper"])
    w_out = 0.26 + 0.12 * jax.nn.sigmoid(p["course_outer_w"])
    course_weights = jnp.array([w_out, 1.0 - 2.0 * w_out, w_out])
    r_ends = jnp.exp(0.14 * jnp.tanh(p["course_decay_ends"]))
    course_decay_rates = jnp.array([r_ends[0], 1.0, r_ends[1]])

    # Bounded skin-bridge and trapezoidal soundbox modal parameters with signed residues.
    base_hz = jnp.asarray(meta["base_mode_hz"], dtype=jnp.float64)
    base_t60 = jnp.asarray(meta["base_mode_t60"], dtype=jnp.float64)
    is_skin = jnp.asarray(meta["is_skin_mode"])
    mode_hz = jnp.clip(base_hz * jnp.exp(0.20 * jnp.tanh(p["mode_freq"])), 110.0, 12000.0)
    skin_cap = jnp.where(base_hz < 1000.0, 0.065, 0.032)
    box_cap = jnp.where(base_hz < 350.0, 0.135, jnp.where(base_hz < 1200.0, 0.070, 0.034))
    t60_cap = jnp.where(is_skin, skin_cap, box_cap)
    mode_t60 = jnp.clip(base_t60 * jnp.exp(0.65 * jnp.tanh(p["mode_t60"])), 0.003, t60_cap)
    mode_w = 6.0 * jnp.tanh(p["mode_weight"])

    return dict(
        rates=rates,
        stages=-0.45 * jax.nn.sigmoid(p["stages"]),
        course_detune_cents=course_detune_cents,
        detune_taper=detune_taper,
        course_weights=course_weights,
        course_decay_rates=course_decay_rates,
        pick_ms=jnp.clip(jnp.exp(p["pick_ms"]), 0.15, 1.8),
        lowpass_hz=jnp.clip(jnp.exp(p["lowpass_hz"]), 1200.0, 14000.0),
        position=0.06 + 0.34 * jax.nn.sigmoid(p["position"]),
        pluck_comb=0.25 + 0.72 * jax.nn.sigmoid(p["pluck_comb"]),
        course_delay_ms=jnp.clip(jnp.exp(p["course_delay"]), 0.45, 2.2),
        course_position_spread=0.004 + 0.026 * jax.nn.sigmoid(p["course_spread"]),
        skin_snap_hz=jnp.clip(jnp.exp(p["skin_snap_hz"]), 400.0, 2600.0),
        skin_snap_t60=jnp.clip(jnp.exp(p["skin_snap_t60"]), 0.002, 0.018),
        skin_snap_gain=jnp.clip(jnp.exp(p["skin_snap_gain"]), 1e-5, 0.045),
        pick_click_hz=jnp.clip(jnp.exp(p["pick_click_hz"]), 2200.0, 9000.0),
        pick_click_t60=jnp.clip(jnp.exp(p["pick_click_t60"]), 0.0008, 0.010),
        pick_click_gain=jnp.clip(jnp.exp(p["pick_click_gain"]), 1e-5, 0.040),
        mode_hz=mode_hz,
        mode_t60=mode_t60,
        mode_w=mode_w,
        direct=jnp.clip(jnp.exp(p["direct"]), 0.002, 0.40),
        parchment_drive=jnp.asarray(meta["parchment_drive"], dtype=jnp.float64),
        note_level=jnp.exp(jnp.clip(p["note_level"], -2.0, 2.0)),
        note_detune=15.0 * jnp.tanh(p["note_detune"]),
        note_beta_off=0.10 * jnp.tanh(p["note_beta_off"]),
        note_onset=0.006 * jnp.tanh(p["note_onset"]),
        note_corner=jnp.exp(jnp.clip(p["note_corner"], -0.40, 0.40)),
    )


def render_jax_batch(
    p: dict,
    meta: dict,
    notes: list[dict],
    samples: int,
    *,
    use_nuisances: bool = True,
    exact_comb_interp: bool = False,
) -> jnp.ndarray:
    """Render a batch of isolated qanun notes through the exact differentiable JAX twin."""
    q = decode_physical(p, meta)
    nfft = _fft_size(samples / SR)
    f = jnp.fft.rfftfreq(nfft, 1.0 / SR)
    z = jnp.exp(-2j * jnp.pi * f / SR)
    body = body_response_jax(z, q["mode_hz"], q["mode_t60"], q["mode_w"], q["direct"])
    snap_H = transient_biquad_jax(z, q["skin_snap_hz"], q["skin_snap_t60"])
    click_H = transient_biquad_jax(z, q["pick_click_hz"], q["pick_click_t60"])

    dc_pole = math.exp(-2.0 * math.pi * DC_HP_HZ / SR)
    dc_gain = 0.5 * (1.0 + dc_pole)
    hp = dc_gain * (1.0 - z) / (1.0 - dc_pole * z)

    reg_midi = jnp.asarray(meta["reg_midi"], dtype=jnp.float64)
    log_decay_hz = jnp.log(jnp.asarray(meta["decay_hz"], dtype=jnp.float64))
    midis = jnp.asarray([n["midi"] for n in notes], dtype=jnp.float64)
    onset_pad = round(0.005 * SR)  # matches aligned 5 ms pre-roll
    v_nom = 96.0 / 127.0
    vel_exp = float(meta["vel_exp"])
    vel_c_exp = float(meta["vel_c_exp"])
    amp_nom = v_nom ** vel_exp
    snap_amp = q["skin_snap_gain"] * (v_nom ** (vel_exp * 1.15))
    click_amp = q["pick_click_gain"] * amp_nom

    def one(args):
        idx, midi0 = args
        detune_c = q["note_detune"][idx] if use_nuisances else 0.0
        pitch = midi0 + detune_c / 100.0

        reg_u = jnp.clip((pitch - 53.0) / 35.0, 0.0, 1.0)
        taper_mul = 1.0 - q["detune_taper"] * reg_u
        d_cents = q["course_detune_cents"] * taper_mul

        pick_ms = _interp_reg_1d_jax(pitch, reg_midi, q["pick_ms"])
        cutoff = _interp_reg_1d_jax(pitch, reg_midi, q["lowpass_hz"]) * (v_nom ** vel_c_exp)
        if use_nuisances:
            cutoff = cutoff * q["note_corner"][idx]
        cutoff = jnp.clip(cutoff, 150.0, 21000.0)
        pole = jnp.exp(-2.0 / (SR * pick_ms / 1000.0))
        alpha = 1.0 - jnp.exp(-2.0 * jnp.pi * cutoff / SR)
        pulse = amp_nom * ((1.0 - pole) / (1.0 - pole * z)) * (alpha / (1.0 - (1.0 - alpha) * z))

        nom_beta = _interp_reg_1d_jax(pitch, reg_midi, q["position"])
        if use_nuisances:
            nom_beta = jnp.clip(nom_beta + q["note_beta_off"][idx], 0.03, 0.46)

        if exact_comb_interp:
            step_sec = jnp.round(SR * q["course_delay_ms"] / 1000.0) / SR
        else:
            step_sec = q["course_delay_ms"] / 1000.0

        str_spec = jnp.zeros_like(z)
        for m in range(3):
            p_m = jnp.clip(pitch + d_cents[m] / 100.0, MIN_PITCH, MAX_PITCH)
            f0_m = 440.0 * (2.0 ** ((p_m - 69.0) / 12.0))
            loop_m = discrete_loop_jax(
                f, z, p_m, q["rates"], q["stages"], q["course_decay_rates"][m], reg_midi, log_decay_hz
            )
            beta_m = jnp.clip(nom_beta + (m - 1) * q["course_position_spread"], 0.02, 0.48)
            if exact_comb_interp:
                tr = jnp.maximum(1.0, beta_m * SR / f0_m)
                c_i = jnp.floor(tr)
                fr = tr - c_i
                comb_m = 1.0 - q["pluck_comb"] * ((1.0 - fr) * (z ** c_i) + fr * (z ** (c_i + 1.0)))
            else:
                comb_m = 1.0 - q["pluck_comb"] * jnp.exp(-2j * jnp.pi * f * beta_m / f0_m)
            delay_m = jnp.exp(-2j * jnp.pi * f * (m * step_sec))
            str_spec = str_spec + q["course_weights"][m] * pulse * comb_m * delay_m / (1.0 - loop_m)

        # Skin-bridge snap feeds parchment nonlinearity + modal bank; horn click radiates directly.
        f_in_spec = str_spec + snap_amp * snap_H
        f_in_t = jnp.fft.irfft(f_in_spec, nfft)
        drive = q["parchment_drive"]
        f_body_t = jnp.where(drive > 1e-6, jnp.tanh(drive * f_in_t) / jnp.maximum(drive, 1e-6), f_in_t)
        f_body_spec = jnp.fft.rfft(f_body_t, nfft)
        raw_spec = f_body_spec * body + click_amp * click_H

        t_shift = (onset_pad / SR) + (q["note_onset"][idx] if use_nuisances else 0.0)
        spec = raw_spec * hp * jnp.exp(-2j * jnp.pi * f * t_shift)

        raw = jnp.fft.irfft(spec, nfft)[:samples]
        raw = raw * (0.05 / jnp.sqrt(jnp.mean(raw * raw) + 1e-20))
        if use_nuisances:
            raw = raw * q["note_level"][idx]
        return raw

    return jax.lax.map(jax.checkpoint(one), (jnp.arange(len(notes)), midis))


# ---------------------------------------------------------------------------
# Multi-objective acoustic loss (-48 dB floor, active-band 1/3-oct, 2nd-diff smooth)
# ---------------------------------------------------------------------------

def _third_oct_matrix(nfft: int) -> jnp.ndarray:
    ff = np.fft.rfftfreq(nfft, 1.0 / SR)
    rows = []
    for fc in THIRD_OCT_CENTERS:
        m = ((ff >= fc * 2.0 ** (-1.0 / 6.0)) & (ff < fc * 2.0 ** (1.0 / 6.0))).astype(np.float64)
        rows.append(m)
    return jnp.asarray(np.stack(rows), dtype=jnp.float64)


def _floored_stft_loss(pred, target, fft_sizes=(256, 512, 1024, 2048, 4096), sr=float(SR)):
    """A-weighted multi-scale STFT loss with a -48 dB floor so recording noise cannot hijack gradients."""
    total = jnp.asarray(0.0, dtype=pred.dtype)
    for n_fft in fft_sizes:
        hop = n_fft // 4
        mp = stft_mag_jax(pred, n_fft, hop)
        mt = stft_mag_jax(target, n_fft, hop)
        freqs = jnp.fft.rfftfreq(n_fft, 1.0 / sr).astype(pred.dtype)
        mask = ((freqs >= 100.0) & (freqs <= 12000.0)).astype(pred.dtype)
        w = a_weight_linear(freqs).astype(pred.dtype) * mask
        mp_w = mp * w
        mt_w = mt * w
        sc = jnp.linalg.norm(mt_w - mp_w, axis=(-2, -1)) / (jnp.linalg.norm(mt_w, axis=(-2, -1)) + 1e-7)
        floor = 4e-3 * jnp.max(mt, axis=(-2, -1), keepdims=True) + 1e-6
        log_l1 = jnp.mean(
            jnp.abs(jnp.log(jnp.maximum(mp, floor)) - jnp.log(jnp.maximum(mt, floor))) * mask,
            axis=(-2, -1),
        ) / (jnp.mean(mask) + 1e-7)
        total = total + sc + log_l1
    return total / len(fft_sizes)


def third_oct_spectrum_db(x: np.ndarray, sr: int = SR, floor_db: float = -48.0) -> np.ndarray:
    """1/3-octave relative power spectrum in dB, floored at `floor_db`."""
    y = np.asarray(x, dtype=np.float64)
    if len(y) < 512:
        return np.full(len(THIRD_OCT_CENTERS), floor_db)
    nfft = 1 << math.ceil(math.log2(max(len(y), 16384)))
    spec2 = np.abs(np.fft.rfft(y * np.hanning(len(y)), n=nfft)) ** 2
    ff = np.fft.rfftfreq(nfft, 1.0 / sr)
    bands = np.array([np.sum(spec2[(ff >= fc * 2 ** (-1 / 6)) & (ff < fc * 2 ** (1 / 6))]) for fc in THIRD_OCT_CENTERS])
    bands = bands / (np.sum(bands) + 1e-18)
    floor_lin = 10.0 ** (floor_db / 10.0)
    return 10.0 * np.log10(np.maximum(bands, floor_lin))


def active_third_oct_mask(real_db: np.ndarray, f0: float, *, max_hz: float = 10000.0, rel_thresh_db: float = -35.0) -> np.ndarray:
    """Active 1/3-octave bands at/above the note's fundamental and within `rel_thresh_db` of peak."""
    peak_db = float(np.max(real_db))
    mask = (THIRD_OCT_CENTERS >= 0.85 * f0) & (THIRD_OCT_CENTERS <= max_hz) & (real_db >= peak_db + rel_thresh_db)
    if not np.any(mask):
        mask = (THIRD_OCT_CENTERS >= 0.85 * f0) & (THIRD_OCT_CENTERS <= max_hz)
    return mask


def make_loss_fn(train_notes: list[dict], meta: dict):
    samples = len(train_notes[0]["audio"])
    targets = jnp.asarray(np.stack([n["audio"] for n in train_notes]), dtype=jnp.float64)
    masks = jnp.asarray(
        np.stack([np.concatenate([np.ones(n["valid_samples"]), np.zeros(samples - n["valid_samples"])]) for n in train_notes]),
        dtype=jnp.float64,
    )
    nfft_oct = 1 << math.ceil(math.log2(max(samples, 16384)))
    band_mat = _third_oct_matrix(nfft_oct)
    floor_lin = 10.0 ** (-48.0 / 10.0)

    def third_oct_db(x, i0=0, i1=None):
        seg = x[:, i0:i1]
        win = jnp.hanning(seg.shape[-1])[None, :]
        spec2 = jnp.abs(jnp.fft.rfft(seg * win, n=nfft_oct, axis=-1)) ** 2
        band_e = jnp.einsum("nf,bf->nb", spec2, band_mat)
        band_e = band_e / (jnp.sum(band_e, axis=-1, keepdims=True) + 1e-18)
        return 10.0 * jnp.log10(jnp.maximum(band_e, floor_lin))

    tgt_oct_full = third_oct_db(targets * masks)
    a0, a1 = round(0.005 * SR), round(0.055 * SR)
    s0, s1 = round(0.090 * SR), round(0.450 * SR)
    t0, t1 = round(0.450 * SR), min(samples, round(1.150 * SR))
    tgt_oct_att = third_oct_db(targets * masks, a0, a1)
    tgt_oct_sus = third_oct_db(targets * masks, s0, s1)
    tgt_oct_tail = third_oct_db(targets * masks, t0, t1)

    tgt_oct_np = np.asarray(tgt_oct_full)
    oct_mask_np = np.stack([active_third_oct_mask(tgt_oct_np[i], n["frequency"]).astype(np.float64) for i, n in enumerate(train_notes)])
    oct_mask = jnp.asarray(oct_mask_np, dtype=jnp.float64)
    oct_denom = jnp.sum(oct_mask) + 1e-8

    def att_sus_db(x):
        ea = jnp.sqrt(jnp.mean(x[:, a0:round(0.045 * SR)] ** 2, axis=-1) + 1e-12)
        es = jnp.sqrt(jnp.mean(x[:, s0:round(0.350 * SR)] ** 2, axis=-1) + 1e-12)
        return 20.0 * jnp.log10((ea + 1e-7) / (es + 1e-7))

    tgt_as = att_sus_db(targets)

    # 10 ms RMS envelope track floored at -48 dB for T20/T30 decay matching.
    hop = 480
    n_fr = samples // hop

    def env_db(x):
        xr = x[:, : n_fr * hop].reshape(x.shape[0], n_fr, hop)
        rms = jnp.sqrt(jnp.mean(xr ** 2, axis=-1) + 1e-10)
        return 20.0 * jnp.log10(jnp.maximum(rms / (jnp.max(rms, axis=-1, keepdims=True) + 1e-8), 4e-3))

    tgt_env = env_db(targets * masks)
    env_mask = masks[:, : n_fr * hop].reshape(masks.shape[0], n_fr, hop).mean(axis=-1)

    init_base_loss = jnp.asarray(meta["init_base_loss"], dtype=jnp.float64)
    init_stages = jnp.asarray(meta["init_stages"], dtype=jnp.float64)
    init_mode_w = jnp.asarray(meta["init_mode_w"], dtype=jnp.float64)
    corpus_band_mask = jnp.asarray(((THIRD_OCT_CENTERS >= 150.0) & (THIRD_OCT_CENTERS <= 10000.0)).astype(np.float64))
    corpus_band_denom = jnp.sum(corpus_band_mask) + 1e-8
    tgt_corpus_oct = jnp.mean(tgt_oct_full, axis=0)

    def loss_fn(p, beta_reg=0.12, nuisance_reg=0.04):
        pred = render_jax_batch(p, meta, train_notes, samples, use_nuisances=True)
        pm = pred * masks
        tm = targets * masks
        stft = jnp.mean(_floored_stft_loss(pm.astype(jnp.float32), tm.astype(jnp.float32)))
        pred_oct_full = third_oct_db(pm)
        oct_full_err = jnp.sqrt(jnp.sum(((pred_oct_full - tgt_oct_full) ** 2) * oct_mask) / oct_denom)
        corpus_oct_err = jnp.sqrt(jnp.sum(((jnp.mean(pred_oct_full, axis=0) - tgt_corpus_oct) ** 2) * corpus_band_mask) / corpus_band_denom)
        oct_att_err = jnp.sqrt(jnp.sum(((third_oct_db(pm, a0, a1) - tgt_oct_att) ** 2) * oct_mask) / oct_denom)
        oct_sus_err = jnp.sqrt(jnp.sum(((third_oct_db(pm, s0, s1) - tgt_oct_sus) ** 2) * oct_mask) / oct_denom)
        oct_tail_err = jnp.sqrt(jnp.sum(((third_oct_db(pm, t0, t1) - tgt_oct_tail) ** 2) * oct_mask) / oct_denom)
        as_err = jnp.mean(jnp.abs(att_sus_db(pm) - tgt_as))
        env_err = jnp.sum(jnp.abs(env_db(pm) - tgt_env) * env_mask) / (jnp.sum(env_mask) + 1e-8)

        # Second-difference smoothness preserves viscoelastic high-frequency rolloff and extrapolates anchor 0 (MIDI 45) smoothly.
        reg = (
            beta_reg * jnp.mean(p["note_beta_off"] ** 2)
            + nuisance_reg * (
                jnp.mean(p["note_corner"] ** 2)
                + 0.6 * jnp.mean(p["note_detune"] ** 2)
                + 0.5 * jnp.mean(p["note_onset"] ** 2)
                + 0.25 * jnp.mean(p["note_level"] ** 2)
            )
            + 0.015 * jnp.mean((p["base_loss"] - init_base_loss) ** 2)
            + 0.012 * jnp.mean(jnp.diff(p["base_loss"], n=2) ** 2)
            + 0.06 * jnp.mean(jnp.diff(p["reg_scale"], n=2) ** 2)
            + 0.08 * jnp.mean(jnp.diff(p["reg_tilt"], n=2) ** 2)
            + 0.05 * jnp.mean(p["reg_tilt"] ** 2)
            + 0.06 * jnp.mean(jnp.diff(p["pick_ms"], n=2) ** 2)
            + 0.06 * jnp.mean(jnp.diff(p["lowpass_hz"], n=2) ** 2)
            + 0.08 * jnp.mean(jnp.diff(p["position"], n=2) ** 2)
            + 0.02 * jnp.mean(jnp.diff(p["stages"], axis=0, n=2) ** 2)
            + 0.01 * jnp.mean((p["stages"] - init_stages) ** 2)
            + 0.02 * (p["course_delay"] - math.log(1.1)) ** 2
            + 0.02 * jnp.mean(p["mode_freq"] ** 2)
            + 0.02 * jnp.mean(p["mode_t60"] ** 2)
            + 0.015 * jnp.mean((p["mode_weight"] - init_mode_w) ** 2)
        )
        return (
            stft
            + 0.22 * oct_full_err
            + 0.30 * corpus_oct_err
            + 0.10 * oct_att_err
            + 0.12 * oct_sus_err
            + 0.10 * oct_tail_err
            + 0.18 * as_err
            + 0.15 * env_err
            + reg
        )

    return loss_fn


def fit_qanun_preset(train_notes: list[dict], base_config: dict, *, stage1_steps: int = 320, stage2_steps: int = 220):
    """Run two-stage Colab T4 JAX autodiff fit and return fitted config dict + params/meta."""
    params, meta = init_fit_params(base_config, train_notes)
    loss_fn = make_loss_fn(train_notes, meta)

    def run_stage(init_p, steps, lr, beta_reg, nuisance_reg, label):
        sched = optax.cosine_decay_schedule(lr, decay_steps=steps, alpha=0.05)
        tx = optax.chain(optax.clip_by_global_norm(4.0), optax.adam(sched))
        p = init_p
        opt_state = tx.init(p)
        vg = jax.jit(jax.value_and_grad(lambda x: loss_fn(x, beta_reg=beta_reg, nuisance_reg=nuisance_reg)))
        best_p, best_v = p, float("inf")
        t0 = time.perf_counter()
        for step in range(1, steps + 1):
            val, grads = vg(p)
            vf = float(val)
            if math.isfinite(vf) and vf < best_v:
                best_v = vf
                best_p = p
            updates, opt_state = tx.update(grads, opt_state, p)
            p = optax.apply_updates(p, updates)
            if step == 1 or step % 40 == 0 or step == steps:
                print(f"[{label}] step {step:3d}/{steps}: loss={vf:.4f} (best={best_v:.4f}, {time.perf_counter() - t0:.1f}s)", flush=True)
        return best_p, best_v

    p1, _ = run_stage(params, stage1_steps, lr=0.032, beta_reg=0.10, nuisance_reg=0.04, label="qanun-stage1")
    p2, best_loss = run_stage(p1, stage2_steps, lr=0.015, beta_reg=0.50, nuisance_reg=0.25, label="qanun-stage2")
    fitted_cfg = export_config(p2, meta, base_config)
    return fitted_cfg, p2, meta, best_loss


def export_config(p: dict, meta: dict, base_config: dict) -> dict:
    """Project fitted JAX physical parameters into a validated runtime `qanun` config dict."""
    q = decode_physical(p, meta)
    c = copy.deepcopy(base_config)

    rates = np.asarray(q["rates"], dtype=np.float64)
    decay_t60 = np.clip(np.log(1000.0) / rates, 0.03, 7.2)
    c["strings"]["register_midi"] = [round(float(v), 1) for v in meta["reg_midi"]]
    c["strings"]["decay_hz"] = [round(float(v), 1) for v in meta["decay_hz"]]
    c["strings"]["decay_t60"] = [[round(float(v), 4) for v in row] for row in decay_t60]
    c["strings"]["dispersion_stages"] = [[round(float(v), 5) for v in row] for row in np.asarray(q["stages"])]
    d_c = round(float(q["course_detune_cents"][2]), 3)
    c["strings"]["course_detune_cents"] = [-d_c, 0.0, d_c]
    c["strings"]["detune_register_taper"] = round(float(q["detune_taper"]), 4)
    w_out = round(float(q["course_weights"][0]), 4)
    c["strings"]["course_weights"] = [w_out, round(1.0 - 2.0 * w_out, 4), w_out]
    c["strings"]["course_decay_rates"] = [
        round(float(q["course_decay_rates"][0]), 4),
        1.0,
        round(float(q["course_decay_rates"][2]), 4),
    ]

    c["excitation"]["pick_ms"] = [round(float(v), 4) for v in np.asarray(q["pick_ms"])]
    c["excitation"]["lowpass_hz"] = [round(float(v), 1) for v in np.asarray(q["lowpass_hz"])]
    c["excitation"]["position"] = [round(float(v), 4) for v in np.asarray(q["position"])]
    c["excitation"]["pluck_comb"] = round(float(q["pluck_comb"]), 4)
    c["excitation"]["course_delay_ms"] = round(float(q["course_delay_ms"]), 3)
    c["excitation"]["course_position_spread"] = round(float(q["course_position_spread"]), 4)
    c["excitation"]["skin_snap_hz"] = round(float(q["skin_snap_hz"]), 1)
    c["excitation"]["skin_snap_t60"] = round(float(q["skin_snap_t60"]), 5)
    c["excitation"]["skin_snap_gain"] = round(float(q["skin_snap_gain"]), 5)
    c["excitation"]["pick_click_hz"] = round(float(q["pick_click_hz"]), 1)
    c["excitation"]["pick_click_t60"] = round(float(q["pick_click_t60"]), 5)
    c["excitation"]["pick_click_gain"] = round(float(q["pick_click_gain"]), 5)

    n_sb = meta["n_sb"]
    m_hz = np.asarray(q["mode_hz"], dtype=np.float64)
    m_t60 = np.asarray(q["mode_t60"], dtype=np.float64)
    m_w = np.asarray(q["mode_w"], dtype=np.float64)

    sb_ord = np.argsort(m_hz[:n_sb])
    c["skin_bridge"]["frequency_hz"] = [round(float(v), 1) for v in m_hz[:n_sb][sb_ord]]
    c["skin_bridge"]["t60_seconds"] = [round(float(v), 5) for v in m_t60[:n_sb][sb_ord]]
    c["skin_bridge"]["weights"] = [round(float(v), 5) for v in m_w[:n_sb][sb_ord]]
    c["skin_bridge"]["direct"] = round(float(q["direct"]), 5)

    bx_ord = np.argsort(m_hz[n_sb:])
    c["soundbox"]["frequency_hz"] = [round(float(v), 1) for v in m_hz[n_sb:][bx_ord]]
    c["soundbox"]["t60_seconds"] = [round(float(v), 5) for v in m_t60[n_sb:][bx_ord]]
    c["soundbox"]["weights"] = [round(float(v), 5) for v in m_w[n_sb:][bx_ord]]

    # Calibrate output_gain so a mf C4 pluck (vel 90) peaks around 0.38 with generous headroom.
    test_ev = qanun.note(0.01, 0.8, 60.0, 90, 1)
    probe = qanun.render(test_ev, 0.9, 1, c)[0]
    pk = float(np.max(np.abs(probe)) + 1e-12)
    c["engine"]["output_gain"] = round(float(c["engine"]["output_gain"] * (0.38 / pk)), 4)
    return c


def write_preset_toml(config: dict, out_path: Path, header: str):
    """Serialize a validated qanun config dict to clean TOML."""
    lines = [f"# {header}", ""]

    def fmt(val):
        if isinstance(val, bool):
            return "true" if val else "false"
        if isinstance(val, str):
            return json.dumps(val)
        if isinstance(val, (int, np.integer)):
            return str(int(val))
        if isinstance(val, (float, np.floating)):
            return f"{float(val):.6g}"
        if isinstance(val, list):
            if val and isinstance(val[0], list):
                inner = ",\n".join("    [" + ", ".join(fmt(x) for x in row) + "]" for row in val)
                return f"[\n{inner},\n]"
            return "[" + ", ".join(fmt(x) for x in val) + "]"
        raise TypeError(type(val))

    for table in ("engine", "strings", "excitation", "skin_bridge", "soundbox"):
        lines.append(f"[{table}]")
        for key, val in config[table].items():
            if val is None:
                continue
            lines.append(f"{key} = {fmt(val)}")
        lines.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines).rstrip() + "\n")
    load_config(out_path)


# ---------------------------------------------------------------------------
# Held-out evaluation, Numba parity, cross-source audit, diagnostic PNG & etude
# ---------------------------------------------------------------------------

def attack_sustain_db(x: np.ndarray, sr: int = SR) -> float:
    a0, a1 = round(0.005 * sr), min(len(x), round(0.045 * sr))
    s0, s1 = round(0.090 * sr), min(len(x), round(0.350 * sr))
    if s1 <= s0 + 200 or a1 <= a0 + 200:
        return 0.0
    ea = math.sqrt(float(np.mean(x[a0:a1] ** 2)) + 1e-14)
    es = math.sqrt(float(np.mean(x[s0:s1] ** 2)) + 1e-14)
    return float(20.0 * math.log10((ea + 1e-9) / (es + 1e-9)))


def schroeder_t20_t30(x: np.ndarray, sr: int = SR) -> tuple[float, float]:
    """Noise-floor-aware T20 and T30 decay times (extrapolated to T60 in seconds)."""
    y = np.asarray(x[round(0.015 * sr) :], dtype=np.float64)
    if len(y) < round(0.25 * sr):
        return 0.0, 0.0
    blk = round(0.02 * sr)
    n_b = len(y) // blk
    b_e = np.mean(y[: n_b * blk].reshape(n_b, blk) ** 2, axis=1)
    floor_e = float(np.percentile(b_e, 10)) * 0.5
    e_clean = np.maximum(y ** 2 - floor_e, 0.0)
    sch = np.cumsum(e_clean[::-1])[::-1]
    sch_db = 10.0 * np.log10(sch / (sch[0] + 1e-18) + 1e-12)
    t = np.arange(len(sch_db)) / sr

    def fit_span(hi_db, lo_db):
        m = (sch_db <= hi_db) & (sch_db >= lo_db)
        if np.sum(m) < 400:
            i0, i1 = int(0.08 * len(t)), int(0.80 * len(t))
            sl, _ = np.polyfit(t[i0:i1], sch_db[i0:i1], 1)
        else:
            sl, _ = np.polyfit(t[m], sch_db[m], 1)
        return float(min(9.0, max(0.05, -60.0 / min(sl, -3.0))))

    return fit_span(-3.0, -23.0), fit_span(-3.0, -33.0)


def measure_pitch_cents(y: np.ndarray, expected_midi: float, sr: int = SR, *, start_s: float = 0.04, end_s: float = 0.65) -> float:
    """Energy-weighted pitch error in cents across harmonics 1..4 on the steady portion."""
    i0 = min(len(y) - 1, round(start_s * sr))
    i1 = min(len(y), round(end_s * sr))
    st = y[i0:i1] if i1 - i0 >= 4096 else y
    f0_exp = 440.0 * 2.0 ** ((expected_midi - 69.0) / 12.0)
    nfft = 1 << 18
    P = np.abs(np.fft.rfft(st * np.hanning(len(st)), nfft))
    ff = np.fft.rfftfreq(nfft, 1.0 / sr)
    ws, cs = [], []
    for h in (1, 2, 3, 4):
        fh = h * f0_exp
        if fh > 0.4 * sr:
            continue
        sel = np.flatnonzero(np.abs(ff - fh) < fh * 0.04)
        if len(sel) < 3:
            continue
        k = sel[int(np.argmax(P[sel]))]
        amp = float(P[k])
        if 1 <= k < len(P) - 1:
            a, b, d = np.log(P[k - 1 : k + 2] + 1e-30)
            denom = a - 2.0 * b + d
            if abs(denom) > 1e-12:
                k = k + 0.5 * (a - d) / denom
        f_meas = (k * sr / nfft) / h
        ws.append(amp * amp)
        cs.append(1200.0 * math.log2(f_meas / f0_exp))
    if not ws:
        return 0.0
    w_arr = np.asarray(ws, dtype=np.float64)
    return float(np.sum(w_arr * np.asarray(cs, dtype=np.float64)) / max(np.sum(w_arr), 1e-30))


def render_numba_isolated(note_item: dict, config: dict, samples: int, *, velocity: int = 96, valid_key: str = "valid_eval_samples") -> np.ndarray:
    """Render one isolated note through the 48 kHz Numba `qanun.render()` runtime."""
    dur_s = samples / SR
    ev = qanun.note(0.005, dur_s + 1.0, note_item["midi"], velocity, 1, let_ring=True)
    y = qanun.render(ev, dur_s, owners=1, config=config)[0][:samples]
    valid = min(samples, int(note_item[valid_key]))
    out = y.copy()
    fade = min(640, valid // 6)
    if fade > 8 and valid <= len(out):
        out[valid - fade : valid] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade)))
        out[valid:] = 0.0
    return out


def verify_jax_numba_parity(notes: list[dict], p: dict, meta: dict, fitted_cfg: dict) -> dict:
    """Verify exact 48 kHz Numba runtime parity against the differentiable JAX twin."""
    cfg_det = copy.deepcopy(fitted_cfg)
    cfg_det["excitation"]["position_jitter"] = 0.0
    cfg_det["skin_bridge"]["coupling"] = 0.0
    samples = len(notes[0]["audio"])
    jax_audio = np.asarray(render_jax_batch(p, meta, notes, samples, use_nuisances=False, exact_comb_interp=True))
    rmses, corrs, rel_l2s = [], [], []
    for i, item in enumerate(notes):
        nb = render_numba_isolated(item, cfg_det, samples, velocity=96, valid_key="valid_samples")
        v = item["valid_samples"]
        jx = jax_audio[i, :v].copy()
        fade = min(640, v // 6)
        if fade > 8:
            jx[v - fade : v] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade)))
        nb_v = nb[:v]
        jx_n = jx / (np.sqrt(np.mean(jx ** 2)) + 1e-12)
        nb_n = nb_v / (np.sqrt(np.mean(nb_v ** 2)) + 1e-12)
        jx_spec = third_oct_spectrum_db(jx_n)
        nb_spec = third_oct_spectrum_db(nb_n)
        am = active_third_oct_mask(jx_spec, item["frequency"])
        rmses.append(float(np.sqrt(np.mean((jx_spec[am] - nb_spec[am]) ** 2))))
        corrs.append(float(np.corrcoef(jx_n, nb_n)[0, 1]))
        rel_l2s.append(float(np.linalg.norm(nb_n - jx_n) / (np.linalg.norm(jx_n) + 1e-12)))
    return dict(
        mean_third_oct_rmse_db=round(float(np.mean(rmses)), 4),
        max_third_oct_rmse_db=round(float(np.max(rmses)), 4),
        mean_waveform_corr=round(float(np.mean(corrs)), 5),
        min_waveform_corr=round(float(np.min(corrs)), 5),
        mean_rel_l2=round(float(np.mean(rel_l2s)), 5),
    )


def cross_source_audit(audio_dir: Path | None, model_clips: list[np.ndarray]) -> dict | None:
    """Compare fitted model long-term spectrum against secondary solo kanun recording (Freesound 115224)."""
    if audio_dir is None or not audio_dir.exists():
        return None
    ref_path = None
    for name in ("fs_115224_hq.ogg", "fs_115224_xserra_ruhi_ayangil_kanun2.mp3"):
        cand = audio_dir / name
        if cand.exists():
            ref_path = cand
            break
    if ref_path is None:
        return None
    x = load_mono_48k(ref_path)
    # Trim leading/trailing silence and measure active-band long-term 1/3-octave envelope.
    ref_spec = third_oct_spectrum_db(x[: min(len(x), 45 * SR)])
    mod_spec = np.mean([third_oct_spectrum_db(c) for c in model_clips], axis=0)
    band = (THIRD_OCT_CENTERS >= 200.0) & (THIRD_OCT_CENTERS <= 8000.0)
    rmse = float(np.sqrt(np.mean((ref_spec[band] - mod_spec[band]) ** 2)))
    return dict(
        reference_file=ref_path.name,
        source="xserra / Ruhi Ayangil (Freesound 115224, CC BY 4.0)",
        band_hz=[200.0, 8000.0],
        long_term_third_oct_rmse_db=round(rmse, 3),
    )


def evaluate_heldout_and_export(
    held_notes: list[dict],
    prior_cfg: dict,
    fitted_cfg: dict,
    parity_report: dict,
    auditions_dir: Path,
    *,
    audio_dir: Path | None = None,
    target_lufs: float = -23.0,
) -> dict:
    """Evaluate held-out Real vs Model at -23 LUFS, write WAVs, 4-panel PNG, and metrics.json."""
    auditions_dir.mkdir(parents=True, exist_ok=True)
    meter = pyloudnorm.Meter(SR)
    samples = len(held_notes[0]["audio_eval"])
    per_note = []
    real_clips, model_clips, prior_clips = [], [], []

    for item in held_notes:
        v = item["valid_eval_samples"]
        r_sig = item["audio_eval"][:v].copy()
        m_sig = render_numba_isolated(item, fitted_cfg, samples, velocity=96, valid_key="valid_eval_samples")[:v]
        b_sig = render_numba_isolated(item, prior_cfg, samples, velocity=96, valid_key="valid_eval_samples")[:v]

        r_m = match_lufs(r_sig, target_lufs, SR)
        m_m = match_lufs(m_sig, target_lufs, SR)
        b_m = match_lufs(b_sig, target_lufs, SR)
        pk = max(float(np.max(np.abs(r_m))), float(np.max(np.abs(m_m))), float(np.max(np.abs(b_m))))
        if pk > 0.92:
            sc = 0.92 / pk
            r_m, m_m, b_m = r_m * sc, m_m * sc, b_m * sc

        r_spec = third_oct_spectrum_db(r_m)
        m_spec = third_oct_spectrum_db(m_m)
        b_spec = third_oct_spectrum_db(b_m)
        am = active_third_oct_mask(r_spec, item["frequency"])
        rmse_model = float(np.sqrt(np.mean((r_spec[am] - m_spec[am]) ** 2)))
        rmse_prior = float(np.sqrt(np.mean((r_spec[am] - b_spec[am]) ** 2)))
        rmse_fullband = float(np.sqrt(np.mean((r_spec - m_spec) ** 2)))
        as_real, as_model = attack_sustain_db(r_m), attack_sustain_db(m_m)
        t20_r, t30_r = schroeder_t20_t30(r_m)
        t20_m, t30_m = schroeder_t20_t30(m_m)
        pitch_err_c = measure_pitch_cents(m_m, item["midi"])

        real_clips.append(r_m)
        model_clips.append(m_m)
        prior_clips.append(b_m)
        per_note.append(
            dict(
                wav=item["wav"],
                nominal_midi=item["nominal_midi"],
                midi=round(item["midi"], 3),
                f0_hz=round(item["frequency"], 2),
                duration_s=item["duration_s"],
                third_oct_rmse_db=round(rmse_model, 3),
                prior_third_oct_rmse_db=round(rmse_prior, 3),
                fullband_third_oct_rmse_db=round(rmse_fullband, 3),
                active_bands=int(np.sum(am)),
                attack_sustain_real_db=round(as_real, 2),
                attack_sustain_model_db=round(as_model, 2),
                attack_sustain_err_db=round(abs(as_model - as_real), 2),
                t20_real_s=round(t20_r, 3),
                t20_model_s=round(t20_m, 3),
                t30_real_s=round(t30_r, 3),
                t30_model_s=round(t30_m, 3),
                pitch_err_cents=round(pitch_err_c, 2),
            )
        )

    # Quarter-tone & mandal pitchwheel accuracy audit via `render_qanun.schedule`.
    from soundbench.scripts.render_qanun import schedule as schedule_qanun

    qt_checks = []
    for label, midi_note, wheel, opts, exp_midi in [
        ("bayati_E4_half_flat_pw", 64, -2048, {}, 63.5),
        ("rast_B4_half_flat_pw", 71, -2048, {}, 70.5),
        ("hijaz_F4_half_sharp_pw", 65, 2048, {}, 65.5),
        ("bayati_E4_half_flat_maqam", 64, 0, {"maqam": "bayati", "tonic": "D"}, 63.5),
        ("rast_B4_half_flat_maqam", 71, 0, {"maqam": "rast", "tonic": "C"}, 70.5),
    ]:
        probe_midi = mido.MidiFile(ticks_per_beat=480)
        tr = mido.MidiTrack([
            mido.MetaMessage("track_name", name="qanun", time=0),
            mido.MetaMessage("set_tempo", tempo=500000, time=0),
            mido.Message("pitchwheel", channel=0, pitch=wheel, time=0),
            mido.Message("note_on", channel=0, note=midi_note, velocity=88, time=0),
            mido.Message("note_off", channel=0, note=midi_note, velocity=0, time=720),
        ])
        probe_midi.tracks.append(tr)
        ev, sec, _ = schedule_qanun(probe_midi, {"qanun_model": opts}, [0], fitted_cfg)
        sig = qanun.render(ev, sec, 1, fitted_cfg)[0]
        qt_checks.append(dict(name=label, expected_midi=round(exp_midi, 3), err_cents=round(measure_pitch_cents(sig, exp_midi), 2)))

    # Mid-note mandal lever flip check (E4 -> E-half-flat 4 at t=0.25 s).
    flick_midi = mido.MidiFile(ticks_per_beat=480)
    flick_tr = mido.MidiTrack([
        mido.MetaMessage("track_name", name="qanun", time=0),
        mido.MetaMessage("set_tempo", tempo=500000, time=0),
        mido.Message("pitchwheel", channel=0, pitch=0, time=0),
        mido.Message("note_on", channel=0, note=64, velocity=90, time=0),
        mido.Message("pitchwheel", channel=0, pitch=-2048, time=240),
        mido.Message("note_off", channel=0, note=64, velocity=0, time=720),
    ])
    flick_midi.tracks.append(flick_tr)
    ev_f, sec_f, _ = schedule_qanun(flick_midi, {}, [0], fitted_cfg)
    sig_f = qanun.render(ev_f, sec_f, 1, fitted_cfg)[0]
    qt_checks.append(dict(
        name="mandal_mid_note_flick_E4_to_Ehf4",
        expected_midi=63.5,
        err_cents=round(measure_pitch_cents(sig_f, 63.5, start_s=0.35, end_s=0.90), 2),
    ))

    # Select 6 diverse held-out notes spanning F#3..Eb6 for A/B audition WAVs.
    n_h = len(held_notes)
    pick_idx = sorted(set(np.linspace(0, n_h - 1, min(6, n_h)).round().astype(int).tolist()))
    gap = np.zeros(round(0.28 * SR), dtype=np.float64)
    pair_gap = np.zeros(round(0.55 * SR), dtype=np.float64)

    real_cat = np.concatenate([x for i in pick_idx for x in (real_clips[i], gap)])
    model_cat = np.concatenate([x for i in pick_idx for x in (model_clips[i], gap)])
    real_cat = match_lufs(real_cat, target_lufs, SR)
    model_cat = match_lufs(model_cat, target_lufs, SR)
    pk_all = max(float(np.max(np.abs(real_cat))), float(np.max(np.abs(model_cat))))
    if pk_all > 0.92:
        real_cat *= 0.92 / pk_all
        model_cat *= 0.92 / pk_all

    real_lufs = float(meter.integrated_loudness(real_cat))
    model_lufs = float(meter.integrated_loudness(model_cat))

    ab_pieces = []
    for i in pick_idx:
        ab_pieces.extend([real_clips[i], gap, model_clips[i], pair_gap])
    ab_wav = match_lufs(np.concatenate(ab_pieces), target_lufs, SR)
    if float(np.max(np.abs(ab_wav))) > 0.92:
        ab_wav *= 0.92 / float(np.max(np.abs(ab_wav)))

    sf.write(auditions_dir / "real.wav", real_cat.astype(np.float32), SR, subtype="FLOAT")
    sf.write(auditions_dir / "model.wav", model_cat.astype(np.float32), SR, subtype="FLOAT")
    sf.write(auditions_dir / "real-vs-model-heldout.wav", ab_wav.astype(np.float32), SR, subtype="FLOAT")

    # Corpus-averaged 1/3-octave spectral balance and Soundbench ERB hearing balance.
    r_mean_spec = np.mean([third_oct_spectrum_db(x) for x in real_clips], axis=0)
    m_mean_spec = np.mean([third_oct_spectrum_db(x) for x in model_clips], axis=0)
    b_mean_spec = np.mean([third_oct_spectrum_db(x) for x in prior_clips], axis=0)
    cm = (THIRD_OCT_CENTERS >= 150.0) & (THIRD_OCT_CENTERS <= 10000.0)
    corpus_rmse_model = float(np.sqrt(np.mean((r_mean_spec[cm] - m_mean_spec[cm]) ** 2)))
    corpus_rmse_prior = float(np.sqrt(np.mean((r_mean_spec[cm] - b_mean_spec[cm]) ** 2)))

    real_blocks = [hearing.blocks(x, 0.0) for x in real_clips]
    model_blocks = [hearing.blocks(x, 0.0) for x in model_clips]
    prior_blocks = [hearing.blocks(x, 0.0) for x in prior_clips]
    hearing_bal_model = float(hearing.balance(model_blocks, real_blocks))
    hearing_bal_prior = float(hearing.balance(prior_blocks, real_blocks))
    hearing_dist_model = float(np.mean([hearing.distance(mb, rb) for mb, rb in zip(model_blocks, real_blocks)]))
    hearing_dist_prior = float(np.mean([hearing.distance(pb, rb) for pb, rb in zip(prior_blocks, real_blocks)]))

    print("Per-note held-out breakdown:", flush=True)
    for r in per_note:
        print(
            f"  {r['wav']:26s} MIDI {r['midi']:5.1f}: "
            f"1/3-oct={r['third_oct_rmse_db']:4.2f} dB (prior {r['prior_third_oct_rmse_db']:4.2f}, {r['active_bands']} bands) | "
            f"A/S real={r['attack_sustain_real_db']:+5.1f} model={r['attack_sustain_model_db']:+5.1f} (err {r['attack_sustain_err_db']:4.1f} dB) | "
            f"T20 {r['t20_real_s']:.2f}/{r['t20_model_s']:.2f}s | pitch {r['pitch_err_cents']:+.1f}c",
            flush=True,
        )

    rep_idx = pick_idx[len(pick_idx) // 2]
    _plot_diagnostic_png(
        real_clips,
        prior_clips,
        model_clips,
        held_notes,
        per_note,
        qt_checks,
        fitted_cfg,
        rep_idx,
        auditions_dir / "diagnostic.png",
        corpus_rmse_model=corpus_rmse_model,
        hearing_bal_model=hearing_bal_model,
    )

    metrics = dict(
        held_out_count=len(held_notes),
        mean_third_oct_rmse_db=round(float(np.mean([r["third_oct_rmse_db"] for r in per_note])), 3),
        prior_mean_third_oct_rmse_db=round(float(np.mean([r["prior_third_oct_rmse_db"] for r in per_note])), 3),
        median_third_oct_rmse_db=round(float(np.median([r["third_oct_rmse_db"] for r in per_note])), 3),
        corpus_mean_third_oct_rmse_db=round(corpus_rmse_model, 3),
        prior_corpus_mean_third_oct_rmse_db=round(corpus_rmse_prior, 3),
        hearing_balance_pct=round(hearing_bal_model, 2),
        prior_hearing_balance_pct=round(hearing_bal_prior, 2),
        mean_hearing_distance_pct=round(hearing_dist_model, 2),
        prior_mean_hearing_distance_pct=round(hearing_dist_prior, 2),
        mean_fullband_third_oct_rmse_db=round(float(np.mean([r["fullband_third_oct_rmse_db"] for r in per_note])), 3),
        mean_attack_sustain_err_db=round(float(np.mean([r["attack_sustain_err_db"] for r in per_note])), 3),
        mean_attack_sustain_real_db=round(float(np.mean([r["attack_sustain_real_db"] for r in per_note])), 2),
        mean_attack_sustain_model_db=round(float(np.mean([r["attack_sustain_model_db"] for r in per_note])), 2),
        mean_t20_real_s=round(float(np.mean([r["t20_real_s"] for r in per_note])), 3),
        mean_t20_model_s=round(float(np.mean([r["t20_model_s"] for r in per_note])), 3),
        mean_t30_real_s=round(float(np.mean([r["t30_real_s"] for r in per_note])), 3),
        mean_t30_model_s=round(float(np.mean([r["t30_model_s"] for r in per_note])), 3),
        max_pitch_err_cents=round(float(np.max([abs(r["pitch_err_cents"]) for r in per_note])), 2),
        mean_abs_pitch_err_cents=round(float(np.mean([abs(r["pitch_err_cents"]) for r in per_note])), 2),
        max_quarter_tone_err_cents=round(float(np.max([abs(q["err_cents"]) for q in qt_checks])), 2),
        quarter_tone_checks=qt_checks,
        lufs_audit=dict(
            target_lufs=target_lufs,
            real_lufs=round(real_lufs, 2),
            model_lufs=round(model_lufs, 2),
            delta_lu=round(abs(real_lufs - model_lufs), 3),
        ),
        jax_numba_parity=parity_report,
        cross_source_audit=cross_source_audit(audio_dir, model_clips),
        per_note=per_note,
    )
    (auditions_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def _a_weight_db(f):
    f2 = np.asarray(f, dtype=np.float64) ** 2
    ra = 12194.0 ** 2 * f2 ** 2 / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194.0 ** 2))
    return 20.0 * np.log10(np.maximum(ra, 1e-12)) + 2.0


def _plot_diagnostic_png(
    real_clips,
    prior_clips,
    model_clips,
    held_notes,
    per_note,
    qt_checks,
    fitted_cfg,
    rep_idx,
    out_png: Path,
    *,
    corpus_rmse_model: float = 0.0,
    hearing_bal_model: float = 0.0,
):
    """4-panel held-out diagnostic figure: spectrograms, 1/3-oct match, decay+onset, skin+box modal body."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.5))

    # Panel 1: Side-by-side A-weighted spectrograms (Real vs Fitted Model).
    ax = axes[0, 0]
    r_rep, m_rep = real_clips[rep_idx], model_clips[rep_idx]
    gap = np.zeros(round(0.08 * SR))
    combo = np.concatenate([r_rep, gap, m_rep])
    nfft, hop = 2048, 256
    frames = np.lib.stride_tricks.sliding_window_view(combo, nfft)[::hop] * np.hanning(nfft)
    ff = np.fft.rfftfreq(nfft, 1.0 / SR)
    spec_db = 20.0 * np.log10(np.abs(np.fft.rfft(frames, axis=1)) + 1e-9) + _a_weight_db(ff)
    spec_db -= np.max(spec_db)
    t_split = (len(r_rep) + len(gap) / 2) / SR
    ax.imshow(spec_db.T, origin="lower", aspect="auto", vmin=-72, vmax=0, cmap="magma",
              extent=[0.0, len(combo) / SR, 0.0, SR / 2.0])
    ax.axvline(t_split, color="#ffffff", ls="--", lw=1.2)
    ax.set_ylim(0, 9500)
    ax.set_xlabel("Time (s)  [Left: Real held-out | Right: Fitted Model]")
    ax.set_ylabel("Frequency (Hz, A-weighted)")
    item = held_notes[rep_idx]
    ax.set_title(f"1. Held-Out Spectrogram (MIDI {item['midi']:.1f}, RMSE={per_note[rep_idx]['third_oct_rmse_db']:.2f} dB)")

    # Panel 2: Mean held-out 1/3-octave spectral envelope (Real vs Prior vs Fitted).
    ax = axes[0, 1]
    r_mean = np.mean([third_oct_spectrum_db(x) for x in real_clips], axis=0)
    b_mean = np.mean([third_oct_spectrum_db(x) for x in prior_clips], axis=0)
    m_mean = np.mean([third_oct_spectrum_db(x) for x in model_clips], axis=0)
    rmse_b = float(np.mean([r["prior_third_oct_rmse_db"] for r in per_note]))
    rmse_m = float(np.mean([r["third_oct_rmse_db"] for r in per_note]))
    ax.semilogx(THIRD_OCT_CENTERS, r_mean, color="#111111", lw=2.3, label="Real held-out (mean)")
    ax.semilogx(THIRD_OCT_CENTERS, b_mean, color="#d95f02", lw=1.5, ls="--", label=f"Initial prior (RMSE {rmse_b:.2f} dB)")
    ax.semilogx(THIRD_OCT_CENTERS, m_mean, color="#1b9e77", lw=2.2, label=f"Fitted qanun (RMSE {rmse_m:.2f} dB)")
    ax.fill_between(THIRD_OCT_CENTERS, r_mean, m_mean, color="#1b9e77", alpha=0.14)
    ax.set_xlim(120, 13000)
    ax.set_ylim(-52, 2)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("1/3-octave relative level (dB)")
    ax.set_title("2. Held-Out 1/3-Octave Spectrum Match (-23 LUFS)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.28)

    # Panel 3: Decay envelope (Real vs Model) + 25 ms risha/skin-bridge onset inset.
    ax = axes[1, 0]
    win = round(0.015 * SR)
    hop_e = round(0.004 * SR)
    for sig, lbl, col in ((r_rep, "Real held-out", "#111111"), (m_rep, "Fitted qanun", "#1b9e77")):
        fr = np.lib.stride_tricks.sliding_window_view(sig, win)[::hop_e]
        rms_db = 20.0 * np.log10(np.sqrt(np.mean(fr ** 2, axis=1)) + 1e-9)
        rms_db -= np.max(rms_db)
        ax.plot(np.arange(len(rms_db)) * hop_e / SR * 1000.0, rms_db, lw=1.9, color=col, label=lbl)
    ax.set_ylim(-48, 3)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Envelope (dB re peak)")
    rn = per_note[rep_idx]
    ax.set_title(f"3. Envelope & Decay (T20: real {rn['t20_real_s']:.2f}s vs model {rn['t20_model_s']:.2f}s | A/S err {rn['attack_sustain_err_db']:.1f} dB)")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(alpha=0.28)
    ins = ax.inset_axes([0.48, 0.14, 0.48, 0.36])
    n_in = min(len(r_rep), len(m_rep), round(0.025 * SR))
    t_in = np.arange(n_in) / SR * 1000.0
    ins.plot(t_in, r_rep[:n_in] / (np.max(np.abs(r_rep[:n_in])) + 1e-9), color="#111111", lw=0.8, alpha=0.8)
    ins.plot(t_in, m_rep[:n_in] / (np.max(np.abs(m_rep[:n_in])) + 1e-9), color="#1b9e77", lw=0.8, alpha=0.85)
    ins.set_title("First 25 ms risha + skin onset", fontsize=7.5)
    ins.set_yticks([])
    ins.tick_params(labelsize=7)

    # Panel 4: Fitted 24-mode Skin-Bridge + Trapezoid Soundbox transfer function + summary.
    ax = axes[1, 1]
    f_grid = np.geomspace(100.0, 12000.0, 1200)
    z_g = np.exp(-2j * np.pi * f_grid / SR)

    def _eval_bank(tbl):
        H = np.zeros(len(f_grid), dtype=np.complex128)
        for hz, t60, w in zip(tbl["frequency_hz"], tbl["t60_seconds"], tbl["weights"]):
            r = math.exp(-math.log(1000.0) / (SR * t60))
            ang = 2.0 * math.pi * hz / SR
            b0 = (1.0 - r) * abs(1.0 - r * np.exp(-2j * ang))
            H += w * b0 / (1.0 - 2.0 * r * math.cos(ang) * z_g + (r * r) * (z_g * z_g))
        return H

    H_sb = _eval_bank(fitted_cfg["skin_bridge"])
    H_bx = _eval_bank(fitted_cfg["soundbox"])
    H_tot = float(fitted_cfg["skin_bridge"]["direct"]) + H_sb + H_bx
    peak_h = float(np.max(np.abs(H_tot)) + 1e-9)
    ax.semilogx(f_grid, 20.0 * np.log10(np.abs(H_tot) / peak_h + 1e-9), color="#3b528b", lw=2.1, label="Total skin+box |H(f)|")
    ax.semilogx(f_grid, 20.0 * np.log10(np.abs(H_sb) / peak_h + 1e-9), color="#e7298a", lw=1.2, alpha=0.75, ls="--", label="Skin-bridge bay (12 modes)")
    ax.semilogx(f_grid, 20.0 * np.log10(np.abs(H_bx) / peak_h + 1e-9), color="#d95f02", lw=1.2, alpha=0.75, ls=":", label="Trapezoid box (12 modes)")
    qt_max = max(abs(q["err_cents"]) for q in qt_checks)
    det_c = fitted_cfg["strings"]["course_detune_cents"]
    summary = (
        f"Held-out notes: {len(per_note)} (MIDI 54..87)\n"
        f"Active 1/3-oct RMSE: {rmse_m:.2f} dB\n"
        f"Corpus 1/3-oct RMSE: {corpus_rmse_model:.2f} dB\n"
        f"ERB hearing balance: {hearing_bal_model:.1f}%\n"
        f"Mean A/S err: {np.mean([r['attack_sustain_err_db'] for r in per_note]):.2f} dB\n"
        f"Detune: {det_c[0]:+.2f}/0/{det_c[2]:+.2f}c | QT max: {qt_max:.1f}c"
    )
    ax.text(0.03, 0.05, summary, transform=ax.transAxes, fontsize=8.1, family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7f7f7", edgecolor="#cccccc"))
    ax.set_xlim(100, 12000)
    ax.set_ylim(-42, 3)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Resonator response (dB re peak)")
    ax.set_title("4. Fitted Skin-Bridge + Trapezoid Soundbox & Summary")
    ax.legend(loc="upper right", fontsize=8.0)
    ax.grid(alpha=0.28)

    fig.suptitle("Soundbench Arabic Qanun (qanun/default) — Colab T4 Differentiable Fit Held-Out Diagnostics", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=125)
    plt.close(fig)


def render_cairo_maqam_etude(fitted_cfg: dict, out_wav: Path):
    """Render a 14-second Cairo Maqam Rast & Bayati qanun etude with mandal quarter tones, tremolos, and glissandos."""
    from soundbench.scripts.models.guitar_release import finish
    from soundbench.scripts.models.qanun import glissando, mandal_flick, note, tremolo

    events: list[list[float]] = []
    tok = 100

    # 1. Opening sweeping Maqam Rast on C glissando (C4..C6 with E-half-flat & B-half-flat!).
    rast_asc = [60.0, 62.0, 63.5, 65.0, 67.0, 69.0, 70.5, 72.0, 74.0, 75.5, 77.0, 79.0, 81.0, 82.5, 84.0]
    events += glissando(0.08, 0.72, rast_asc, velocity=86, direction="up", accel=0.22, token=tok, let_ring=True, release_after=1.4)
    tok += 64

    # 2. Cairo Maqam Rast melody (1.10..5.40 s) with mandal quarter-tone cadence & mid-note mandal lever flick!
    rast_phrase = [
        (1.10, 0.55, 72.0, 92, 0),   # C5 tonic call
        (1.68, 0.42, 70.5, 84, 1),   # B-half-flat 4 (mandal!)
        (2.12, 0.34, 69.0, 86, 0),   # A4
        (2.48, 0.48, 67.0, 92, 1),   # G4 dominant
        (3.00, 0.30, 65.0, 84, 0),   # F4
        (3.32, 0.30, 67.0, 88, 1),   # G4
        (3.64, 0.34, 65.0, 82, 0),   # F4
        (4.00, 0.90, 64.0, 90, 0),   # E4 -> mid-note mandal lever flick down to E-half-flat 4 (63.5)!
        (4.95, 0.32, 62.0, 84, 1),   # D4
        (5.30, 0.75, 60.0, 94, 0),   # C4 resolution
        (5.32, 0.75, 48.0, 86, 1),   # C3 bass octave reinforcement
    ]
    for on_s, dur_s, p, vel, h in rast_phrase:
        events += note(on_s, on_s + dur_s, p, vel, tok, hand=h, let_ring=(dur_s >= 0.70))
        if abs(on_s - 4.00) < 1e-4:
            events += mandal_flick(4.00, [(0.0, 64.0), (0.30, 64.0), (0.308, 63.5)], tok)
        tok += 1

    # 3. Shimmering unison tremolo on G4 (6.20..7.55 s) -> octave tremolo on D5/D4 (7.65..9.05 s) pivoting into Bayati on D!
    events += tremolo(6.20, 7.55, 67.0, 88, tok, rate=13.5, evenness=0.88, accent=1.14, octave=False)
    tok += 128
    events += tremolo(7.65, 9.05, 74.0, 90, tok, rate=12.5, evenness=0.86, accent=1.16, octave=True)
    tok += 128

    # 4. Maqam Bayati on D (9.15..12.15 s): D, E-half-flat, F, G, A, Bb, C, D + crisp hand-choked accents!
    bayati_phrase = [
        (9.15, 0.28, 72.0, 88, 0, False),   # C5
        (9.45, 0.28, 70.0, 86, 1, False),   # Bb4
        (9.75, 0.34, 69.0, 92, 0, False),   # A4
        (10.12, 0.26, 67.0, 86, 1, False),  # G4
        (10.40, 0.22, 65.0, 90, 0, True),   # F4 crisp damped accent
        (10.66, 0.34, 63.5, 84, 1, False),  # E-half-flat 4 (Bayati 2nd!)
        (11.04, 0.28, 65.0, 88, 0, False),  # F4
        (11.34, 0.28, 63.5, 82, 1, False),  # E-half-flat 4
        (11.65, 0.50, 62.0, 94, 0, False),  # D4 tonic
    ]
    for on_s, dur_s, p, vel, h, choke in bayati_phrase:
        events += note(on_s, on_s + dur_s, p, vel, tok, hand=h, damp_t60=0.04 if choke else 0.0)
        if choke:
            events.append([round((on_s + 0.03) * SR), 5, -1, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.032, tok])
        tok += 1

    # 5. Grand Cairo Bayati cascading glissando (down + up) landing on D4 + D3 + D5 chord (12.20..13.95 s).
    bayati_down = [62.0, 63.5, 65.0, 67.0, 69.0, 70.0, 72.0, 74.0, 75.5, 77.0, 79.0]
    events += glissando(12.20, 0.48, bayati_down, velocity=84, direction="down", accel=0.15, token=tok, let_ring=True, release_after=1.1)
    tok += 64
    events += note(12.74, 14.09, 50.0, 96, tok, hand=1, let_ring=True); tok += 1
    events += note(12.76, 14.11, 62.0, 94, tok, hand=0, let_ring=True); tok += 1
    events += note(12.78, 14.13, 74.0, 90, tok, hand=0, let_ring=True); tok += 1

    seconds = 14.4
    events = finish(events, 13.75)
    audio = qanun.render(events, seconds, owners=1, config=fitted_cfg)[0]
    audio_norm = match_lufs(audio, -20.0, SR)
    pk = float(np.max(np.abs(audio_norm)) + 1e-12)
    if pk > 0.92:
        audio_norm *= 0.92 / pk
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_wav, audio_norm.astype(np.float32), SR, subtype="FLOAT")
    print(f"Rendered 14s Cairo Maqam Rast/Bayati qanun etude: {len(audio_norm)/SR:.2f}s -> {out_wav}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--audio-dir", type=Path, default=None)
    parser.add_argument("--presets-dir", type=Path, required=True)
    parser.add_argument("--auditions-dir", type=Path, required=True)
    parser.add_argument("--stage1-steps", type=int, default=320)
    parser.add_argument("--stage2-steps", type=int, default=220)
    parser.add_argument("--etude-only", action="store_true")
    args = parser.parse_args()

    if args.etude_only:
        fitted_cfg = load_config(args.presets_dir / "default.toml")
        render_cairo_maqam_etude(fitted_cfg, args.auditions_dir / "etude.wav")
        return

    if args.dataset_dir is None:
        raise ValueError("--dataset-dir is required unless --etude-only is set")

    print("JAX devices:", jax.devices(), flush=True)
    prior_cfg = load_config(args.presets_dir / "default.toml")
    train_notes, held_notes, manifest = load_curated_dataset(args.dataset_dir)
    all_midis = [n["midi"] for n in train_notes + held_notes]
    print(
        f"Qanun dataset ({manifest['source_name']}): {len(train_notes)} train, {len(held_notes)} held-out "
        f"({100 * len(held_notes) / (len(train_notes) + len(held_notes)):.1f}%), "
        f"MIDI {min(all_midis):.1f}..{max(all_midis):.1f}",
        flush=True,
    )

    fitted_cfg, p_fit, meta_fit, best_loss = fit_qanun_preset(
        train_notes, prior_cfg, stage1_steps=args.stage1_steps, stage2_steps=args.stage2_steps
    )
    out_toml = args.presets_dir / "default.toml"
    write_preset_toml(
        fitted_cfg,
        out_toml,
        "Arabic trapezoidal triple-course qanun with stretched-skin bridge bay and wooden soundbox, fitted via differentiable JAX waveguide+modal optimization.",
    )
    (args.auditions_dir / "presets").mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_toml, args.auditions_dir / "presets" / "default.toml")

    parity = verify_jax_numba_parity(held_notes[:6], p_fit, meta_fit, fitted_cfg)
    print("JAX vs Numba 48 kHz parity:", parity, flush=True)

    metrics = evaluate_heldout_and_export(
        held_notes,
        prior_cfg,
        fitted_cfg,
        parity,
        args.auditions_dir,
        audio_dir=args.audio_dir,
    )
    metrics["train_count"] = len(train_notes)
    metrics["held_out_fraction"] = round(len(held_notes) / (len(train_notes) + len(held_notes)), 3)
    metrics["final_train_loss"] = round(float(best_loss), 4)
    metrics["source"] = manifest["source_name"]
    (args.auditions_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    render_cairo_maqam_etude(fitted_cfg, args.auditions_dir / "etude.wav")
    print("FINAL SUMMARY:", json.dumps({k: v for k, v in metrics.items() if k != "per_note"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
