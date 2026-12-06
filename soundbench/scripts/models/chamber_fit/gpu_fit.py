"""GPU-batched JAX fitter for chamber winds (trumpet, clarinet, flute).

Evaluates `(B_candidates * N_notes)` self-sustained waveguide oscillators in
parallel on GPU via `jax.vmap` + `jax.lax.scan`, computing harmonic, breathiness,
attack, dynamic-step, and pitch-lock losses directly on device.

Supports both the exact baseline `chamber_winds` equations and physically
motivated trumpet refinements (single bell transmission high-pass instead of
double high-pass, viscothermal bore wall damping, and resting lip aperture)
with optional zero-tilt fitting (`--max-tilt 0`) so the instrument itself
absorbs the real spectral balance rather than leaning on a mic-tilt clamp.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.signal import butter, lfilter, sosfilt
import tomli_w

from soundbench.scripts.models import chamber_winds as cw
from soundbench.scripts.models import jax_fit as jf
from soundbench.scripts.models.chamber_fit.features import note_features
from soundbench.scripts.models.chamber_fit.fit import (
    FLOOR,
    VELOCITY,
    calibrate_tuning,
    losses as cpu_losses,
    set_level,
)
from soundbench.scripts.models.jax_fit import run_gpu_global_fit
from soundbench.scripts.models.note_random import wind_noise

SR = 48000


def _precompute_note_arrays(notes, base_cfg, instrument, duration=1.0, total_s=1.2):
    """Precompute deterministic pitch/noise/envelope templates for all target notes."""
    n = round(total_s * SR)
    t = np.arange(n, dtype=np.float32) / SR
    on_i = round(0.05 * SR)
    off_i = round((0.05 + duration) * SR)
    rel_s = float(base_cfg["release_s"])
    age = np.maximum(0.0, t - 0.05).astype(np.float32)
    fall = np.maximum(0.0, t - (0.05 + duration)).astype(np.float32)
    active = ((t >= 0.05) & (t < 0.05 + duration + rel_s)).astype(np.float32)
    rel_env = np.where(fall > 0.0, np.exp(-fall / (rel_s / 4.0)), 1.0).astype(np.float32) * active
    tongue_env = (np.exp(-age / 0.01) * rel_env).astype(np.float32)

    t_alpha = 1.0 - math.exp(-2.0 * math.pi * 500.0 / SR)
    m_scale = math.sqrt(t_alpha / (2.0 - t_alpha))
    air_sos = butter(2, [1500, 12000], btype="bandpass", fs=SR, output="sos")

    pitches, f0s, bore_f0s, modes, vels, dyn_idx = [], [], [], [], [], []
    m_noises, a_noises, j_noises = [], [], []
    target_h = np.full((len(notes), 24), FLOOR, dtype=np.float32)
    target_h_mask = np.zeros((len(notes), 24), dtype=np.float32)
    target_valley = np.zeros(len(notes), dtype=np.float32)
    target_valley_ok = np.zeros(len(notes), dtype=np.float32)
    target_attack = np.full(len(notes), 0.03, dtype=np.float32)
    target_attack_ok = np.zeros(len(notes), dtype=np.float32)
    target_rms = np.zeros(len(notes), dtype=np.float32)

    dyn_map = {"pp": 0, "mf": 1, "ff": 2}
    # Index each pitch's mf note for dynamic step loss
    mf_by_pitch = {}
    for idx, note in enumerate(notes):
        if note["dynamic"] == "mf":
            mf_by_pitch[note["pitch"]] = idx
    mf_pair_idx = np.zeros(len(notes), dtype=np.int32)
    mf_pair_ok = np.zeros(len(notes), dtype=np.float32)

    for idx, note in enumerate(notes):
        p = int(note["pitch"])
        d = note["dynamic"]
        v = VELOCITY[d]
        f0 = 440.0 * 2.0 ** ((p - 69) / 12.0)
        mode, _ = cw.fingering(instrument, p)
        rows = [dict(time=0.05, off=0.05 + duration, pitch=p, velocity=v)]
        raw_n = wind_noise(rows, n, SR, base_cfg["seed"], 0, 0)
        mn = (lfilter([t_alpha], [1.0, t_alpha - 1.0], raw_n) / m_scale).astype(np.float32)
        an = sosfilt(air_sos, wind_noise(rows, n, SR, base_cfg["seed"], 0, 8171, normal=True)).astype(np.float32)
        jn = wind_noise(rows, n, SR, base_cfg["seed"], 0, 1, normal=True).astype(np.float32)

        pitches.append(p)
        f0s.append(f0)
        bore_f0s.append(f0 / mode)
        modes.append(mode)
        vels.append(v / 127.0)
        dyn_idx.append(dyn_map[d])
        m_noises.append(mn)
        a_noises.append(an)
        j_noises.append(jn)

        hs = note["harmonics"][:24]
        target_h[idx, :len(hs)] = np.maximum(np.asarray(hs, np.float32), FLOOR)
        target_h_mask[idx, :len(hs)] = 1.0
        if note.get("valley_db") is not None:
            target_valley[idx] = float(note["valley_db"])
            target_valley_ok[idx] = 1.0
        if note.get("attack_s") is not None:
            target_attack[idx] = float(note["attack_s"])
            target_attack_ok[idx] = 1.0
        target_rms[idx] = float(note["rms_db"])
        if d != "mf" and p in mf_by_pitch:
            mf_pair_idx[idx] = mf_by_pitch[p]
            mf_pair_ok[idx] = 1.0

    return dict(
        n=n,
        on_i=on_i,
        off_i=off_i,
        age=jnp.asarray(age),
        rel_env=jnp.asarray(rel_env),
        tongue_env=jnp.asarray(tongue_env),
        f0=jnp.asarray(f0s, jnp.float32),
        bore_f0=jnp.asarray(bore_f0s, jnp.float32),
        mode=jnp.asarray(modes, jnp.float32),
        vel_frac=jnp.asarray(vels, jnp.float32),
        mouth_noise=jnp.asarray(np.stack(m_noises)),
        air_noise=jnp.asarray(np.stack(a_noises)),
        jet_noise=jnp.asarray(np.stack(j_noises)),
        target_h=jnp.asarray(target_h),
        target_h_mask=jnp.asarray(target_h_mask),
        target_valley=jnp.asarray(target_valley),
        target_valley_ok=jnp.asarray(target_valley_ok),
        target_attack=jnp.asarray(target_attack),
        target_attack_ok=jnp.asarray(target_attack_ok),
        target_rms=jnp.asarray(target_rms),
        mf_pair_idx=jnp.asarray(mf_pair_idx),
        mf_pair_ok=jnp.asarray(mf_pair_ok),
        dyn_idx=jnp.asarray(dyn_idx, jnp.int32),
    )


def _gpu_note_features(audio, expected_hz, on_i, off_i):
    """Pure-JAX batched feature extraction matching `chamber_fit.features.note_features`.

    `audio`: (N,) float32 for one note.
    Returns `(spoke_ok, cents, harmonics[24], valley_db, rms_db, attack_s)`.
    """
    hop = 480
    n_frames = audio.shape[0] // hop
    frames = audio[:n_frames * hop].reshape(n_frames, hop)
    rms_f = jnp.sqrt(jnp.mean(frames * frames, axis=-1) + 1e-20)
    db_f = 20.0 * jnp.log10(rms_f)
    peak_db = jnp.max(db_f)
    finite_ok = jnp.all(jnp.isfinite(audio)) & (peak_db > -90.0) & (peak_db < 60.0)

    # Steady window: middle 50% of the note (matching onset + 0.25..0.85 dur for 1.0 s note)
    a = on_i + round(0.30 * SR)
    b = off_i - round(0.15 * SR)
    seg = audio[a:b]
    seg_len = seg.shape[0]
    nfft = 32768
    win = jnp.hanning(seg_len).astype(jnp.float32)
    spec = jnp.abs(jnp.fft.rfft(seg * win, n=nfft))
    freqs = jnp.fft.rfftfreq(nfft, 1.0 / SR).astype(jnp.float32)
    bin_hz = SR / float(nfft)

    # Pitch estimation in +/-100 cents via 6-harmonic comb sum
    cents_grid = jnp.linspace(-100.0, 100.0, 201, dtype=jnp.float32)
    cands = expected_hz * jnp.exp2(cents_grid / 1200.0)  # (201,)
    h_idx = jnp.arange(1, 7, dtype=jnp.float32)          # (6,)
    query_f = cands[:, None] * h_idx[None, :]            # (201, 6)
    bin_pos = jnp.clip(query_f / bin_hz, 0.0, nfft // 2 - 2)
    b0 = jnp.floor(bin_pos).astype(jnp.int32)
    bf = bin_pos - b0.astype(jnp.float32)
    vals = spec[b0] * (1.0 - bf) + spec[b0 + 1] * bf
    best_c = jnp.argmax(jnp.sum(vals, axis=-1))
    f0 = cands[best_c]
    cents = cents_grid[best_c]

    # Measure 24 harmonics (peak within +/- max(2 bins, 0.04*f0))
    h_nums = jnp.arange(1, 25, dtype=jnp.float32)
    h_freqs = h_nums * f0
    h_valid = h_freqs < 10000.0
    # Vectorized window max around each harmonic center (+/- 16 bins covers 0.04*f0 up to 600 Hz)
    offsets = jnp.arange(-20, 21, dtype=jnp.int32)
    half_w = jnp.maximum(2.0, 0.04 * f0 / bin_hz)
    centers = jnp.round(h_freqs / bin_hz).astype(jnp.int32)
    idx_mat = jnp.clip(centers[:, None] + offsets[None, :], 0, nfft // 2)
    in_w = jnp.abs(offsets[None, :].astype(jnp.float32)) <= half_w
    spec_win = jnp.where(in_w, spec[idx_mat], 0.0)
    peaks = jnp.where(h_valid, jnp.max(spec_win, axis=-1), 0.0)

    # Top HNR check (>= 14 dB)
    band_mask = (freqs >= 0.5 * f0) & (freqs <= jnp.minimum(6.5 * f0, 23800.0))
    # Approximate median via masked quantile on log-spec (fast & exact enough for noise-floor reject)
    band_spec = jnp.where(band_mask, spec, jnp.nan)
    floor_med = jnp.nanmedian(band_spec)
    top_peak = jnp.max(peaks[:6])
    top_hnr = 20.0 * jnp.log10((top_peak + 1e-15) / (floor_med + 1e-15))

    # Reject subharmonic/wrong-octave
    sub_mask = (freqs >= jnp.maximum(50.0, 0.35 * f0)) & (freqs <= 0.85 * f0)
    sub_max = jnp.max(jnp.where(sub_mask, spec, 0.0))
    spoke_ok = finite_ok & (top_hnr >= 14.0) & (sub_max <= top_peak) & (jnp.abs(cents) <= 85.0)

    power_db = 10.0 * jnp.log10(jnp.sum(peaks * peaks) + 1e-30)
    levels = jnp.maximum(20.0 * jnp.log10(peaks + 1e-15) - power_db, FLOOR)

    # Valley breathiness (1–6 kHz)
    v_valid = (h_freqs[:-1] >= 1000.0) & (h_freqs[:-1] <= 6000.0)
    # Sample 11 evenly spaced points in [h+0.35, h+0.65]*f0 for fast median
    v_fracs = jnp.linspace(0.35, 0.65, 11, dtype=jnp.float32)
    v_freqs = (h_nums[:-1, None] + v_fracs[None, :]) * f0
    v_bins = jnp.clip(jnp.round(v_freqs / bin_hz).astype(jnp.int32), 0, nfft // 2)
    v_med = jnp.median(spec[v_bins], axis=-1)
    v_db = 20.0 * jnp.log10(peaks[:-1] + 1e-15) - 20.0 * jnp.log10(v_med + 1e-15)
    v_count = jnp.sum(v_valid.astype(jnp.float32))
    valley_db = jnp.sum(jnp.where(v_valid, v_db, 0.0)) / jnp.maximum(v_count, 1.0)
    valley_has = v_count > 0.0

    # Steady RMS and attack time (from -20 dB to -3 dB of steady RMS)
    steady_db = 20.0 * jnp.log10(jnp.sqrt(jnp.mean(seg * seg)) + 1e-12)
    on_frame = on_i // hop
    f_idx = jnp.arange(n_frames, dtype=jnp.int32)
    reached_mask = (f_idx >= on_frame) & (db_f > steady_db - 3.0)
    reached = jnp.where(jnp.any(reached_mask), jnp.argmax(reached_mask), n_frames - 1)
    before_mask = (f_idx <= reached) & (db_f < steady_db - 20.0)
    # Last frame before reached that was below steady_db - 20
    start = jnp.max(jnp.where(before_mask, f_idx, 0))
    attack_s = jnp.maximum((reached - start).astype(jnp.float32) * (hop / float(SR)), 0.005)
    attack_ok = jnp.any(reached_mask) & jnp.any(before_mask)

    return spoke_ok, cents, levels, valley_db, valley_has, steady_db, attack_s, attack_ok


TRUMPET_PARAM_NAMES_BASE = [
    "lip_ratio", "lip_q", "zeta", "bell_hz", "bell_q", "bell_gain", "steepening", "tongue",
    "pressure.0", "pressure.1", "pressure_slope", "formant_hz", "formant_db",
    "lowpass_hz", "attack_s", "breath_noise", "noise",
]

TRUMPET_PARAM_NAMES_PHYSICS = TRUMPET_PARAM_NAMES_BASE + [
    "lip_rest", "bore_lp_pole",
]

TRUMPET_BOUNDS_BASE = {
    "lip_ratio": (0.895, 0.97),
    "lip_q": (2.0, 12.0),
    "zeta": (0.10, 1.5),
    "bell_hz": (500.0, 2500.0),
    "bell_q": (0.5, 1.5),
    "bell_gain": (0.68, 0.92),
    "steepening": (0.0, 3.5),
    "tongue": (0.5, 6.0),
    "pressure.0": (0.02, 0.50),
    "pressure.1": (0.40, 3.0),
    "pressure_slope": (-0.3, 1.5),
    "formant_hz": (500.0, 3500.0),
    "formant_db": (-8.0, 12.0),
    "lowpass_hz": (1600.0, 8000.0),
    "attack_s": (0.001, 0.015),
    "breath_noise": (0.0, 0.015),
    "noise": (0.0, 0.15),
    "lip_rest": (0.0, 0.25),
    "bore_lp_pole": (0.0, 0.45),
}


def make_trumpet_batch_evaluator(
    data,
    *,
    double_hp=True,
    use_physics_ext=False,
    max_tilt=2.0,
    pp_weight=1.0,
):
    """Build a JIT-compiled GPU evaluator taking X (B, D) -> losses (B,).

    Evaluates all `(B, N_notes)` trajectories in parallel using `vmap` over both
    candidates and notes!
    """
    n = data["n"]
    nfft = 1 << math.ceil(math.log2(n + 4096))
    freqs_fft = jnp.fft.rfftfreq(nfft, 1.0 / SR).astype(jnp.float32)
    z_fft = jnp.exp(-2j * jnp.pi * freqs_fft / SR)
    dc_b = jnp.array([1.0, -1.0], dtype=jnp.float32)
    dc_a = jnp.array([1.0, -0.9985], dtype=jnp.float32)
    h_nums = jnp.arange(1, 25, dtype=jnp.float32)

    # Precompute phase ramp for tongue seed per note (constant across params!)
    t_arr = jnp.arange(n, dtype=jnp.float32) / SR
    seed_sin_all = jnp.sin(2.0 * jnp.pi * data["f0"][:, None] * t_arr[None, :])

    # 1 ms breath smoother frequency response
    p_alpha = 1.0 - math.exp(-1.0 / (0.001 * SR))
    H_smooth = p_alpha / (1.0 + (p_alpha - 1.0) * z_fft)

    def eval_one_candidate(x):
        lip_ratio = x[0]
        lip_q = x[1]
        zeta = x[2]
        bell_hz = x[3]
        bell_q = x[4]
        bell_gain = x[5]
        steep = x[6]
        tongue_gain = x[7]
        p0 = x[8]
        p1 = x[9]
        p_slope = x[10]
        formant_hz = x[11]
        formant_db = x[12]
        lowpass_hz = x[13]
        attack_s = x[14]
        breath_noise = x[15]
        noise_amp = x[16]
        lip_rest = x[17] if use_physics_ext else jnp.float32(0.0)
        bore_lp = x[18] if use_physics_ext else jnp.float32(0.0)

        bb, ba = jf.bell_coeffs_jax(bell_hz, bell_q, SR)
        # Pre-compute shared frequency responses for all notes of this candidate
        H_hp = jf.butter1_hp_response(z_fft, bell_hz if double_hp else jnp.float32(25.0), SR)
        H_eq = jf.peaking_eq_response(z_fft, formant_hz, formant_db, 1.2, SR)
        H_lp = jf.butter3_lp_response(z_fft, lowpass_hz, SR)
        H_post_pre_air = H_hp * H_eq
        H_post_lp = H_lp

        def render_and_measure_note(f0, bore_f0, vel_f, mn, an, s_sin):
            # Breath envelope
            level = p0 * jnp.power(jnp.maximum(p1 / jnp.maximum(p0, 1e-4), 1.01), vel_f)
            level = level * jnp.power(f0 / 440.0, p_slope)
            breath = level * (1.0 - jnp.exp(-data["age"] / jnp.maximum(attack_s, 1e-4))) * data["rel_env"]
            # 1 ms one-pole smooth via FFT (causal, zero-padded)
            breath = jnp.maximum(jf.apply_freq_response(breath, H_smooth, nfft), 0.0)

            pd_bell = jf.phase_delay_jax(bb, ba, f0, SR)
            pd_dc = jf.phase_delay_jax(dc_b, dc_a, f0, SR)
            # Include viscothermal wall-loss phase delay when enabled
            w0 = 2.0 * jnp.pi * f0 / SR
            z0 = jnp.exp(-1j * w0)
            pd_wall = jnp.where(
                bore_lp > 1e-6,
                -jnp.angle((1.0 - bore_lp) / (1.0 - bore_lp * z0)) / w0,
                jnp.float32(0.0),
            )
            d_val = jnp.maximum(SR / bore_f0 - pd_bell - pd_dc - pd_wall, 4.0)
            delay = jnp.full((n,), d_val, dtype=jnp.float32)
            lip_hz = jnp.full((n,), f0 * lip_ratio, dtype=jnp.float32)
            mouth = breath * (1.0 + noise_amp * mn)
            seed = tongue_gain * data["tongue_env"] * s_sin

            raw = jf.brass_scan(
                delay, lip_hz, mouth, seed, SR, lip_q, zeta, bb, ba, bell_gain, steep,
                lip_rest=lip_rest, bore_lp_pole=bore_lp, unroll=4,
            )
            # Post filters + breath air noise + lowpass
            y = jf.apply_freq_response(raw, H_post_pre_air, nfft)
            y = y + breath_noise * an * jnp.sqrt(jnp.maximum(breath, 0.0)) * (1.0 + 3.0 * data["tongue_env"])
            y = jf.apply_freq_response(y, H_post_lp, nfft)
            return _gpu_note_features(y, f0, data["on_i"], data["off_i"])

        spoke, cents, h_mod, v_mod, v_has, rms_mod, atk_mod, atk_ok = jax.vmap(render_and_measure_note)(
            data["f0"], data["bore_f0"], data["vel_frac"],
            data["mouth_noise"], data["air_noise"], seed_sin_all,
        )

        # Evaluate optimal tilt on a 17-point grid in [-max_tilt, max_tilt] (or 0 if max_tilt==0)
        if max_tilt > 0.0:
            tilt_grid = jnp.linspace(-max_tilt, max_tilt, 17, dtype=jnp.float32)
        else:
            tilt_grid = jnp.array([0.0], dtype=jnp.float32)

        x_oct = jnp.maximum(0.0, jnp.log2(h_nums[None, :] * data["f0"][:, None] / 1000.0))  # (N_notes, 24)
        mask_h = data["target_h_mask"]
        h_count = jnp.maximum(jnp.sum(mask_h, axis=-1), 1.0)

        def harm_mse_for_tilt(t_val):
            shifted = h_mod + t_val * x_oct
            # Renormalize in power space over valid harmonics
            pow_lin = jnp.where(mask_h > 0.5, jnp.power(10.0, shifted / 10.0), 0.0)
            norm_db = 10.0 * jnp.log10(jnp.sum(pow_lin, axis=-1, keepdims=True) + 1e-30)
            mod_tilted = jnp.maximum(shifted - norm_db, FLOOR)
            sq = jnp.where(mask_h > 0.5, (data["target_h"] - mod_tilted) ** 2, 0.0)
            return jnp.sum(sq, axis=-1) / h_count  # (N_notes,)

        all_harm = jax.vmap(harm_mse_for_tilt)(tilt_grid)  # (T, N_notes)
        valid_f = spoke.astype(jnp.float32)
        tilt_totals = jnp.sum(all_harm * valid_f[None, :], axis=-1)
        best_t_i = jnp.argmin(tilt_totals)
        harm_loss = all_harm[best_t_i]

        # Valley breathiness loss
        v_ok = v_has & (data["target_valley_ok"] > 0.5)
        valley_loss = jnp.where(v_ok, 0.25 * (v_mod - data["target_valley"]) ** 2, 0.0)

        # Attack loss (capped at log(3)^2)
        a_ok = atk_ok & (data["target_attack_ok"] > 0.5)
        log_r = jnp.log(jnp.maximum(atk_mod, 0.01) / jnp.maximum(data["target_attack"], 0.01))
        attack_loss = jnp.where(a_ok, 10.0 * jnp.minimum(log_r * log_r, math.log(3.0) ** 2), 0.0)

        # Dynamic step loss vs mf of same pitch
        mf_rms_mod = rms_mod[data["mf_pair_idx"]]
        mf_rms_tgt = data["target_rms"][data["mf_pair_idx"]]
        mf_spoke = spoke[data["mf_pair_idx"]]
        step_ok = (data["mf_pair_ok"] > 0.5) & mf_spoke
        step_loss = jnp.where(step_ok, 0.5 * ((rms_mod - mf_rms_mod) - (data["target_rms"] - mf_rms_tgt)) ** 2, 0.0)

        # Optional extra weight on pp notes to eliminate pp brightness
        dyn_w = jnp.where(data["dyn_idx"] == 0, jnp.float32(pp_weight), jnp.float32(1.0))
        note_total = jnp.where(spoke, dyn_w * harm_loss + valley_loss + attack_loss + step_loss, jnp.float32(400.0))
        return jnp.mean(note_total)

    batched_fn = jax.jit(jax.vmap(eval_one_candidate))

    def eval_batch(X_np):
        out = batched_fn(jnp.asarray(X_np, dtype=jnp.float32))
        return np.asarray(out, dtype=np.float64)

    return eval_batch


def run_benchmark(out_path: Path | None = None):
    """Benchmark Numba CPU vs JAX GPU (`vmap` + `lax.scan`) on trumpet & cello oscillators."""
    from soundbench.scripts.models import fiddle

    print("JAX devices:", jax.devices(), flush=True)
    results = {"device": str(jax.devices()[0]), "benchmarks": {}}

    # --- 1. Trumpet 1.0 s oscillator benchmark ---
    c = cw.load_config("trumpet")
    rows = [dict(time=0.05, off=1.05, pitch=70, velocity=72)]
    p = cw.plan(rows, 1.2, c, "trumpet")
    n = len(p["breath"])
    bb, ba = cw.bell(c, SR)
    delay = SR / p["bore_hz"] - cw.phase_delay(bb, ba, p["note_hz"], SR) - cw.phase_delay([1, -1], [1, -0.9985], p["note_hz"], SR)
    lip_hz = p["note_hz"] * c["lip_ratio"]
    mouth = p["breath"]
    seed = c["tongue"] * p["tongue"] * np.sin(2 * np.pi * np.cumsum(p["note_hz"]) / SR)

    # Warmup Numba CPU
    _ = cw._brass(delay, lip_hz, mouth, seed, SR, c["lip_q"], c["zeta"], bb, ba, c["bell_gain"], c["steepening"])
    t0 = time.perf_counter()
    n_cpu = 32
    for _ in range(n_cpu):
        _ = cw._brass(delay, lip_hz, mouth, seed, SR, c["lip_q"], c["zeta"], bb, ba, c["bell_gain"], c["steepening"])
    cpu_per_note_ms = (time.perf_counter() - t0) * 1000.0 / n_cpu

    # JAX GPU vmap across batch sizes
    def brass_batch(delays, lip_hzs, mouths, seeds, lip_qs, zetas):
        return jax.vmap(
            lambda d, l, m, s, q, z: jf.brass_scan(
                d, l, m, s, SR, q, z, jnp.asarray(bb, jnp.float32), jnp.asarray(ba, jnp.float32),
                jnp.float32(c["bell_gain"]), jnp.float32(c["steepening"]),
            )
        )(delays, lip_hzs, mouths, seeds, lip_qs, zetas)

    brass_jit = jax.jit(brass_batch)
    tr_bench = {"cpu_numba_1core_ms_per_note": round(cpu_per_note_ms, 3), "gpu_batches": {}}
    for B in (64, 256, 512, 1024):
        d_b = jnp.repeat(jnp.asarray(delay, jnp.float32)[None, :], B, axis=0)
        l_b = jnp.repeat(jnp.asarray(lip_hz, jnp.float32)[None, :], B, axis=0)
        m_b = jnp.repeat(jnp.asarray(mouth, jnp.float32)[None, :], B, axis=0)
        s_b = jnp.repeat(jnp.asarray(seed, jnp.float32)[None, :], B, axis=0)
        q_b = jnp.linspace(4.0, 11.0, B, dtype=jnp.float32)
        z_b = jnp.linspace(0.3, 1.2, B, dtype=jnp.float32)
        t_comp0 = time.perf_counter()
        out = brass_jit(d_b, l_b, m_b, s_b, q_b, z_b)
        out.block_until_ready()
        comp_s = time.perf_counter() - t_comp0
        t_run0 = time.perf_counter()
        for _ in range(3):
            out = brass_jit(d_b, l_b, m_b, s_b, q_b, z_b)
            out.block_until_ready()
        run_s = (time.perf_counter() - t_run0) / 3.0
        ms_per = run_s * 1000.0 / B
        speedup = cpu_per_note_ms / ms_per
        tr_bench["gpu_batches"][str(B)] = dict(
            compile_s=round(comp_s, 3),
            batch_wall_s=round(run_s, 4),
            ms_per_note=round(ms_per, 4),
            speedup_vs_1core_cpu=round(speedup, 1),
        )
        print(f"[bench trumpet 1.2s] B={B:4d}: {run_s:.3f}s/batch ({ms_per:.3f} ms/note, {speedup:.1f}x vs 1-core Numba {cpu_per_note_ms:.2f} ms/note)", flush=True)
    results["benchmarks"]["trumpet_1.2s"] = tr_bench

    # --- 2. Cello 1.0 s hyperbolic Stribeck oscillator benchmark (96 kHz!) ---
    cf = fiddle.load_config(fiddle.preset_path("cello"))
    f_rows = [dict(time=0.0, off=1.0, pitch=50, velocity=90, vibrato=0)]
    f_notes, _ = fiddle.plan(f_rows, 1.1, cf, 1, player=True)
    k = fiddle._Controls(f_notes, cf, noise=True)(0, round(1.1 * SR))
    held = np.repeat(np.stack([k[name] for name in ("pitch", "force", "speed", "beta", "damping", "roughness", "excite")]), 2, axis=2)
    held[4] **= 0.5
    bank, phase, low = fiddle._loss(json.dumps(cf["strings"], sort_keys=True))
    imp = np.array(cf["strings"]["impedance"])
    s_idx = f_notes[0]["string"]

    # Warmup Numba CPU (4-string kernel, since fiddle only has 4-string kernel)
    _ = fiddle._kernel(
        held[0], held[1], held[2], held[3], held[4], held[5], held[6],
        bank, phase, low, imp, cf["strings"]["dispersion"], cf["strings"]["coupling"],
        cf["bow"]["mu_static"], cf["bow"]["mu_dynamic"], cf["bow"]["stribeck_velocity"],
        True, float(fiddle.RATE),
    )
    t0 = time.perf_counter()
    n_cpu_f = 8
    for _ in range(n_cpu_f):
        _ = fiddle._kernel(
            held[0], held[1], held[2], held[3], held[4], held[5], held[6],
            bank, phase, low, imp, cf["strings"]["dispersion"], cf["strings"]["coupling"],
            cf["bow"]["mu_static"], cf["bow"]["mu_dynamic"], cf["bow"]["stribeck_velocity"],
            True, float(fiddle.RATE),
        )
    cpu_f_ms = (time.perf_counter() - t0) * 1000.0 / n_cpu_f

    bank_j = jnp.asarray(bank, jnp.float32)
    phase_j = jnp.asarray(phase, jnp.float32)

    def fiddle_batch(p_b, f_b, s_b, b_b, d_b, r_b, e_b, vs_b):
        return jax.vmap(
            lambda p_, f_, s_, b_, d_, r_, e_, vs_: jf.fiddle_single_scan(
                p_, f_, s_, b_, d_, r_, e_,
                bank_j, phase_j, low, jnp.float32(imp[s_idx]),
                jnp.float32(cf["strings"]["dispersion"]), jnp.float32(cf["strings"]["coupling"]),
                jnp.float32(cf["bow"]["mu_static"]), jnp.float32(cf["bow"]["mu_dynamic"]),
                vs_, hyperbolic=True, rate=float(fiddle.RATE),
            )
        )(p_b, f_b, s_b, b_b, d_b, r_b, e_b, vs_b)

    fiddle_jit = jax.jit(fiddle_batch)
    fi_bench = {"cpu_numba_1core_ms_per_note": round(cpu_f_ms, 3), "gpu_batches": {}}
    for B in (64, 256, 512, 1024):
        args_b = [jnp.repeat(jnp.asarray(held[m, s_idx], jnp.float32)[None, :], B, axis=0) for m in range(7)]
        vs_b = jnp.linspace(0.05, 0.25, B, dtype=jnp.float32)
        t_comp0 = time.perf_counter()
        out_b, out_s = fiddle_jit(*args_b, vs_b)
        out_b.block_until_ready()
        comp_s = time.perf_counter() - t_comp0
        t_run0 = time.perf_counter()
        for _ in range(3):
            out_b, out_s = fiddle_jit(*args_b, vs_b)
            out_b.block_until_ready()
        run_s = (time.perf_counter() - t_run0) / 3.0
        ms_per = run_s * 1000.0 / B
        speedup = cpu_f_ms / ms_per
        fi_bench["gpu_batches"][str(B)] = dict(
            compile_s=round(comp_s, 3),
            batch_wall_s=round(run_s, 4),
            ms_per_note=round(ms_per, 4),
            speedup_vs_1core_cpu=round(speedup, 1),
        )
        print(f"[bench cello 1.1s@96k] B={B:4d}: {run_s:.3f}s/batch ({ms_per:.3f} ms/note, {speedup:.1f}x vs 1-core Numba {cpu_f_ms:.2f} ms/note)", flush=True)
    results["benchmarks"]["cello_1.1s_96k"] = fi_bench

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", action="store_true", help="Run CPU-vs-GPU oscillator benchmark")
    ap.add_argument("--out", type=Path, default=Path("build/gpu-fit/benchmark.json"))
    args = ap.parse_args()
    if args.benchmark:
        run_benchmark(args.out)


if __name__ == "__main__":
    main()
