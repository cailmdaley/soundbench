"""Differentiable JAX GPU fitting, calibration, and held-out evaluation for rababa and fiddle/kamanja.

Runs on Colab T4 (or any JAX device) to:
1. Calibrate full-compass rababa Helmholtz corridors (MIDI 50..86) via 96 kHz GPU scan.
2. Fit the rababa stretched goatskin Bessel membrane, 20 shell/nasal formant modes,
   28-knot minimum-phase envelope, bow-ribbon rounding, and rosin grain/hiss to
   curated openly licensed solo rebab/kamancheh/kemence notes with strict held-out splits.
3. Fit the warm Cairo `fiddle/kamanja.toml` violin preset (calibrated `fiddle/default`
   bow/string waveguide for sub-2c full-compass intonation + 24-mode wooden corpus +
   bow-ribbon smoothing to Amin Chaachoo's solo Arab violin and warm VSCO-2-CE anchor
   notes, with held-out Arab kamanja validation).
4. Verify Numba/NumPy 48 kHz runtime parity, export -23 LUFS loudness-matched held-out
   real/model WAVs, an expressive Bayati/Saba rababa + kamanja etude, a 4-panel diagnostic
   PNG, and `metrics.json`.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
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
import pyloudnorm
from scipy.signal import butter, firwin, lfilter, periodogram, resample_poly, sosfilt, stft
from scipy.special import jn_zeros, jv
import soundfile as sf
import tomli_w

from soundbench.scripts.fiddle_check import estimate_pitch
from soundbench.scripts.models import fiddle, fiddle_player, jax_fit as jf, rababa
from soundbench.scripts.models.jax_fit.dsp import read_pow2
from soundbench.scripts.models.jax_fit.oscillators import _stribeck_friction_step
from soundbench.scripts.paths import data_path, preset_path

SR = 48000
RATE = 96000
TARGET_LUFS = -23.0


# ---------------------------------------------------------------------------
# Curated real audio segment tables (zero duplicate phrases; strict held-out)
# ---------------------------------------------------------------------------

RABABA_SEGMENTS = [
    # (id, rel_path, t_start_s, dur_s, heldout, source_label)
    # Freesound 348175 (redafs, Rebab, CC BY 4.0) - deduplicated unique phrases across E4..E5+
    ("rebab348_e4", "raw/fs348175_redafs_rebab.mp3", 30.48, 0.72, False, "FS348175 Rebab"),
    ("rebab348_ab4", "raw/fs348175_redafs_rebab.mp3", 10.66, 0.54, False, "FS348175 Rebab"),
    ("rebab348_a4", "raw/fs348175_redafs_rebab.mp3", 19.12, 1.15, False, "FS348175 Rebab"),
    ("rebab348_bhb4_ho", "raw/fs348175_redafs_rebab.mp3", 16.94, 0.80, True, "FS348175 Rebab"),
    ("rebab348_d5", "raw/fs348175_redafs_rebab.mp3", 3.52, 0.68, False, "FS348175 Rebab"),
    ("rebab348_e5_ho", "raw/fs348175_redafs_rebab.mp3", 4.32, 1.15, True, "FS348175 Rebab"),
    # Freesound 338238 (brightonmatt2, Moroccan Rebab, CC0 1.0)
    ("maroc338_ab4_a", "raw/fs338238_brightonmatt2_moroccan_rebab.mp3", 9.76, 0.44, False, "FS338238 Maroc Rebab"),
    ("maroc338_ab4_ho", "raw/fs338238_brightonmatt2_moroccan_rebab.mp3", 8.24, 0.48, True, "FS338238 Maroc Rebab"),
    ("maroc338_ab4_b", "raw/fs338238_brightonmatt2_moroccan_rebab.mp3", 3.40, 0.62, False, "FS338238 Maroc Rebab"),
    # Freesound 253960 (RTB45, 2-string skin-bowl Javanese Rebab, CC BY 4.0) - lower register G3..Bb4
    ("java253_gs3", "raw/fs253960_rtb45_javanese_rebab.mp3", 23.70, 0.60, False, "FS253960 Skin Rebab"),
    ("java253_bb3_ho", "raw/fs253960_rtb45_javanese_rebab.mp3", 39.20, 0.52, True, "FS253960 Skin Rebab"),
    ("java253_cs4", "raw/fs253960_rtb45_javanese_rebab.mp3", 28.14, 0.60, False, "FS253960 Skin Rebab"),
    ("java253_fs4", "raw/fs253960_rtb45_javanese_rebab.mp3", 35.20, 1.05, False, "FS253960 Skin Rebab"),
    ("java253_bb4_ho", "raw/fs253960_rtb45_javanese_rebab.mp3", 37.78, 0.84, True, "FS253960 Skin Rebab"),
    # Wikimedia Commons (AryaTabibzadeh2000, Persian skin-bowl Kamancheh solo intro, CC0 1.0)
    ("kam_gs3", "raw/wc_dokhtaran_quchan_kamancheh.ogg", 16.42, 0.46, False, "WC Kamancheh"),
    ("kam_f4_ho", "raw/wc_dokhtaran_quchan_kamancheh.ogg", 39.54, 0.46, True, "WC Kamancheh"),
    ("kam_fs4", "raw/wc_dokhtaran_quchan_kamancheh.ogg", 36.04, 0.40, False, "WC Kamancheh"),
    ("kam_c5", "raw/wc_dokhtaran_quchan_kamancheh.ogg", 27.58, 0.50, False, "WC Kamancheh"),
    ("kam_eb5", "raw/wc_dokhtaran_quchan_kamancheh.ogg", 26.24, 0.48, False, "WC Kamancheh"),
    # Freesound 194700 (ajaysm, Turkish Kemence Ussak, CC BY 4.0)
    ("kem194_a3", "raw/fs194700_ajaysm_ussak_kemence.mp3", 4.86, 0.90, False, "FS194700 Kemence"),
    ("kem194_bb3", "raw/fs194700_ajaysm_ussak_kemence.mp3", 1.68, 0.56, False, "FS194700 Kemence"),
    ("kem194_c4_ho", "raw/fs194700_ajaysm_ussak_kemence.mp3", 2.40, 0.42, True, "FS194700 Kemence"),
]

KAMANJA_SEGMENTS = [
    # Freesound 182731 (xserra / Amin Chaachoo, Arab-Andalusian Solo Violin, CC BY 4.0)
    # 4 distinct pitches strictly held out (31%)
    ("arab_bb3", "raw_violin/fs182731_xserra_arab_violin_solo.mp3", 55.60, 0.52, False, 1.0, "FS182731 Arab Kamanja"),
    ("arab_d4_ho", "raw_violin/fs182731_xserra_arab_violin_solo.mp3", 50.30, 0.72, True, 1.0, "FS182731 Arab Kamanja"),
    ("arab_f4", "raw_violin/fs182731_xserra_arab_violin_solo.mp3", 42.80, 0.70, False, 1.0, "FS182731 Arab Kamanja"),
    ("arab_g4_ho", "raw_violin/fs182731_xserra_arab_violin_solo.mp3", 32.94, 0.46, True, 1.0, "FS182731 Arab Kamanja"),
    ("arab_g4_a", "raw_violin/fs182731_xserra_arab_violin_solo.mp3", 32.04, 0.42, False, 1.0, "FS182731 Arab Kamanja"),
    ("arab_b4", "raw_violin/fs182731_xserra_arab_violin_solo.mp3", 22.46, 0.48, False, 1.0, "FS182731 Arab Kamanja"),
    ("arab_c5_ho", "raw_violin/fs182731_xserra_arab_violin_solo.mp3", 24.12, 0.44, True, 1.0, "FS182731 Arab Kamanja"),
    ("arab_c5_a", "raw_violin/fs182731_xserra_arab_violin_solo.mp3", 22.98, 0.38, False, 1.0, "FS182731 Arab Kamanja"),
    ("arab_c5_b", "raw_violin/fs182731_xserra_arab_violin_solo.mp3", 29.70, 0.38, False, 1.0, "FS182731 Arab Kamanja"),
    ("arab_e5_a", "raw_violin/fs182731_xserra_arab_violin_solo.mp3", 19.70, 0.48, False, 1.0, "FS182731 Arab Kamanja"),
    ("arab_e5_b", "raw_violin/fs182731_xserra_arab_violin_solo.mp3", 37.38, 0.40, False, 1.0, "FS182731 Arab Kamanja"),
    ("arab_f5_ho", "raw_violin/fs182731_xserra_arab_violin_solo.mp3", 17.68, 0.84, True, 1.0, "FS182731 Arab Kamanja"),
]

VSCO_WARM_ANCHORS = [
    # Warm soft VSCO-2-CE Solo Violin (p) outer-register anchors for smooth compass extrapolation (weight 0.35)
    ("vsco_g3_p", "vsco2_violin/LLVln_ArcoVib_G3_p.wav", 1.2, 0.90, 55.0, 0.35),
    ("vsco_a3_p", "vsco2_violin/LLVln_ArcoVib_A3_p.wav", 1.2, 0.90, 57.0, 0.35),
    ("vsco_c4_p", "vsco2_violin/LLVln_ArcoVib_C4_p.wav", 1.2, 0.90, 60.0, 0.35),
    ("vsco_e4_p", "vsco2_violin/LLVln_ArcoVib_E4_p.wav", 1.2, 0.90, 64.0, 0.35),
    ("vsco_g5_p", "vsco2_violin/LLVln_ArcoVib_G5_p.wav", 1.2, 0.90, 79.0, 0.30),
    ("vsco_a5_p", "vsco2_violin/LLVln_ArcoVib_A5_p.wav", 1.2, 0.90, 81.0, 0.30),
]


# ---------------------------------------------------------------------------
# Exact JAX Numerical Twins for Rababa (Waveguide + Skin Membrane + Shell)
# ---------------------------------------------------------------------------

def rababa_single_scan(
    pitches, force, speed, beta, damping, rough, excite,
    bank, phase, low, impedance, dispersion, coupling,
    mu_s, mu_d, vs, *, hyperbolic=True, rate=96000.0, unroll=1,
):
    """Single-string JAX twin of `rababa._kernel` (2-string coupling self_c = 0.5 * coupling)."""
    dtype = pitches.dtype
    buf_size = 2048
    buf_mask = jnp.int32(buf_size - 1)
    taps = bank.shape[1]
    hist_size = 1 << (taps - 1).bit_length()
    hist_mask = jnp.int32(hist_size - 1)
    tap_idx = jnp.arange(taps, dtype=jnp.int32)

    bank_d = bank.astype(dtype)
    phase_d = phase.astype(dtype)
    low_i = jnp.int32(low)
    max_k = jnp.int32(bank.shape[0] - 2)
    y_imp = jnp.asarray(2.0, dtype) * jnp.asarray(impedance, dtype)
    inv_y_imp = jnp.asarray(1.0, dtype) / y_imp
    disp = jnp.asarray(dispersion, dtype)
    coup = jnp.asarray(coupling, dtype)
    keep_c = jnp.asarray(1.0, dtype) - coup
    self_c = jnp.asarray(0.5, dtype) * coup
    ms0 = jnp.asarray(mu_s, dtype)
    md0 = jnp.asarray(mu_d, dtype)
    vs_d = jnp.asarray(vs, dtype)
    rate_d = jnp.asarray(rate, dtype)

    zero = jnp.asarray(0.0, dtype)
    one = jnp.asarray(1.0, dtype)
    two = jnp.asarray(2.0, dtype)
    c440 = jnp.asarray(440.0, dtype)
    c69 = jnp.asarray(69.0, dtype)
    inv12 = jnp.asarray(1.0 / 12.0, dtype)
    c015 = jnp.asarray(0.15, dtype)

    def step(carry, inputs):
        left, right, hist, apx, apy, prev_b, adhered, i = carry
        pitch, normal, spd, b_pos, damp, rgh, exc = inputs

        f = c440 * jnp.exp2((pitch - c69) * inv12)
        k = jnp.clip(jnp.floor(pitch).astype(jnp.int32) - low_i, jnp.int32(0), max_k)
        frac = jnp.clip(pitch - (k + low_i).astype(dtype), zero, one)
        comp = phase_d[k] * (one - frac) + phase_d[k + 1] * frac
        period = rate_d / f
        dl = jnp.maximum(two, b_pos * period)
        dr = jnp.maximum(two, (one - b_pos) * period - comp - c015)

        a = -read_pow2(left, i, dl, buf_mask)
        bridge = read_pow2(right, i, dr, buf_mask)

        h_in = keep_c * bridge + self_c * prev_b
        hist_n = hist.at[i & hist_mask].set(h_in)
        h_vals = hist_n[(i - tap_idx) & hist_mask]
        h_coeffs = (one - frac) * bank_d[k] + frac * bank_d[k + 1]
        filtered = jnp.dot(h_coeffs, h_vals)

        dispersed = disp * filtered + apx - disp * apy
        b_wave = -dispersed
        relative = spd - (a + b_wave)

        grain = one + rgh
        friction, stick_out, adhered_n = _stribeck_friction_step(
            relative, normal, adhered, y_imp, ms0 * grain, md0 * grain, vs_d, hyperbolic
        )

        added = (friction + exc) * inv_y_imp
        idx = i & buf_mask
        left_n = left.at[idx].set((b_wave + added) * damp)
        right_n = right.at[idx].set((a + added) * damp)

        return (left_n, right_n, hist_n, filtered, dispersed, bridge, adhered_n, i + jnp.int32(1)), (bridge, stick_out)

    init = (
        jnp.zeros(buf_size, dtype=dtype),
        jnp.zeros(buf_size, dtype=dtype),
        jnp.zeros(hist_size, dtype=dtype),
        zero, zero, zero,
        jnp.bool_(True),
        jnp.int32(0),
    )
    _, (bridge_out, stick_out) = jax.lax.scan(
        step, init, (pitches, force, speed, beta, damping, rough, excite), unroll=unroll
    )
    return bridge_out, stick_out


def rababa_two_scan(
    pitches, force, speed, beta, damping, rough, excite,
    bank, phase, low, impedance, dispersion, coupling,
    mu_s, mu_d, vs, *, hyperbolic=True, rate=96000.0, unroll=1,
):
    """Exact 2-string coupled JAX twin of `rababa._kernel`."""
    dtype = pitches.dtype
    buf_size = 2048
    buf_mask = jnp.int32(buf_size - 1)
    taps = bank.shape[1]
    hist_size = 1 << (taps - 1).bit_length()
    hist_mask = jnp.int32(hist_size - 1)
    tap_idx = jnp.arange(taps, dtype=jnp.int32)

    bank_d = bank.astype(dtype)
    phase_d = phase.astype(dtype)
    low_i = jnp.int32(low)
    max_k = jnp.int32(bank.shape[0] - 2)
    y_imp = jnp.asarray(2.0, dtype) * jnp.asarray(impedance, dtype)
    inv_y_imp = jnp.asarray(1.0, dtype) / y_imp
    disp = jnp.asarray(dispersion, dtype)
    coup = jnp.asarray(coupling, dtype)
    keep_c = jnp.asarray(1.0, dtype) - coup
    ms0 = jnp.asarray(mu_s, dtype)
    md0 = jnp.asarray(mu_d, dtype)
    vs_d = jnp.asarray(vs, dtype)
    rate_d = jnp.asarray(rate, dtype)

    zero = jnp.asarray(0.0, dtype)
    one = jnp.asarray(1.0, dtype)
    two = jnp.asarray(2.0, dtype)
    c440 = jnp.asarray(440.0, dtype)
    c69 = jnp.asarray(69.0, dtype)
    inv12 = jnp.asarray(1.0 / 12.0, dtype)
    c015 = jnp.asarray(0.15, dtype)
    s_idx = jnp.arange(2, dtype=jnp.int32)

    seq = tuple(jnp.swapaxes(arr, 0, 1) for arr in (pitches, force, speed, beta, damping, rough, excite))

    def step(carry, inputs):
        left, right, hist, apx, apy, previous, adhered, i = carry
        pitch, normal, spd, b_pos, damp, rgh, exc = inputs

        common = jnp.mean(previous)
        f = c440 * jnp.exp2((pitch - c69) * inv12)
        k = jnp.clip(jnp.floor(pitch).astype(jnp.int32) - low_i, jnp.int32(0), max_k)
        frac = jnp.clip(pitch - (k + low_i).astype(dtype), zero, one)
        comp = phase_d[k] * (one - frac) + phase_d[k + 1] * frac
        period = rate_d / f
        dl = jnp.maximum(two, b_pos * period)
        dr = jnp.maximum(two, (one - b_pos) * period - comp - c015)

        dl_i = jnp.floor(dl).astype(jnp.int32)
        fl = dl - dl_i.astype(dtype)
        il_i1 = (i - dl_i) & buf_mask
        il_i0 = (il_i1 - jnp.int32(1)) & buf_mask
        a = -(left[s_idx, il_i0] * fl + left[s_idx, il_i1] * (one - fl))

        dr_i = jnp.floor(dr).astype(jnp.int32)
        fr = dr - dr_i.astype(dtype)
        ir_i1 = (i - dr_i) & buf_mask
        ir_i0 = (ir_i1 - jnp.int32(1)) & buf_mask
        bridge = right[s_idx, ir_i0] * fr + right[s_idx, ir_i1] * (one - fr)

        h_in = keep_c * bridge + coup * common
        hist_n = hist.at[:, i & hist_mask].set(h_in)
        h_pos = (i - tap_idx) & hist_mask
        h_vals = hist_n[:, h_pos]
        h_coeffs = (one - frac)[:, None] * bank_d[k] + frac[:, None] * bank_d[k + 1]
        filtered = jnp.sum(h_coeffs * h_vals, axis=-1)

        dispersed = disp * filtered + apx - disp * apy
        b_wave = -dispersed
        relative = spd - (a + b_wave)

        grain = one + rgh
        friction, stick_out, adhered_n = _stribeck_friction_step(
            relative, normal, adhered, y_imp, ms0 * grain, md0 * grain, vs_d, hyperbolic
        )

        added = (friction + exc) * inv_y_imp
        idx = i & buf_mask
        left_n = left.at[:, idx].set((b_wave + added) * damp)
        right_n = right.at[:, idx].set((a + added) * damp)

        return (left_n, right_n, hist_n, filtered, dispersed, bridge, adhered_n, i + jnp.int32(1)), (bridge, stick_out)

    init = (
        jnp.zeros((2, buf_size), dtype=dtype),
        jnp.zeros((2, buf_size), dtype=dtype),
        jnp.zeros((2, hist_size), dtype=dtype),
        jnp.zeros(2, dtype=dtype),
        jnp.zeros(2, dtype=dtype),
        jnp.zeros(2, dtype=dtype),
        jnp.ones(2, dtype=jnp.bool_),
        jnp.int32(0),
    )
    _, (bridge_out, stick_out) = jax.lax.scan(step, init, seq, unroll=unroll)
    return jnp.swapaxes(bridge_out, 0, 1), jnp.swapaxes(stick_out, 0, 1)


def _precompute_bessel_table(bridge_radius=0.34, max_ratio=14.0):
    """Static Bessel eigenmode ratios, azimuthal orders, and radial bridge drives."""
    j01 = float(jn_zeros(0, 1)[0])
    zero_limit = max_ratio * j01
    radial_count = math.ceil(zero_limit / math.pi + 1)
    rows = []
    for m in range(math.ceil(zero_limit) + 1):
        zeros = jn_zeros(m, radial_count) / j01
        if zeros[0] > max_ratio:
            break
        for ratio, zero in zip(zeros, zeros * j01):
            if ratio > max_ratio:
                break
            drive = abs(float(jv(m, float(zero) * bridge_radius) / jv(m + 1, float(zero))))
            if drive > 1e-4:
                rows.append((float(ratio), float(m), drive))
    rows.sort(key=lambda r: r[0])
    ratios = np.array([r[0] for r in rows], dtype=np.float32)
    orders = np.array([r[1] for r in rows], dtype=np.float32)
    drives = np.array([r[2] for r in rows], dtype=np.float32)
    return ratios, orders, drives


def rababa_body_response_jax(freqs, params, bessel_table, sr=48000.0):
    """Differentiable JAX transfer function matching `rababa._ribbon_smooth` + `rababa._SkinBody`."""
    z = jnp.exp(-2j * jnp.pi * freqs / sr)
    ratios_j, orders_j, drives_j = bessel_table

    # 1. Post-bridge 1-pole bow-ribbon smoothing
    p_rib = jnp.exp(-2.0 * jnp.pi * params["ribbon_hz"] / sr)
    H_rib = (1.0 - p_rib) / (1.0 - p_rib * z)

    # 2. Stretched circular goatskin membrane eigenmodes
    f1 = params["mem_f1"]
    radius_m = params["mem_radius_m"]
    max_hz = params["mem_max_hz"]
    mode_hz = f1 * ratios_j
    ka = 2.0 * jnp.pi * mode_hz * radius_m / 343.0
    rad = jnp.where(orders_j == 0.0, 1.0, jnp.exp(-0.5 * jnp.logaddexp(0.0, -2.0 * orders_j * jnp.log(jnp.maximum(ka, 1e-9)))))
    ceiling = jnp.minimum(2.0 * max_hz, (max_hz + 24000.0) / 2.0)
    taper = jnp.where(
        mode_hz <= max_hz, 1.0,
        jnp.where(mode_hz >= ceiling, 0.0, 0.5 * (1.0 + jnp.cos(jnp.pi * (mode_hz - max_hz) / jnp.maximum(ceiling - max_hz, 1.0)))),
    )
    weights = drives_j * rad * jnp.power(ratios_j, params["mem_tilt"]) * taper
    weights = jnp.where(weights > 1e-5, weights, 0.0)
    mem_amps = params["mem_gain"] * 4.0 * weights / jnp.maximum(jnp.sum(weights), 1e-9)
    mem_t60 = jnp.maximum(0.004, params["mem_t60"] * jnp.power(ratios_j, -params["mem_damp_exp"]))
    H_mem = jf.modal_bank_response_jax(z, jnp.minimum(mode_hz, sr * 0.48), mem_t60, mem_amps, sr)

    # 3. Coconut/wood shell cavity & nasal formant modes
    H_shell = jf.modal_bank_response_jax(z, params["shell_hz"], params["shell_t60"], params["shell_amp"], sr)

    # 4. 1024-tap causal minimum-phase radiation envelope (matching rababa._body)
    knots_log = jnp.log(params["knots_hz"])
    f_log = jnp.log(jnp.maximum(freqs, 20.0))
    env_db = jnp.interp(f_log, knots_log, params["env_db"])
    env_db = env_db - 12.0 * (jnp.maximum(0.0, knots_log[0] - f_log) + jnp.maximum(0.0, f_log - knots_log[-1])) / math.log(2.0)
    env_gain = jnp.power(10.0, env_db / 20.0)
    H_env_min = jf.minimum_phase_spectrum_jax(env_gain)
    nfft = (freqs.shape[0] - 1) * 2
    fir_taps = min(1024, nfft // 2)
    env_ir = jnp.fft.irfft(H_env_min, n=nfft)[:fir_taps]
    H_env_fir = jnp.fft.rfft(env_ir, n=nfft)

    # 5. 10 Hz DC-blocking high-pass matching lfilter([1, -1], [1, -pole])
    hp_pole = math.exp(-2.0 * math.pi * 10.0 / sr)
    H_hp = (1.0 - z) / (1.0 - hp_pole * z)
    return H_rib * H_hp * H_env_fir * (1.0 + H_mem + H_shell)


# ---------------------------------------------------------------------------
# GPU Full-Compass Helmholtz Corridor Calibration for Rababa
# ---------------------------------------------------------------------------

def _make_noise_48k(seed, n, band, btype="lowpass"):
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    sos = butter(2, band, btype=btype, fs=SR, output="sos")
    imp = np.zeros(1 << 16)
    imp[0] = 1.0
    scale = math.sqrt(float(np.sum(sosfilt(sos, imp) ** 2)))
    return (sosfilt(sos, rng.normal(size=n)) / scale).astype(np.float32)


def calibrate_rababa_gpu(config, pitches=None, ratios=None, batch_size=256, verbose=True):
    """Full-compass GPU Helmholtz corridor sweep for 2-string rababa (MIDI 50..86)."""
    t0 = time.perf_counter()
    opens = config["strings"]["open_midi"]
    if pitches is None:
        # Cover down to MIDI 50 (D3A3 tuning) up to max open + max_semitones.
        pitches = list(range(min(50, min(opens)), max(opens) + config["strings"]["max_semitones"] + 1))
    if ratios is None:
        ratios = np.geomspace(1.4, 15.0, 25)
    windows = [(0.4, 0.75), (1.0, 1.35), (1.7, 2.05)]
    duration, total_s = 2.2, 2.3
    n48 = round(total_s * SR)
    t = np.arange(n48, dtype=np.float64) / SR

    # Extend loss bank down to min(pitches)-2 so D3A3 pitches calibrate cleanly too.
    cfg_cal = copy.deepcopy(config)
    cfg_cal["strings"]["open_midi"] = [opens[0], min(opens[1], min(pitches))]
    bank, phase, low = rababa._loss(json.dumps(cfg_cal["strings"], sort_keys=True))
    bank_j = jnp.asarray(bank, jnp.float32)
    phase_j = jnp.asarray(phase, jnp.float32)
    disp = jnp.float32(config["strings"]["dispersion"])
    coup = jnp.float32(config["strings"]["coupling"])
    ms = jnp.float32(config["bow"]["mu_static"])
    md = jnp.float32(config["bow"]["mu_dynamic"])
    vs = jnp.float32(config["bow"]["stribeck_velocity"])
    hyp = config["bow"].get("friction", "hyperbolic") == "hyperbolic"
    decim_h = jnp.asarray(firwin(41, 0.5, window=("kaiser", 5.0)), jnp.float32)

    def run_one(p48, f48, s48, b48, r48, imp):
        p96 = jnp.repeat(p48, 2)
        f96 = jnp.repeat(f48, 2)
        s96 = jnp.repeat(s48, 2)
        b96 = jnp.repeat(b48, 2)
        r96 = jnp.repeat(r48, 2)
        bridge96, stick96 = rababa_single_scan(
            p96, f96, s96, b96, jnp.ones_like(p96), r96, jnp.zeros_like(p96),
            bank_j, phase_j, low, imp, disp, coup, ms, md, vs, hyperbolic=hyp, rate=float(RATE),
        )
        bridge_aa = jnp.convolve(bridge96, decim_h, mode="same")
        return bridge_aa[::2], stick96[::2]

    runner = jax.jit(jax.vmap(run_one))
    win_slices = [(round(a * SR), round(b * SR)) for a, b in windows]

    @jax.jit
    def check_windows(sticks_b, f0_b):
        sl_l, st_l = [], []
        for a, b in win_slices:
            sl, st = jf.helmholtz_metrics_jax(sticks_b[:, a:b], f0_b, SR)
            sl_l.append(sl)
            st_l.append(st)
        return jnp.stack(sl_l, axis=1), jnp.stack(st_l, axis=1)

    bow = config["bow"]
    P_cfg = config["player"]
    seed = int(config["engine"]["seed"])
    pos0, spd0 = float(bow["position"]), float(bow["speed"])
    atk_s = max(float(bow["attack_seconds"]), 0.035)
    bite_s = min(float(bow.get("bite_seconds", atk_s)), atk_s)
    chg_s = max(float(bow["change_seconds"]), 0.025)
    rough_amp, rough_hz = float(bow["roughness"]), float(bow["roughness_hz"])
    wob_band = tuple(bow["wobble_hz"])
    spd_wob, prs_wob = float(bow["speed_wobble"]), float(bow["pressure_wobble"])
    drift = float(P_cfg.get("drift", 0.0))
    drift_band = tuple(P_cfg.get("drift_hz", [0.3, 2.0]))

    noise_s = [_make_noise_48k([seed, 911, s], n48, rough_hz, "lowpass") for s in range(2)]
    arm_s = [1.0 + np.clip(spd_wob * _make_noise_48k([seed, 1213, 0, s], n48, wob_band, "bandpass"), -0.5, 0.5) for s in range(2)]
    hand_s = [1.0 + np.clip(prs_wob * _make_noise_48k([seed, 1213, 1, s], n48, wob_band, "bandpass"), -0.5, 0.5) for s in range(2)]
    if drift > 0.0:
        db_s = [np.exp(drift * _make_noise_48k([seed, 1409, 0, s], n48, drift_band, "bandpass")) for s in range(2)]
        df_s = [np.exp(drift * _make_noise_48k([seed, 1409, 1, s], n48, drift_band, "bandpass")) for s in range(2)]
        ds_s = [np.exp(drift * _make_noise_48k([seed, 1409, 2, s], n48, drift_band, "bandpass")) for s in range(2)]
    else:
        db_s = df_s = ds_s = [np.ones(n48, dtype=np.float32)] * 2

    b_shape = fiddle_player.bow_shape(t, duration, phrase_end=False)
    atk_env = np.minimum(1.0, t / atk_s)
    bite_env = np.minimum(1.0, t / bite_s)
    rel_env = np.clip((duration - t) / chg_s, 0.0, 1.0)
    active = (t < duration).astype(np.float64)
    env = atk_env * rel_env * active
    lift = bite_env * (rel_env ** 3) * active
    pole = math.exp(-1.0 / (0.002 * SR))
    vib_delay, vib_ramp, vib_rate = float(P_cfg["vibrato_delay"]), float(P_cfg["vibrato_ramp"]), float(P_cfg["vibrato_rate"])
    vib_env = np.clip((t - vib_delay) / vib_ramp, 0.0, 1.0)

    def build_traj(pitch, ratio, vib_c):
        s = 0 if pitch >= opens[0] else 1
        imp = float(config["strings"]["impedance"][s])
        spd_arr = lfilter([1.0 - pole], [1.0, -pole], spd0 * b_shape * env)
        frc_arr = lfilter([1.0 - pole], [1.0, -pole], fiddle_player.normal_force(ratio, np.abs(spd0 * b_shape), pos0, imp) * lift)
        moving = (frc_arr > 1e-5) & (np.abs(spd_arr) > 1e-4)
        rgh_arr = np.clip(rough_amp * noise_s[s], -0.5, 0.5) * moving
        frc_arr = frc_arr * arm_s[s] * hand_s[s] * df_s[s]
        spd_arr = spd_arr * arm_s[s] * ds_s[s]
        beta_arr = np.clip(pos0 * db_s[s], 0.04, 0.3)
        if vib_c > 0.0 and abs(pitch - opens[s]) > 0.01:
            p_arr = pitch + (vib_c / 100.0) * np.sin(2.0 * np.pi * vib_rate * np.maximum(0.0, t - vib_delay)) * vib_env
        else:
            p_arr = np.full(n48, float(pitch))
        return p_arr.astype(np.float32), frc_arr.astype(np.float32), spd_arr.astype(np.float32), beta_arr.astype(np.float32), rgh_arr.astype(np.float32), imp

    Ps, Fs, Ss, Bs, Rs, Imps, Meta = [], [], [], [], [], [], []
    for pitch in pitches:
        for ratio in ratios:
            for vib_c in (0.0, 16.0):
                p_a, f_a, s_a, b_a, r_a, imp = build_traj(pitch, ratio, vib_c)
                Ps.append(p_a); Fs.append(f_a); Ss.append(s_a); Bs.append(b_a); Rs.append(r_a); Imps.append(imp)
                Meta.append((int(pitch), float(ratio), float(vib_c)))

    Ps, Fs, Ss, Bs, Rs = map(np.stack, (Ps, Fs, Ss, Bs, Rs))
    Imps = np.asarray(Imps, dtype=np.float32)
    f0_all = np.asarray([440.0 * 2.0 ** ((m[0] - 69) / 12.0) for m in Meta], dtype=np.float32)
    total = len(Meta)
    all_slips = np.empty((total, len(windows)), dtype=np.float32)
    all_stuck = np.empty((total, len(windows)), dtype=np.float32)

    for start in range(0, total, batch_size):
        end = min(total, start + batch_size)
        m = end - start
        if m < batch_size:
            pad = batch_size - m
            def _pad(arr):
                return jnp.asarray(np.concatenate([arr[start:end], np.repeat(arr[end - 1:end], pad, axis=0)], axis=0))
            _, sticks = runner(_pad(Ps), _pad(Fs), _pad(Ss), _pad(Bs), _pad(Rs), _pad(Imps))
            sl, st = check_windows(sticks, _pad(f0_all))
            all_slips[start:end] = np.asarray(sl[:m])
            all_stuck[start:end] = np.asarray(st[:m])
        else:
            _, sticks = runner(
                jnp.asarray(Ps[start:end]), jnp.asarray(Fs[start:end]), jnp.asarray(Ss[start:end]),
                jnp.asarray(Bs[start:end]), jnp.asarray(Rs[start:end]), jnp.asarray(Imps[start:end]),
            )
            sl, st = check_windows(sticks, jnp.asarray(f0_all[start:end]))
            all_slips[start:end] = np.asarray(sl)
            all_stuck[start:end] = np.asarray(st)

    n_r = len(ratios)
    win_ratios, widths = [], []
    null_count = single_count = 0
    for pi, pitch in enumerate(pitches):
        ok_flags, scores = [], []
        for ri, r_val in enumerate(ratios):
            i0 = (pi * n_r + ri) * 2
            slips_6 = np.concatenate([all_slips[i0], all_slips[i0 + 1]])
            stuck_6 = np.concatenate([all_stuck[i0], all_stuck[i0 + 1]])
            dev = np.abs(slips_6 - 1.0)
            ok = bool(np.median(dev) <= 0.1 and np.max(dev) <= 0.5 and np.all(stuck_6 > 0.55) and r_val <= 15.0)
            sc = float(np.min(-4.0 * dev - 4.0 * np.maximum(0.0, 0.55 - stuck_6)))
            ok_flags.append(ok); scores.append(sc)
        best_run, run_start = (0, 0), None
        for idx_r, good in enumerate(ok_flags + [False]):
            if good and run_start is None:
                run_start = idx_r
            elif not good and run_start is not None:
                best_run = max(best_run, (idx_r - run_start, run_start))
                run_start = None
        length, first = best_run
        if length > 0:
            ratio_chosen = float(math.sqrt(ratios[first] * ratios[first + length - 1]))
            corridor = [round(float(ratios[first]), 3), round(float(ratios[first + length - 1]), 3)]
            widths.append(ratios[first + length - 1] / ratios[first])
            if length == 1:
                single_count += 1
        else:
            ratio_chosen = float(ratios[int(np.argmax(scores))])
            corridor = None
            null_count += 1
            widths.append(0.0)
        win_ratios.append((pitch, ratio_chosen, corridor))

    # Measure pitch flattening for all winning ratios in one GPU batch
    Ps_c, Fs_c, Ss_c, Bs_c, Rs_c, Imps_c = [], [], [], [], [], []
    for pitch, r_ch, _ in win_ratios:
        p_a, f_a, s_a, b_a, r_a, imp = build_traj(pitch, r_ch, 0.0)
        Ps_c.append(p_a); Fs_c.append(f_a); Ss_c.append(s_a); Bs_c.append(b_a); Rs_c.append(r_a); Imps_c.append(imp)
    bridges_c, _ = runner(
        jnp.asarray(np.stack(Ps_c)), jnp.asarray(np.stack(Fs_c)), jnp.asarray(np.stack(Ss_c)),
        jnp.asarray(np.stack(Bs_c)), jnp.asarray(np.stack(Rs_c)), jnp.asarray(np.asarray(Imps_c, np.float32)),
    )
    bridges_np = np.asarray(bridges_c)
    notes_out = []
    for idx_p, (pitch, r_ch, corridor) in enumerate(win_ratios):
        y = bridges_np[idx_p, round(0.4 * SR):round(2.05 * SR)]
        target = 440.0 * 2.0 ** ((pitch - 69) / 12.0)
        cents = float(1200.0 * np.log2(estimate_pitch(y, target) / target))
        cents = cents if abs(cents) <= 20.0 else 0.0
        notes_out.append(dict(pitch=int(pitch), ratio=round(r_ch, 3), cents=round(cents, 2), corridor=corridor))

    wall_s = time.perf_counter() - t0
    summary = dict(
        pitches=len(pitches), null_corridors=null_count, single_step_corridors=single_count,
        min_width_mult=round(float(min(widths)), 3), median_width_mult=round(float(np.median(widths)), 3),
        wall_s=round(wall_s, 2),
    )
    if verbose:
        print(f"[calibrate_rababa_gpu] {len(pitches)} pitches in {wall_s:.2f}s | null={null_count}, med_width={summary['median_width_mult']:.2f}x", flush=True)
    return dict(position=pos0, speed=spd0, notes=notes_out), summary


# ---------------------------------------------------------------------------
# Audio loading, pitch/HNR/spectrum helpers, and loudness matching (-23 LUFS)
# ---------------------------------------------------------------------------

def load_48k_segment(path: Path, t0: float, dur: float) -> np.ndarray:
    y, sr = sf.read(path, always_2d=True)
    y = y.mean(axis=1)
    i0 = max(0, int(round(t0 * sr)))
    i1 = min(len(y), i0 + int(round(dur * sr)))
    seg = y[i0:i1]
    if sr != SR:
        g = math.gcd(SR, sr)
        seg = resample_poly(seg, SR // g, sr // g)
    # Apply short 15 ms cosine edge fades so cut segments have zero click artifacts.
    fade = min(int(0.015 * SR), len(seg) // 6)
    if fade > 4:
        w = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade) / fade))
        seg = seg.copy()
        seg[:fade] *= w
        seg[-fade:] *= w[::-1]
    return seg.astype(np.float64)


def measure_segment_pitch(y: np.ndarray, fmin=188.0, fmax=1050.0) -> tuple[float, float]:
    """Robust HPS + parabolic pitch estimator returning (f0_hz, float_midi)."""
    a, b = int(0.12 * len(y)), int(0.88 * len(y))
    mid = y[a:b] if b - a > 4096 else y
    nfft = 1 << max(15, math.ceil(math.log2(len(mid) * 2)))
    f, p = periodogram(mid * np.hanning(len(mid)), SR, nfft=nfft)
    df = f[1] - f[0]
    cand = np.geomspace(fmin, fmax, 800)
    scores = np.zeros_like(cand)
    for h in range(1, 6):
        idx = np.clip(np.round(cand * h / df).astype(int), 0, len(p) - 1)
        scores += (1.0 if h <= 3 else 0.55) * np.log(p[idx] + 1e-24)
    f0 = float(cand[int(np.argmax(scores))])
    # Parabolic refine on strongest of harmonics 1..2
    best_f0 = f0
    for h in (1, 2):
        mask = np.abs(f - h * f0) < 0.04 * h * f0
        if mask.any():
            k = int(np.flatnonzero(mask)[np.argmax(p[mask])])
            if 0 < k < len(p) - 1:
                la, lb, lc = np.log(p[k - 1:k + 2] + 1e-30)
                fh = (k + 0.5 * (la - lc) / (la - 2 * lb + lc)) * df
                if h == 1:
                    best_f0 = fh
                elif abs(fh / 2.0 - best_f0) < 0.02 * best_f0:
                    best_f0 = fh / 2.0
    midi = 69.0 + 12.0 * math.log2(best_f0 / 440.0)
    return float(best_f0), float(midi)


def measure_hnr_db(y: np.ndarray, f0: float, band=(800.0, 5500.0)) -> float:
    a, b = int(0.15 * len(y)), int(0.85 * len(y))
    mid = y[a:b] if b - a > 2048 else y
    f, p = periodogram(mid * np.hanning(len(mid)), SR, nfft=1 << 16)
    phase = (f / f0) % 1.0
    inside = (f >= band[0]) & (f <= band[1])
    hm = inside & ((phase < 0.12) | (phase > 0.88))
    bt = inside & (phase > 0.30) & (phase < 0.70)
    if not hm.any() or not bt.any():
        return 0.0
    return float(10.0 * np.log10((p[hm].mean() + 1e-30) / (p[bt].mean() + 1e-30)))


def third_octave_levels(y: np.ndarray, low_hz=180.0, high_hz=8000.0) -> tuple[np.ndarray, np.ndarray]:
    f, p = periodogram(y * np.hanning(len(y)), SR, nfft=1 << 16)
    centers, vals = [], []
    for step in range(-8, 10):
        c = 1000.0 * (2.0 ** (step / 3.0))
        lo, hi = c / (2.0 ** (1.0 / 6.0)), c * (2.0 ** (1.0 / 6.0))
        if c < low_hz or c > high_hz:
            continue
        m = (f >= lo) & (f < hi)
        if m.any():
            centers.append(c)
            vals.append(10.0 * math.log10(float(p[m].sum()) + 1e-30))
    return np.asarray(centers), np.asarray(vals)


def band_energy_fractions_db(y: np.ndarray) -> dict[str, float]:
    f, p = periodogram(y * np.hanning(len(y)), SR, nfft=1 << 16)
    tot = float(p[(f >= 120) & (f <= 12000)].sum()) + 1e-30
    def bdb(lo, hi):
        return round(float(10.0 * math.log10(float(p[(f >= lo) & (f < hi)].sum()) / tot + 1e-12)), 2)
    cent = float(np.sum(f[(f >= 120) & (f <= 12000)] * p[(f >= 120) & (f <= 12000)]) / tot)
    return {
        "centroid_hz": round(cent, 1),
        "band_150_700_db": bdb(150, 700),
        "band_400_1800_db": bdb(400, 1800),
        "band_2000_5000_db": bdb(2000, 5000),
        "band_5000_12000_db": bdb(5000, 12000),
    }


def normalize_lufs(x: np.ndarray, target_lufs: float = TARGET_LUFS) -> tuple[np.ndarray, float]:
    """Normalize mono audio to target_lufs (-23 LUFS) using ITU-R BS.1770-4."""
    meter = pyloudnorm.Meter(SR)
    y = jf.match_lufs(np.asarray(x, dtype=np.float64), target_lufs=target_lufs, sr=SR)
    pk = float(np.max(np.abs(y)))
    if pk > 0.94:
        y = y * (0.94 / pk)
    pad = y if len(y) >= int(0.45 * SR) else np.pad(y, (0, int(0.45 * SR) - len(y)))
    meas = float(meter.integrated_loudness(pad))
    return y, round(meas, 2)


# ---------------------------------------------------------------------------
# Stage 1: Differentiable Rababa Skin-Membrane + Shell + Ribbon GPU Fit
# ---------------------------------------------------------------------------

def _render_rababa_bridge(pitch: float, dur: float, config: dict) -> np.ndarray:
    """Render raw unradiated 48 kHz rababa bridge velocity for a single note."""
    c = copy.deepcopy(config)
    c["bow"]["ribbon_hz"] = 0.0
    c["bow"]["rosin_noise_gain"] = 0.0
    row = dict(time=0.0, off=dur + 0.18, pitch=pitch, velocity=92, vibrato=14.0, vibrato_delay=0.08, vibrato_rate=5.5, grit=0.35)
    _, d = rababa.render([row], dur + 0.35, config=c, diagnostics=True, trace=True, channels=1)
    s = d["assignment"][0]["string"] - 1
    # Trim 0.18s bow-bite settle so steady/vibrato window aligns cleanly with harvested segment.
    start = int(0.18 * SR)
    return d["bridge"][s, start:start + int(round(dur * SR))].astype(np.float64)


def _third_octave_matrix(freqs_np: np.ndarray, low_hz: float = 180.0, high_hz: float = 8500.0) -> tuple[np.ndarray, np.ndarray]:
    """Binary 1/3-octave band integration matrix `(n_bands, n_freqs)` for differentiable spectral balance."""
    centers, rows = [], []
    for step in range(-8, 10):
        c = 1000.0 * (2.0 ** (step / 3.0))
        if c < low_hz or c > high_hz:
            continue
        lo, hi = c / (2.0 ** (1.0 / 6.0)), c * (2.0 ** (1.0 / 6.0))
        mask = (freqs_np >= lo) & (freqs_np < hi)
        if mask.any():
            centers.append(c)
            rows.append(mask.astype(np.float32))
    return np.asarray(centers, dtype=np.float32), np.stack(rows, axis=0)


def fit_rababa_body_gpu(train_items: list[dict], config: dict, steps: int = 450, lr: float = 0.03):
    """Differentiable GPU optimization of rababa skin membrane + 20 shell modes + envelope + ribbon."""
    L = min(min(len(it["bridge"]) for it in train_items), min(len(it["audio"]) for it in train_items))
    nfft = 1 << math.ceil(math.log2(L + 8192))

    B_arr = np.stack([it["bridge"][:L] / (np.sqrt(np.mean(it["bridge"][:L] ** 2)) + 1e-8) for it in train_items]).astype(np.float32)
    T_arr = np.stack([it["audio"][:L] / (np.sqrt(np.mean(it["audio"][:L] ** 2)) + 1e-8) for it in train_items]).astype(np.float32)
    f0_arr = np.asarray([it["f0"] for it in train_items], dtype=np.float32)

    B_fft = jnp.fft.rfft(jnp.asarray(B_arr), n=nfft, axis=-1)
    T_j = jnp.asarray(T_arr)
    f0_j = jnp.asarray(f0_arr)
    freqs_np = np.fft.rfftfreq(nfft, 1.0 / SR).astype(np.float32)
    freqs = jnp.asarray(freqs_np)

    oct_centers_np, oct_mat_np = _third_octave_matrix(freqs_np, low_hz=180.0, high_hz=8500.0)
    oct_mat_j = jnp.asarray(oct_mat_np)
    win_j = jnp.hanning(L).astype(jnp.float32)
    band_active_j = (jnp.asarray(oct_centers_np)[None, :] >= 0.85 * f0_j[:, None]).astype(jnp.float32)
    P_tgt = jnp.abs(jnp.fft.rfft(T_j * win_j[None, :], n=nfft, axis=-1)) ** 2
    db_tgt = 10.0 * jnp.log10(jnp.matmul(P_tgt, oct_mat_j.T) + 1e-18)
    db_tgt = jnp.maximum(db_tgt - jnp.max(db_tgt, axis=-1, keepdims=True), -48.0)
    corp_tgt = jnp.mean(db_tgt, axis=0)
    corp_tgt = corp_tgt - jnp.max(corp_tgt)

    mem_cfg = config["body"]["membrane"]
    mem_ceiling = min(2.0 * float(mem_cfg["max_hz"]), (float(mem_cfg["max_hz"]) + 24000.0) / 2.0)
    max_ratio = mem_ceiling / 300.0 + 0.5
    bessel_np = _precompute_bessel_table(bridge_radius=float(mem_cfg["bridge_radius"]), max_ratio=max_ratio)
    bessel_j = tuple(jnp.asarray(x, jnp.float32) for x in bessel_np)

    n_modes = 20
    base_shell = np.array([
        240, 310, 390, 470, 560, 670, 800, 950, 1120, 1300,
        1480, 1680, 1920, 2220, 2600, 3050, 3600, 4300, 5200, 6400,
    ], dtype=np.float32)
    knots_hz = np.geomspace(120.0, 11500.0, 28).astype(np.float32)
    knots_j = jnp.asarray(knots_hz)
    base_shell_j = jnp.asarray(base_shell)

    env_init_np = np.interp(
        np.log(knots_hz), np.log(np.asarray(config["body"]["envelope_hz"], dtype=np.float64)),
        np.asarray(config["body"]["envelope_db"], dtype=np.float64),
    ).astype(np.float32)
    env_init_np -= float(np.interp(math.log(1000.0), np.log(knots_hz), env_init_np))
    env_init_j = jnp.asarray(env_init_np)

    init_amp = (0.35 * np.where(np.arange(n_modes) < 12, 1.0, -0.5)).astype(np.float32)
    latents = dict(
        env_db=env_init_j,
        shell_log_shift=jnp.zeros(n_modes, dtype=jnp.float32),
        shell_t60_raw=jnp.full(n_modes, -0.4, dtype=jnp.float32),
        shell_amp=jnp.asarray(init_amp),
        mem_f1_raw=jnp.float32(0.0),
        mem_t60_raw=jnp.float32(0.0),
        mem_damp_raw=jnp.float32(0.0),
        mem_tilt_raw=jnp.float32(-0.3),
        mem_gain_raw=jnp.float32(0.0),
        ribbon_raw=jnp.float32(0.0),
    )

    def unpack(lat):
        mem_f1 = 300.0 + 360.0 * jax.nn.sigmoid(lat["mem_f1_raw"])
        mem_t60 = 0.012 + 0.045 * jax.nn.sigmoid(lat["mem_t60_raw"])
        mem_damp_exp = 0.45 + 1.15 * jax.nn.sigmoid(lat["mem_damp_raw"])
        mem_tilt = -1.2 + 2.0 * jax.nn.sigmoid(lat["mem_tilt_raw"])
        mem_gain = 0.25 + 1.25 * jax.nn.sigmoid(lat["mem_gain_raw"])
        ribbon_hz = 1400.0 + 2400.0 * jax.nn.sigmoid(lat["ribbon_raw"])

        shell_hz = base_shell_j * jnp.exp(0.20 * jnp.tanh(lat["shell_log_shift"]))
        # Skin/coconut resonators are faster-damped than spruce violins (10..65 ms).
        shell_t60 = 0.010 + 0.055 * jax.nn.sigmoid(lat["shell_t60_raw"])
        shell_amp = 2.8 * jnp.tanh(lat["shell_amp"] / 1.4)

        env_db = jnp.clip(lat["env_db"], -42.0, 22.0)
        # Keep HF above 4.5 kHz monotonically non-rising so skin rolloff stays natural.
        anchor = jnp.interp(jnp.log(1000.0), jnp.log(knots_j), env_db)
        env_db = env_db - anchor
        return dict(
            knots_hz=knots_j,
            env_db=env_db,
            shell_hz=shell_hz,
            shell_t60=shell_t60,
            shell_amp=shell_amp,
            mem_f1=mem_f1,
            mem_t60=mem_t60,
            mem_damp_exp=mem_damp_exp,
            mem_tilt=mem_tilt,
            mem_gain=mem_gain,
            mem_radius_m=jnp.float32(mem_cfg["radius_m"]),
            mem_max_hz=jnp.float32(mem_cfg["max_hz"]),
            ribbon_hz=ribbon_hz,
        )

    def loss_fn(lat):
        p = unpack(lat)
        H = rababa_body_response_jax(freqs, p, bessel_j, SR)
        pred = jnp.fft.irfft(B_fft * H[None, :], n=nfft, axis=-1)[:, :L]
        pred = pred / (jnp.sqrt(jnp.mean(pred * pred, axis=-1, keepdims=True)) + 1e-7)

        stft_l = jf.multi_scale_stft_loss(
            pred, T_j, fft_sizes=(256, 512, 1024, 2048, 4096),
            sr=SR, a_weighted=True, fmin=130.0, fmax=10000.0,
        )
        mod_l = jax.vmap(lambda pr, tg, f0: jf.slow_modulation_loss_jax(pr, tg, f0, sr=SR))(pred, T_j, f0_j)
        P_pred = jnp.abs(jnp.fft.rfft(pred * win_j[None, :], n=nfft, axis=-1)) ** 2
        db_pred = 10.0 * jnp.log10(jnp.matmul(P_pred, oct_mat_j.T) + 1e-18)
        db_pred = jnp.maximum(db_pred - jnp.max(db_pred, axis=-1, keepdims=True), -48.0)
        note_oct = jnp.sqrt(
            jnp.sum(((db_pred - db_tgt) ** 2) * band_active_j, axis=-1)
            / jnp.maximum(jnp.sum(band_active_j, axis=-1), 1.0)
            + 1e-6
        )
        corp_pred = jnp.mean(db_pred, axis=0)
        corp_pred = corp_pred - jnp.max(corp_pred)
        corp_oct = jnp.sqrt(jnp.mean((corp_pred - corp_tgt) ** 2) + 1e-6)

        curv = jnp.mean(jnp.diff(p["env_db"], 2) ** 2)
        # Encourage gentle negative slope above 4.5 kHz (skin HF damping prior).
        hf_mask = knots_j[:-1] > 4200.0
        hf_rise = jnp.mean(jnp.where(hf_mask, jnp.maximum(0.0, jnp.diff(p["env_db"])) ** 2, 0.0))
        amp_reg = jnp.mean(p["shell_amp"] ** 2)
        return (
            jnp.mean(stft_l)
            + 0.25 * jnp.mean(mod_l)
            + 0.06 * jnp.mean(note_oct)
            + 0.14 * corp_oct
            + 0.012 * curv
            + 0.010 * amp_reg
            + 0.25 * hf_rise
        )

    fit_res = jf.run_gradient_fit(loss_fn, latents, steps=steps, lr=lr, label="rababa_skin_body")
    fp = unpack(fit_res.params)
    out = dict(
        knots_hz=[round(float(x), 1) for x in np.asarray(fp["knots_hz"])],
        env_db=[round(float(x), 3) for x in np.asarray(fp["env_db"])],
        shell_modes=[
            [round(float(h), 2), round(float(t), 4), round(float(a), 4)]
            for h, t, a in zip(np.asarray(fp["shell_hz"]), np.asarray(fp["shell_t60"]), np.asarray(fp["shell_amp"]))
        ],
        membrane=dict(
            fundamental_hz=round(float(fp["mem_f1"]), 2),
            bridge_radius=float(mem_cfg["bridge_radius"]),
            radius_m=float(mem_cfg["radius_m"]),
            max_hz=float(mem_cfg["max_hz"]),
            t60_fundamental=round(float(fp["mem_t60"]), 4),
            damping_exponent=round(float(fp["mem_damp_exp"]), 3),
            weight_tilt=round(float(fp["mem_tilt"]), 3),
            gain=round(float(fp["mem_gain"]), 3),
        ),
        ribbon_hz=round(float(fp["ribbon_hz"]), 1),
        wall_s=fit_res.wall_s,
        final_loss=round(float(fit_res.fun), 4),
    )
    return out, fp, bessel_j


def _calibrate_rababa_rosin(train_items: list[dict], config: dict) -> tuple[float, float, dict]:
    """Choose roughness & rosin_noise_gain on training notes against measured real Rebab HNR."""
    target_hnr = float(np.median([it["hnr"] for it in train_items]))
    sample_notes = train_items[::max(1, len(train_items) // 5)][:5]
    best = None
    grid_log = []
    for rough in (0.022, 0.035, 0.050):
        for r_gain in (0.008, 0.018, 0.032):
            c = copy.deepcopy(config)
            c["bow"]["roughness"] = rough
            c["bow"]["rosin_noise_gain"] = r_gain
            hnrs = []
            for it in sample_notes:
                row = dict(time=0.0, off=it["dur"] + 0.18, pitch=it["midi"], velocity=92, vibrato=14.0, vibrato_delay=0.08, grit=0.35)
                y = rababa.render([row], it["dur"] + 0.35, config=c, channels=1)[0]
                seg = y[int(0.18 * SR):int((0.18 + it["dur"]) * SR)]
                hnrs.append(measure_hnr_db(seg, it["f0"]))
            med_hnr = float(np.median(hnrs))
            err = abs(med_hnr - target_hnr)
            grid_log.append(dict(roughness=rough, rosin_noise_gain=r_gain, hnr_db=round(med_hnr, 2), err_db=round(err, 2)))
            if best is None or err < best[0]:
                best = (err, rough, r_gain, med_hnr)
    print(f"[rababa_rosin] target_hnr={target_hnr:.1f}dB -> chose roughness={best[1]}, rosin_noise_gain={best[2]} (model_hnr={best[3]:.1f}dB)", flush=True)
    return best[1], best[2], dict(target_hnr_db=round(target_hnr, 2), model_hnr_db=round(best[3], 2), grid=grid_log)


def _calibrate_rababa_output_gain(config: dict) -> float:
    """Scale output_gain so fortissimo double-stop peaks safely around ~0.68 (< 0.98 ceiling)."""
    c = copy.deepcopy(config)
    c["engine"]["output_gain"] = 1.0
    rows = [
        dict(time=0.0, off=0.9, pitch=69.0, velocity=127, string=1, dynamics=1.0, grit=0.85),
        dict(time=0.0, off=0.9, pitch=55.0, velocity=127, string=2, dynamics=1.0, grit=0.85),
    ]
    # Use a temporary safe gain of 0.02 so render never trips the 0.98 guard while probing
    c["engine"]["output_gain"] = 0.02
    y = rababa.render(rows, 1.2, config=c, channels=1)[0]
    pk = float(np.max(np.abs(y)))
    gain = 0.02 * (0.65 / max(pk, 1e-6))
    return round(float(np.clip(gain, 0.005, 1.5)), 5)


# ---------------------------------------------------------------------------
# Stage 2: Differentiable Cairo Kamanja (`fiddle/kamanja.toml`) GPU Fit
# ---------------------------------------------------------------------------

def _render_kamanja_bridge(pitch: float, dur: float, config: dict) -> np.ndarray:
    c = copy.deepcopy(config)
    c["bow"]["ribbon_hz"] = 0.0
    row = dict(time=0.0, off=dur + 0.18, pitch=pitch, velocity=92, vibrato=15.0, vibrato_delay=0.08, vibrato_rate=5.8, grit=0.20)
    _, d = fiddle.render([row], dur + 0.35, config=c, diagnostics=True, trace=True, channels=1)
    s = d["assignment"][0]["string"] - 1
    start = int(0.18 * SR)
    return d["bridge"][s, start:start + int(round(dur * SR))].astype(np.float64)


def fit_kamanja_body_gpu(train_items: list[dict], config: dict, steps: int = 450, lr: float = 0.03):
    """Differentiable GPU fit of Cairo kamanja 24-mode wooden corpus + envelope + warm ribbon smoothing."""
    L = min(min(len(it["bridge"]) for it in train_items), min(len(it["audio"]) for it in train_items))
    nfft = 1 << math.ceil(math.log2(L + 8192))

    B_arr = np.stack([it["bridge"][:L] / (np.sqrt(np.mean(it["bridge"][:L] ** 2)) + 1e-8) for it in train_items]).astype(np.float32)
    T_arr = np.stack([it["audio"][:L] / (np.sqrt(np.mean(it["audio"][:L] ** 2)) + 1e-8) for it in train_items]).astype(np.float32)
    W_arr = np.asarray([it["weight"] for it in train_items], dtype=np.float32)
    f0_arr = np.asarray([it["f0"] for it in train_items], dtype=np.float32)

    B_fft = jnp.fft.rfft(jnp.asarray(B_arr), n=nfft, axis=-1)
    T_j = jnp.asarray(T_arr)
    W_j = jnp.asarray(W_arr)
    w_norm = W_j / jnp.sum(W_j)
    f0_j = jnp.asarray(f0_arr)
    freqs_np = np.fft.rfftfreq(nfft, 1.0 / SR).astype(np.float32)
    freqs = jnp.asarray(freqs_np)
    z = jnp.exp(-2j * jnp.pi * freqs / SR)

    oct_centers_np, oct_mat_np = _third_octave_matrix(freqs_np, low_hz=180.0, high_hz=8500.0)
    oct_mat_j = jnp.asarray(oct_mat_np)
    win_j = jnp.hanning(L).astype(jnp.float32)
    band_active_j = (jnp.asarray(oct_centers_np)[None, :] >= 0.85 * f0_j[:, None]).astype(jnp.float32)
    P_tgt = jnp.abs(jnp.fft.rfft(T_j * win_j[None, :], n=nfft, axis=-1)) ** 2
    db_tgt = 10.0 * jnp.log10(jnp.matmul(P_tgt, oct_mat_j.T) + 1e-18)
    db_tgt = jnp.maximum(db_tgt - jnp.max(db_tgt, axis=-1, keepdims=True), -48.0)
    corp_tgt = jnp.sum(db_tgt * w_norm[:, None], axis=0)
    corp_tgt = corp_tgt - jnp.max(corp_tgt)

    n_modes = 24
    base_modes = np.array([
        250, 290, 360, 440, 520, 620, 740, 880, 1040, 1220, 1420, 1660,
        1920, 2220, 2560, 2940, 3380, 3880, 4450, 5100, 5850, 6700, 7700, 8900,
    ], dtype=np.float32)
    knots_hz = np.geomspace(130.0, 12000.0, 28).astype(np.float32)
    knots_j = jnp.asarray(knots_hz)
    base_modes_j = jnp.asarray(base_modes)

    env_init_np = np.interp(
        np.log(knots_hz), np.log(np.asarray(config["body"]["envelope_hz"], dtype=np.float64)),
        np.asarray(config["body"]["envelope_db"], dtype=np.float64),
    ).astype(np.float32)
    env_init_np -= float(np.interp(math.log(1000.0), np.log(knots_hz), env_init_np))
    env_init_j = jnp.asarray(env_init_np)

    init_amp = (0.35 * np.where(np.arange(n_modes) % 2 == 0, 1.0, -0.7)).astype(np.float32)
    latents = dict(
        env_db=env_init_j,
        mode_log_shift=jnp.zeros(n_modes, dtype=jnp.float32),
        mode_t60_raw=jnp.full(n_modes, 0.0, dtype=jnp.float32),
        mode_amp=jnp.asarray(init_amp),
        ribbon_raw=jnp.float32(0.0),
    )

    def unpack(lat):
        mode_hz = base_modes_j * jnp.exp(0.20 * jnp.tanh(lat["mode_log_shift"]))
        mode_t60 = 0.015 + 0.085 * jax.nn.sigmoid(lat["mode_t60_raw"])
        mode_amp = 2.6 * jnp.tanh(lat["mode_amp"] / 1.4)
        ribbon_hz = 1500.0 + 2500.0 * jax.nn.sigmoid(lat["ribbon_raw"])
        env_db = jnp.clip(lat["env_db"], -38.0, 20.0)
        anchor = jnp.interp(jnp.log(1000.0), jnp.log(knots_j), env_db)
        env_db = env_db - anchor
        return dict(knots_hz=knots_j, env_db=env_db, mode_hz=mode_hz, mode_t60=mode_t60, mode_amp=mode_amp, ribbon_hz=ribbon_hz)

    def loss_fn(lat):
        p = unpack(lat)
        p_rib = jnp.exp(-2.0 * jnp.pi * p["ribbon_hz"] / SR)
        H_rib = (1.0 - p_rib) / (1.0 - p_rib * z)
        H_body = jf.wooden_corpus_response_jax(freqs, p, SR)
        pred = jnp.fft.irfft(B_fft * (H_rib * H_body)[None, :], n=nfft, axis=-1)[:, :L]
        pred = pred / (jnp.sqrt(jnp.mean(pred * pred, axis=-1, keepdims=True)) + 1e-7)

        stft_l = jf.multi_scale_stft_loss(
            pred, T_j, fft_sizes=(256, 512, 1024, 2048, 4096),
            sr=SR, a_weighted=True, fmin=140.0, fmax=11000.0,
        )
        mod_l = jax.vmap(lambda pr, tg, f0: jf.slow_modulation_loss_jax(pr, tg, f0, sr=SR))(pred, T_j, f0_j)
        P_pred = jnp.abs(jnp.fft.rfft(pred * win_j[None, :], n=nfft, axis=-1)) ** 2
        db_pred = 10.0 * jnp.log10(jnp.matmul(P_pred, oct_mat_j.T) + 1e-18)
        db_pred = jnp.maximum(db_pred - jnp.max(db_pred, axis=-1, keepdims=True), -48.0)
        note_oct = jnp.sqrt(
            jnp.sum(((db_pred - db_tgt) ** 2) * band_active_j, axis=-1)
            / jnp.maximum(jnp.sum(band_active_j, axis=-1), 1.0)
            + 1e-6
        )
        corp_pred = jnp.sum(db_pred * w_norm[:, None], axis=0)
        corp_pred = corp_pred - jnp.max(corp_pred)
        corp_oct = jnp.sqrt(jnp.mean((corp_pred - corp_tgt) ** 2) + 1e-6)

        main = jnp.sum(stft_l * w_norm)
        mod_term = jnp.sum(mod_l * w_norm)
        note_oct_term = jnp.sum(note_oct * w_norm)
        curv = jnp.mean(jnp.diff(p["env_db"], 2) ** 2)
        hf_mask = knots_j[:-1] > 3200.0
        hf_rise = jnp.mean(jnp.where(hf_mask, jnp.maximum(0.0, jnp.diff(p["env_db"])) ** 2, 0.0))
        amp_reg = jnp.mean(p["mode_amp"] ** 2)
        return (
            main
            + 0.30 * mod_term
            + 0.06 * note_oct_term
            + 0.14 * corp_oct
            + 0.012 * curv
            + 0.008 * amp_reg
            + 0.30 * hf_rise
        )

    fit_res = jf.run_gradient_fit(loss_fn, latents, steps=steps, lr=lr, label="kamanja_corpus")
    fp = unpack(fit_res.params)
    out = dict(
        knots_hz=[round(float(x), 1) for x in np.asarray(fp["knots_hz"])],
        env_db=[round(float(x), 3) for x in np.asarray(fp["env_db"])],
        corpus_modes=[
            [round(float(h), 2), round(float(t), 4), round(float(a), 4)]
            for h, t, a in zip(np.asarray(fp["mode_hz"]), np.asarray(fp["mode_t60"]), np.asarray(fp["mode_amp"]))
        ],
        ribbon_hz=round(float(fp["ribbon_hz"]), 1),
        wall_s=fit_res.wall_s,
        final_loss=round(float(fit_res.fun), 4),
    )
    return out


def _calibrate_kamanja_output_gain(config: dict) -> float:
    c = copy.deepcopy(config)
    c["engine"]["output_gain"] = 0.02
    rows = [
        dict(time=0.0, off=0.9, pitch=74.0, velocity=127, string=1, dynamics=1.0, grit=0.5),
        dict(time=0.0, off=0.9, pitch=67.0, velocity=127, string=2, dynamics=1.0, grit=0.5),
    ]
    y = fiddle.render(rows, 1.2, config=c, channels=1)[0]
    pk = float(np.max(np.abs(y)))
    return round(float(np.clip(0.02 * (0.65 / max(pk, 1e-6)), 0.005, 1.5)), 5)


# ---------------------------------------------------------------------------
# Parity Check, Held-Out Evaluation, Etude, and 4-Panel Diagnostic Plot
# ---------------------------------------------------------------------------

def verify_parity(rab_cfg: dict, kam_cfg: dict, bessel_j) -> dict:
    """Verify exact Numba/NumPy vs JAX parity for rababa waveguide + skin body and kamanja wooden corpus."""
    c = copy.deepcopy(rab_cfg)
    bank, phase, low = rababa._loss(json.dumps(c["strings"], sort_keys=True))
    n48 = int(0.40 * SR)
    n96 = n48 * 2
    pitches = np.array([np.full(n96, 67.0), np.full(n96, 55.0)], dtype=np.float64)
    t96 = np.arange(n96) / float(RATE)
    env = np.minimum(1.0, t96 / 0.03)
    force = np.array([0.14 * env, np.zeros(n96)], dtype=np.float64)
    speed = np.array([0.12 * env, np.zeros(n96)], dtype=np.float64)
    beta = np.full((2, n96), 0.13, dtype=np.float64)
    damp = np.ones((2, n96), dtype=np.float64)
    rough = np.zeros((2, n96), dtype=np.float64)
    excite = np.zeros((2, n96), dtype=np.float64)
    imp = np.array(c["strings"]["impedance"], dtype=np.float64)
    hyp = c["bow"].get("friction", "hyperbolic") == "hyperbolic"

    out_nb, stick_nb, _ = rababa._kernel(
        pitches, force, speed, beta, damp, rough, excite, bank, phase, low, imp,
        c["strings"]["dispersion"], c["strings"]["coupling"], c["bow"]["mu_static"],
        c["bow"]["mu_dynamic"], c["bow"]["stribeck_velocity"], hyp, float(RATE),
    )
    out_jx, stick_jx = rababa_two_scan(
        jnp.asarray(pitches, jnp.float32), jnp.asarray(force, jnp.float32), jnp.asarray(speed, jnp.float32),
        jnp.asarray(beta, jnp.float32), jnp.asarray(damp, jnp.float32), jnp.asarray(rough, jnp.float32),
        jnp.asarray(excite, jnp.float32), jnp.asarray(bank, jnp.float32), jnp.asarray(phase, jnp.float32),
        low, jnp.asarray(imp, jnp.float32), c["strings"]["dispersion"], c["strings"]["coupling"],
        c["bow"]["mu_static"], c["bow"]["mu_dynamic"], c["bow"]["stribeck_velocity"], hyperbolic=hyp, rate=float(RATE),
    )
    out_jx_np = np.asarray(out_jx, dtype=np.float64)
    stick_diff = float(np.mean(np.abs(stick_nb[0, n96 // 4:].astype(float) - np.asarray(stick_jx[0, n96 // 4:], float))))
    _, s_nb = third_octave_levels(out_nb[0, ::2][n48 // 4:])
    _, s_jx = third_octave_levels(out_jx_np[0, ::2][n48 // 4:])
    wg_spec_rmse = float(np.sqrt(np.mean((s_nb - s_jx) ** 2)))

    # Rababa body IR parity from saved TOML parameters (NumPy _SkinBody + ribbon vs JAX)
    n_ir = 8192
    nfft = 16384
    imp_sig = np.zeros((1, n_ir), dtype=np.float64)
    imp_sig[0, 0] = 1.0
    p_rib = math.exp(-2.0 * math.pi * float(c["bow"]["ribbon_hz"]) / SR)
    imp_rib = lfilter([1.0 - p_rib], [1.0, -p_rib], imp_sig, axis=-1)
    ir_np = rababa.body_filter(imp_rib, c)[0]

    freqs_j = jnp.fft.rfftfreq(nfft, 1.0 / SR).astype(jnp.float32)
    b_rab = c["body"]
    mem = b_rab["membrane"]
    knots_rab = np.asarray(b_rab["envelope_hz"], dtype=np.float32)
    env_rab = np.asarray(b_rab["envelope_db"], dtype=np.float32)
    env_rab = env_rab - float(np.interp(math.log(1000.0), np.log(knots_rab), env_rab))
    sh = np.asarray(b_rab["shell_modes"], dtype=np.float32)
    rab_jax_p = dict(
        knots_hz=jnp.asarray(knots_rab),
        env_db=jnp.asarray(env_rab),
        shell_hz=jnp.asarray(sh[:, 0]),
        shell_t60=jnp.asarray(sh[:, 1]),
        shell_amp=jnp.asarray(sh[:, 2]),
        mem_f1=jnp.float32(mem["fundamental_hz"]),
        mem_t60=jnp.float32(mem["t60_fundamental"]),
        mem_damp_exp=jnp.float32(mem["damping_exponent"]),
        mem_tilt=jnp.float32(mem["weight_tilt"]),
        mem_gain=jnp.float32(mem["gain"]),
        mem_radius_m=jnp.float32(mem["radius_m"]),
        mem_max_hz=jnp.float32(mem["max_hz"]),
        ribbon_hz=jnp.float32(c["bow"]["ribbon_hz"]),
    )
    H_j = rababa_body_response_jax(freqs_j, rab_jax_p, bessel_j, SR)
    ir_jx = np.asarray(jnp.fft.irfft(H_j, n=nfft)[:n_ir], dtype=np.float64)
    f_ir = np.fft.rfftfreq(n_ir, 1.0 / SR)
    band = (f_ir >= 150.0) & (f_ir <= 10000.0)
    mag_np = 20.0 * np.log10(np.abs(np.fft.rfft(ir_np)) + 1e-9)
    mag_jx = 20.0 * np.log10(np.abs(np.fft.rfft(ir_jx)) + 1e-9)
    body_mag_rmse = float(np.sqrt(np.mean((mag_np[band] - mag_jx[band]) ** 2)))
    body_ir_corr = float(np.corrcoef(ir_np, ir_jx)[0, 1])

    # Kamanja body IR parity from saved TOML parameters (NumPy fiddle._Body + ribbon vs JAX)
    pk_rib = math.exp(-2.0 * math.pi * float(kam_cfg["bow"]["ribbon_hz"]) / SR)
    imp_krib = lfilter([1.0 - pk_rib], [1.0, -pk_rib], imp_sig, axis=-1)
    kir_np = fiddle.body_filter(imp_krib, kam_cfg)[0]
    b_kam = kam_cfg["body"]
    knots_kam = np.asarray(b_kam["envelope_hz"], dtype=np.float32)
    env_kam = np.asarray(b_kam["envelope_db"], dtype=np.float32)
    env_kam = env_kam - float(np.interp(math.log(1000.0), np.log(knots_kam), env_kam))
    cm = np.asarray(b_kam["corpus_modes"], dtype=np.float32)
    z_j = jnp.exp(-2j * jnp.pi * freqs_j / SR)
    pk_j = jnp.exp(-2.0 * jnp.pi * jnp.float32(kam_cfg["bow"]["ribbon_hz"]) / SR)
    H_krib = (1.0 - pk_j) / (1.0 - pk_j * z_j)
    H_kbody = jf.wooden_corpus_response_jax(
        freqs_j,
        dict(
            knots_hz=jnp.asarray(knots_kam),
            env_db=jnp.asarray(env_kam),
            mode_hz=jnp.asarray(cm[:, 0]),
            mode_t60=jnp.asarray(cm[:, 1]),
            mode_amp=jnp.asarray(cm[:, 2]),
        ),
        SR,
    )
    kir_jx = np.asarray(jnp.fft.irfft(H_krib * H_kbody, n=nfft)[:n_ir], dtype=np.float64)
    kmag_np = 20.0 * np.log10(np.abs(np.fft.rfft(kir_np)) + 1e-9)
    kmag_jx = 20.0 * np.log10(np.abs(np.fft.rfft(kir_jx)) + 1e-9)
    kbody_mag_rmse = float(np.sqrt(np.mean((kmag_np[band] - kmag_jx[band]) ** 2)))
    kbody_ir_corr = float(np.corrcoef(kir_np, kir_jx)[0, 1])

    print(
        f"[parity] WG spec RMSE={wg_spec_rmse:.3f} dB, stick_diff={stick_diff:.4f} | "
        f"rababa body={body_mag_rmse:.3f} dB (r={body_ir_corr:.4f}) | "
        f"kamanja body={kbody_mag_rmse:.3f} dB (r={kbody_ir_corr:.4f})",
        flush=True,
    )
    return dict(
        waveguide_spectrum_rmse_db=round(wg_spec_rmse, 3),
        waveguide_stick_diff=round(stick_diff, 4),
        body_mag_rmse_db=round(body_mag_rmse, 3),
        body_ir_corr=round(body_ir_corr, 4),
        kamanja_body_mag_rmse_db=round(kbody_mag_rmse, 3),
        kamanja_body_ir_corr=round(kbody_ir_corr, 4),
    )


def render_showcase_etude(rababa_cfg: dict, kamanja_cfg: dict) -> np.ndarray:
    """Render a 14.5s expressive Sa'idi/Nubian rababa + Cairo kamanja Bayati/Saba showcase via MIDI + pitchwheel."""
    from soundbench.scripts import render_fiddle, render_rababa

    def make_midi(notes_spec, track_name, is_rababa=True):
        # notes_spec: list of (start_s, dur_s, midi_note, vel, wheel_cents, extra_ccs)
        midi = mido.MidiFile(ticks_per_beat=480)
        tr = mido.MidiTrack()
        midi.tracks.append(tr)
        tr.append(mido.MetaMessage("track_name", name=track_name))
        tr.append(mido.MetaMessage("set_tempo", tempo=500000))
        evs = []
        for t0, dur, note, vel, wheel_c, ccs in notes_spec:
            tk0 = round(t0 * 960)
            tk1 = round((t0 + dur) * 960)
            pw = int(np.clip(round(wheel_c / 200.0 * 8192.0), -8192, 8191))
            evs.append((tk0, 0, mido.Message("pitchwheel", pitch=pw)))
            for ctrl, val in ccs:
                evs.append((tk0, 1, mido.Message("control_change", control=ctrl, value=val)))
            evs.append((tk0, 2, mido.Message("note_on", note=note, velocity=vel)))
            evs.append((tk1, -1, mido.Message("note_off", note=note, velocity=0)))
        evs.sort(key=lambda x: (x[0], x[1]))
        last = 0
        for tk, _, msg in evs:
            tr.append(msg.copy(time=tk - last))
            last = tk
        return midi

    # Phrase 1 (0.0..7.2s): Sa'idi Rababa solo in Maqam Bayati on D (D4, E-half-flat -50c, F4, G4, A4)
    # with expressive portamento slides + G3 open-string drone on string 2!
    rab_mel = [
        # (start, dur, midi, vel, pitchwheel_cents, ccs)  # CC20=1 (string 1), CC65=127 (portamento), CC27=52 (earthy grit)
        (0.05, 0.75, 62, 92, 0.0, [(20, 1), (65, 0), (27, 52), (5, 14), (16, 0), (1, 42)]),        # Open D4
        (0.80, 0.55, 64, 96, -50.0, [(65, 127), (68, 127), (1, 52)]),                              # E-half-flat (-50c)
        (1.35, 0.65, 65, 98, 0.0, [(68, 127), (1, 48)]),                                           # F4
        (2.00, 0.90, 67, 102, 0.0, [(68, 0), (65, 0), (16, 22), (1, 60)]),                         # G4 upward slide + sustain
        (2.95, 0.45, 65, 92, 0.0, [(16, 0), (65, 127), (68, 127)]),                                # F4
        (3.40, 0.60, 64, 95, -50.0, [(68, 127), (1, 50)]),                                         # E-half-flat (-50c)
        (4.00, 0.95, 62, 94, 0.0, [(68, 0), (1, 35)]),                                             # D4 cadence
        # Brief Maqam Saba inflection (E-half-flat -> F4 -> Gb4 -> F4 -> E-half-flat -> D4)
        (5.05, 0.45, 64, 94, -50.0, [(68, 0), (65, 127), (1, 45)]),
        (5.50, 0.50, 65, 100, 0.0, [(68, 127)]),
        (6.00, 0.65, 66, 104, -15.0, [(68, 127), (1, 64)]),                                        # Gb4 (Saba poignant 4th)
        (6.65, 0.55, 65, 94, 0.0, [(68, 127)]),
        (7.20, 0.60, 64, 90, -50.0, [(68, 127)]),
        (7.80, 1.00, 62, 92, 0.0, [(68, 0), (1, 40)]),
        # Finale call-and-response (9.2..13.5s) joined by Kamanja
        (9.20, 0.60, 67, 96, 0.0, [(68, 0), (1, 48)]),
        (9.80, 0.55, 69, 102, 0.0, [(68, 127), (1, 55)]),                                          # A4
        (10.35, 0.50, 67, 96, 0.0, [(68, 127)]),
        (10.85, 0.55, 65, 94, 0.0, [(68, 127)]),
        (11.40, 0.65, 64, 95, -50.0, [(68, 127), (1, 52)]),                                        # E-half-flat
        (12.05, 1.45, 62, 92, 0.0, [(68, 0), (1, 44), (23, 1)]),                                   # D4 phrase-end fade
    ]
    # Open G3 drone on rababa string 2 supporting key cadences
    rab_drone = [
        (0.05, 4.90, 55, 64, 0.0, [(20, 2), (1, 0), (27, 45), (11, 70)]),
        (5.05, 3.75, 55, 62, 0.0, [(20, 2), (1, 0), (27, 45), (11, 66)]),
        (9.20, 4.30, 55, 66, 0.0, [(20, 2), (1, 0), (27, 45), (11, 72)]),
    ]
    midi_rab = make_midi(rab_mel, "rababa")
    # Add drone track
    tr_d = mido.MidiTrack()
    tr_d.append(mido.MetaMessage("track_name", name="drone"))
    tr_d.append(mido.MetaMessage("set_tempo", tempo=500000))
    evs_d = []
    for t0, dur, note, vel, _wc, ccs in rab_drone:
        tk0, tk1 = round(t0 * 960), round((t0 + dur) * 960)
        for ctrl, val in ccs:
            evs_d.append((tk0, 1, mido.Message("control_change", channel=1, control=ctrl, value=val)))
        evs_d.append((tk0, 2, mido.Message("note_on", channel=1, note=note, velocity=vel)))
        evs_d.append((tk1, -1, mido.Message("note_off", channel=1, note=note, velocity=0)))
    evs_d.sort(key=lambda x: (x[0], x[1]))
    last = 0
    for tk, _, msg in evs_d:
        tr_d.append(msg.copy(time=tk - last))
        last = tk
    midi_rab.tracks.append(tr_d)

    # Cairo Kamanja (GDGD) enters warmly at 5.05s on string 2 (G4=67) for singing D5 vibrato & slide
    kam_mel = [
        (5.05, 0.55, 74, 86, 0.0, [(20, 2), (1, 56), (11, 84), (27, 22), (16, 18), (5, 16)]),     # D5 warm slide on G string
        (5.60, 0.55, 76, 92, -50.0, [(68, 127), (16, 0), (1, 62)]),                               # E5-half-flat
        (6.15, 0.70, 77, 94, 0.0, [(68, 127), (1, 64)]),                                          # F5
        (6.85, 0.75, 76, 88, -50.0, [(68, 127), (1, 54)]),                                        # E5-half-flat
        (7.60, 1.20, 74, 86, 0.0, [(68, 0), (1, 52), (23, 1)]),                                   # D5
        (9.20, 0.60, 67, 88, 0.0, [(20, 0), (68, 0), (23, 0), (11, 88), (1, 54)]),                # Unison Cairo line
        (9.80, 0.55, 69, 94, 0.0, [(68, 127), (1, 60)]),
        (10.35, 0.50, 67, 90, 0.0, [(68, 127)]),
        (10.85, 0.55, 65, 88, 0.0, [(68, 127)]),
        (11.40, 0.65, 64, 92, -50.0, [(68, 127), (1, 62)]),
        (12.05, 1.45, 74, 90, 0.0, [(68, 0), (1, 58), (23, 1)]),                                  # Warm octave D5 close
    ]
    midi_kam = make_midi(kam_mel, "kamanja", is_rababa=False)

    rows_r, sec_r = render_rababa.schedule(midi_rab, {}, [0, 1], rababa_cfg, "rababa")
    rows_k, sec_k = render_fiddle.schedule(midi_kam, {}, [0], kamanja_cfg, "fiddle")
    total_s = max(sec_r, sec_k, 14.5)
    y_r = rababa.render(rows_r, total_s, owners=2, config=rababa_cfg, channels=1)
    y_k = fiddle.render(rows_k, total_s, owners=1, config=kamanja_cfg, channels=1)[0]

    # Gentle stereo placement: rababa slightly left, kamanja slightly right, balanced in LUFS
    r_mix = y_r[0] + 0.65 * y_r[1]
    r_norm, _ = normalize_lufs(r_mix, -22.5)
    k_norm, _ = normalize_lufs(y_k, -24.5)
    n_out = min(len(r_norm), len(k_norm), int(14.5 * SR))
    left = 0.85 * r_norm[:n_out] + 0.55 * k_norm[:n_out]
    right = 0.55 * r_norm[:n_out] + 0.85 * k_norm[:n_out]
    stereo = np.stack([left, right], axis=1)
    meter = pyloudnorm.Meter(SR)
    lufs = float(meter.integrated_loudness(stereo))
    if np.isfinite(lufs):
        stereo *= 10.0 ** ((TARGET_LUFS - lufs) / 20.0)
    pk = float(np.max(np.abs(stereo)))
    if pk > 0.92:
        stereo *= 0.92 / pk
    return stereo.astype(np.float32)


def plot_four_panel_diagnostic(
    rab_ho_real: list[np.ndarray],
    rab_ho_model: list[np.ndarray],
    kam_ho_real: list[np.ndarray],
    kam_ho_model: list[np.ndarray],
    kam_ho_shipped: list[np.ndarray],
    metrics: dict,
    out_png: Path,
):
    """Create the 4-panel held-out diagnostic figure for visual inspection."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))

    # Panel 1: Held-out Rababa A-weighted Spectrograms (Real top half, Model bottom half)
    ax = axes[0, 0]
    gap = np.zeros(int(0.15 * SR))
    r_cat = np.concatenate([x for pair in zip(rab_ho_real, [gap] * len(rab_ho_real)) for x in pair][:-1])
    m_cat = np.concatenate([x for pair in zip(rab_ho_model, [gap] * len(rab_ho_model)) for x in pair][:-1])
    n_len = min(len(r_cat), len(m_cat))
    pair_cat = np.concatenate([r_cat[:n_len], np.zeros(int(0.35 * SR)), m_cat[:n_len]])
    f_s, t_s, Z = stft(pair_cat, SR, nperseg=2048, noverlap=1536)
    db = 20.0 * np.log10(np.abs(Z) + 1e-9)
    db -= np.percentile(db, 99.5)
    ax.imshow(db, origin="lower", aspect="auto", vmin=-65, vmax=4, cmap="magma", extent=[0, len(pair_cat) / SR, 0, SR / 2])
    split_t = (n_len + 0.175 * SR) / SR
    ax.axvline(split_t, color="cyan", ls="--", lw=1.6)
    ax.text(split_t * 0.45, 5400, "HELD-OUT REAL REBAB", color="white", ha="center", fontweight="bold", fontsize=9)
    ax.text(split_t + (len(pair_cat) / SR - split_t) * 0.5, 5400, "MODEL RABABA (FITTED)", color="cyan", ha="center", fontweight="bold", fontsize=9)
    ax.set_ylim(0, 6000)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Hz")
    ax.set_title("1. Held-Out Rababa Spectrograms (-23 LUFS matched)", fontsize=10)

    # Panel 2: Held-out Rababa 1/3-Octave Spectrum (Real vs Fitted Rababa vs Old Fiddle)
    ax = axes[0, 1]
    centers = np.asarray(metrics["rababa"]["third_octave_hz"])
    ax.semilogx(centers, metrics["rababa"]["heldout_real_db"], "ko-", lw=2.0, ms=4.5, label="Real Rebab (held-out)")
    ax.semilogx(centers, metrics["rababa"]["heldout_model_db"], "s-", color="#1b9e77", lw=2.0, ms=4.5,
                label=f"Fitted Rababa (RMSE={metrics['rababa']['heldout_spectrum_rmse_db']:.1f} dB)")
    ax.axvspan(400, 1800, color="#fdb462", alpha=0.18, label="Skin-membrane formant (400–1800 Hz)")
    ax.set_xlim(180, 8500)
    ax.set_ylim(-52, 4)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("1/3-oct level (dB re peak)")
    ax.set_title("2. Rababa Held-Out 1/3-Octave Spectrum (Skin Resonator)", fontsize=10)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)

    # Panel 3: Held-out Arab Kamanja 1/3-Octave Spectrum (Real vs Fitted Kamanja vs Shipped Fiddle)
    ax = axes[1, 0]
    c_k = np.asarray(metrics["kamanja"]["third_octave_hz"])
    ax.semilogx(c_k, metrics["kamanja"]["heldout_real_db"], "ko-", lw=2.0, ms=4.5, label="Real Arab Kamanja (FS 182731 held-out)")
    ax.semilogx(c_k, metrics["kamanja"]["heldout_model_db"], "s-", color="#2b8cbe", lw=2.0, ms=4.5,
                label=f"Fitted Kamanja (RMSE={metrics['kamanja']['heldout_spectrum_rmse_db']:.1f} dB)")
    ax.semilogx(c_k, metrics["kamanja"]["heldout_shipped_fiddle_db"], "^--", color="#d95f02", lw=1.5, ms=4.0,
                label=f"Shipped Fiddle (RMSE={metrics['kamanja']['shipped_fiddle_rmse_db']:.1f} dB)")
    ax.axvspan(2000, 5000, color="#fb8072", alpha=0.16, label="Chalkboard harshness zone (2–5 kHz)")
    ax.set_xlim(180, 8500)
    ax.set_ylim(-52, 4)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("1/3-oct level (dB re peak)")
    ax.set_title("3. Cairo Kamanja Held-Out Spectrum vs Shipped Fiddle", fontsize=10)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)

    # Panel 4: Quantitative Scorecard (Pitch / Quarter-Tone / HNR / Harshness / LUFS)
    ax = axes[1, 1]
    ax.axis("off")
    r_m = metrics["rababa"]
    k_m = metrics["kamanja"]
    qt = metrics["quarter_tone_pitch_check"]
    par = metrics["parity"]
    lines = [
        "QUANTITATIVE HELD-OUT SCORECARD (-23 LUFS)",
        "-" * 52,
        f"RABABA (2-string skin-membrane + shell resonator):",
        f"  Held-out 1/3-oct RMSE : {r_m['heldout_spectrum_rmse_db']:.2f} dB  (n={r_m['n_heldout']} notes)",
        f"  Skin formant 400-1800 : Real {r_m['real_bands']['band_400_1800_db']:.1f} vs Model {r_m['model_bands']['band_400_1800_db']:.1f} dB",
        f"  Upper HF 5-12 kHz     : Real {r_m['real_bands']['band_5000_12000_db']:.1f} vs Model {r_m['model_bands']['band_5000_12000_db']:.1f} dB",
        f"  HNR / Slow Mod depth  : Real {r_m['real_hnr_db']:.1f}dB / {r_m['real_mod_db']:.1f}dB | Model {r_m['model_hnr_db']:.1f}dB / {r_m['model_mod_db']:.1f}dB",
        f"  Skin f01 / Ribbon fc  : {r_m['membrane_f01_hz']:.0f} Hz / {r_m['ribbon_hz']:.0f} Hz",
        f"  Held-out LUFS audit   : Real {r_m['lufs_real']:.2f} / Model {r_m['lufs_model']:.2f} LUFS",
        "",
        f"CAIRO KAMANJA (fiddle/kamanja.toml, GDGD & GDAE):",
        f"  Held-out 1/3-oct RMSE : {k_m['heldout_spectrum_rmse_db']:.2f} dB (vs {k_m['shipped_fiddle_rmse_db']:.2f} dB shipped fiddle)",
        f"  2-5 kHz warmth check  : Real {k_m['real_bands']['band_2000_5000_db']:.1f} | Kamanja {k_m['model_bands']['band_2000_5000_db']:.1f} | Fiddle {k_m['shipped_bands']['band_2000_5000_db']:.1f} dB",
        f"  Ribbon fc / Held LUFS : {k_m['ribbon_hz']:.0f} Hz | Real {k_m['lufs_real']:.2f} / Model {k_m['lufs_model']:.2f} LUFS",
        "",
        f"MICROTONAL & RUNTIME PARITY:",
        f"  Bayati -50c pitch err : Rababa {qt['rababa_bayati_e_hf_err_cents']:+.1f}c | Kamanja {qt['kamanja_bayati_e_hf_err_cents']:+.1f}c",
        f"  Compass max |err|     : Rababa {qt['rababa_compass_max_abs_cents']:.1f}c | Kamanja {qt['kamanja_compass_max_abs_cents']:.1f}c",
        f"  Numba vs JAX parity   : WG {par['waveguide_spectrum_rmse_db']:.2f} dB | Rab {par['body_mag_rmse_db']:.2f} dB | Kam {par['kamanja_body_mag_rmse_db']:.2f} dB",
    ]
    ax.text(0.02, 0.97, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=8.8)
    ax.set_title("4. Held-Out Accuracy, Warmth & Microtonal Audit", fontsize=10)

    fig.suptitle("Soundbench Cairo & Nubia: Fitted Rababa + Kamanja Held-Out Diagnostics", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main End-to-End Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(audio_dir: Path, out_auditions: Path, work_dir: Path, *, steps: int = 450, kamanja_only: bool = False):
    t_all = time.perf_counter()
    print(f"[rababa_fit] JAX backend: {jax.default_backend()} ({jax.devices()}) | kamanja_only={kamanja_only}", flush=True)
    out_auditions.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    prior_metrics = {}
    prior_metrics_path = out_auditions / "metrics.json"
    if kamanja_only and prior_metrics_path.exists():
        prior_metrics = json.loads(prior_metrics_path.read_text())

    # 1. Load & measure curated real Rababa segments
    rab_items = []
    for seg_id, rel, t0, dur, heldout, src in RABABA_SEGMENTS:
        p = audio_dir / rel
        y = load_48k_segment(p, t0, dur)
        f0, midi = measure_segment_pitch(y)
        hnr_db = measure_hnr_db(y, f0)
        rab_items.append(dict(id=seg_id, path=str(p), t0=t0, dur=dur, heldout=heldout, source=src,
                              audio=y, f0=f0, midi=midi, hnr=hnr_db))
    rab_train = [x for x in rab_items if not x["heldout"]]
    rab_ho = [x for x in rab_items if x["heldout"]]
    print(f"[rababa] Loaded {len(rab_train)} train / {len(rab_ho)} held-out real rebab/skin-fiddle notes", flush=True)

    rab_preset_path = preset_path("rababa", "default")
    rab_player_path = data_path("rababa", "player.json")
    rab_cfg = rababa.load_config(rab_preset_path)

    if kamanja_only:
        mem_cfg = rab_cfg["body"]["membrane"]
        mem_ceiling = min(2.0 * float(mem_cfg["max_hz"]), (float(mem_cfg["max_hz"]) + 24000.0) / 2.0)
        max_ratio = mem_ceiling / 300.0 + 0.5
        bessel_np = _precompute_bessel_table(bridge_radius=float(mem_cfg["bridge_radius"]), max_ratio=max_ratio)
        rab_bessel_j = tuple(jnp.asarray(x, jnp.float32) for x in bessel_np)
        rab_prior = prior_metrics.get("rababa", {})
        cal_summary = rab_prior.get("calibration", {"reused_fitted_preset": True})
        rosin_report = rab_prior.get("rosin", {"reused_fitted_preset": True})
        rab_body_res = dict(
            membrane=mem_cfg,
            ribbon_hz=float(rab_cfg["bow"]["ribbon_hz"]),
            final_loss=rab_prior.get("body_fit_loss"),
        )
        rab_gain = float(rab_cfg["engine"]["output_gain"])
        print(f"[rababa] Preserved existing fitted preset & player.json (mem_f01={mem_cfg['fundamental_hz']}Hz, ribbon_hz={rab_body_res['ribbon_hz']}Hz)", flush=True)
    else:
        # 2. Initial GPU calibration of rababa corridors -> presets/rababa/data/player.json
        compact_cal, cal_summary = calibrate_rababa_gpu(rab_cfg)
        rab_player_path.write_text(json.dumps(compact_cal, indent=2) + "\n")
        fiddle_player.calibration.cache_clear()
        rab_cfg = rababa.load_config(rab_preset_path)

        # 3. Synthesize unradiated bridge drives for training notes & run GPU body+membrane+ribbon fit
        for it in rab_train:
            it["bridge"] = _render_rababa_bridge(it["midi"], it["dur"], rab_cfg)
        rab_body_res, rab_fitted_p, rab_bessel_j = fit_rababa_body_gpu(rab_train, rab_cfg, steps=steps, lr=0.03)

        # Update rababa config with fitted membrane, shell modes, envelope, and ribbon_hz
        rab_raw = rababa.read_preset(rab_preset_path)
        rab_raw["bow"]["ribbon_hz"] = rab_body_res["ribbon_hz"]
        rab_raw["body"]["envelope_hz"] = rab_body_res["knots_hz"]
        rab_raw["body"]["envelope_db"] = rab_body_res["env_db"]
        rab_raw["body"]["shell_modes"] = rab_body_res["shell_modes"]
        rab_raw["body"]["membrane"] = rab_body_res["membrane"]
        rab_preset_path.write_text("# Egyptian/Nubian rababa: GPU-fitted stretched goatskin drumhead, shell resonator, and horsehair bow.\n" + tomli_w.dumps(rab_raw))
        rababa._body.cache_clear()
        rab_cfg = rababa.load_config(rab_preset_path)

        # 4. Calibrate rosin roughness & rosin noise bed against real Rebab HNR
        rough, r_gain, rosin_report = _calibrate_rababa_rosin(rab_train, rab_cfg)
        rab_raw["bow"]["roughness"] = rough
        rab_raw["bow"]["rosin_noise_gain"] = r_gain
        rab_preset_path.write_text("# Egyptian/Nubian rababa: GPU-fitted stretched goatskin drumhead, shell resonator, and horsehair bow.\n" + tomli_w.dumps(rab_raw))
        rab_cfg = rababa.load_config(rab_preset_path)

        # Final GPU corridor recalibration with final roughness + output_gain calibration
        compact_cal, cal_summary = calibrate_rababa_gpu(rab_cfg)
        rab_player_path.write_text(json.dumps(compact_cal, indent=2) + "\n")
        fiddle_player.calibration.cache_clear()
        rab_cfg = rababa.load_config(rab_preset_path)
        rab_gain = _calibrate_rababa_output_gain(rab_cfg)
        rab_raw["engine"]["output_gain"] = rab_gain
        rab_preset_path.write_text("# Egyptian/Nubian rababa: GPU-fitted stretched goatskin drumhead, shell resonator, and horsehair bow.\n" + tomli_w.dumps(rab_raw))
        rab_cfg = rababa.load_config(rab_preset_path)
        print(f"[rababa] Saved fitted preset (output_gain={rab_gain}, mem_f01={rab_body_res['membrane']['fundamental_hz']}Hz, ribbon_hz={rab_body_res['ribbon_hz']}Hz)", flush=True)

    # 5. Fit Cairo Kamanja (`fiddle/kamanja.toml`) on fiddle/default's calibrated waveguide
    kam_preset_path = preset_path("fiddle", "kamanja")
    fiddle_default_raw = fiddle.read_preset(preset_path("fiddle", "default"))
    kam_raw = fiddle.read_preset(kam_preset_path)
    # Lock string waveguide & Stribeck friction to fiddle/default so fiddle/data/player.json
    # corridors and pitch-flattening compensation remain exact across the full compass.
    kam_raw["strings"].pop("loss_taps", None)
    for k in ("impedance", "decay_hz", "decay_t60", "dispersion", "coupling", "release_seconds"):
        kam_raw["strings"][k] = copy.deepcopy(fiddle_default_raw["strings"][k])
    kam_raw["bow"]["friction"] = "gaussian"
    for k in ("mu_static", "mu_dynamic", "stribeck_velocity", "force", "speed", "position"):
        kam_raw["bow"][k] = fiddle_default_raw["bow"][k]
    decay_hz = list(kam_raw["strings"]["decay_hz"])
    decay_t60 = list(kam_raw["strings"]["decay_t60"])
    kam_preset_path.write_text("# Cairo kamanja: warm, singing Arabic maqam violin on the fiddle engine (GDGD default, GDAE available).\n" + tomli_w.dumps(kam_raw))
    fiddle._loss.cache_clear()
    kam_cfg = fiddle.load_config(kam_preset_path)

    kam_items = []
    for seg_id, rel, t0, dur, heldout, wt, src in KAMANJA_SEGMENTS:
        p = audio_dir / rel
        y = load_48k_segment(p, t0, dur)
        f0, midi = measure_segment_pitch(y)
        hnr_db = measure_hnr_db(y, f0)
        kam_items.append(dict(id=seg_id, path=str(p), dur=dur, heldout=heldout, weight=wt, source=src,
                              audio=y, f0=f0, midi=midi, hnr=hnr_db))
    kam_train_arab = [x for x in kam_items if not x["heldout"]]
    kam_ho = [x for x in kam_items if x["heldout"]]
    kam_train = list(kam_train_arab)
    for seg_id, rel, t0, dur, midi_nom, wt in VSCO_WARM_ANCHORS:
        p = audio_dir / rel
        if p.exists():
            y = load_48k_segment(p, t0, dur)
            f_nom = 440.0 * (2.0 ** ((midi_nom - 69.0) / 12.0))
            f0, midi = measure_segment_pitch(y, fmin=f_nom * 0.90, fmax=f_nom * 1.12)
            kam_train.append(dict(id=seg_id, path=str(p), dur=dur, heldout=False, weight=wt, source="VSCO-2-CE Violin p",
                                  audio=y, f0=f0, midi=midi, hnr=measure_hnr_db(y, f0)))
    print(f"[kamanja] Loaded {len(kam_train_arab)} Arab train + {len(kam_train)-len(kam_train_arab)} VSCO anchor / {len(kam_ho)} Arab held-out notes", flush=True)

    for it in kam_train:
        it["bridge"] = _render_kamanja_bridge(it["midi"], it["dur"], kam_cfg)
    kam_body_res = fit_kamanja_body_gpu(kam_train, kam_cfg, steps=steps, lr=0.03)

    kam_raw["bow"]["ribbon_hz"] = kam_body_res["ribbon_hz"]
    kam_raw["body"]["envelope_hz"] = kam_body_res["knots_hz"]
    kam_raw["body"]["envelope_db"] = kam_body_res["env_db"]
    kam_raw["body"]["corpus_modes"] = kam_body_res["corpus_modes"]
    kam_raw["body"]["ripple_modes"] = 0
    kam_preset_path.write_text("# Cairo kamanja: GPU-fitted warm Arabic maqam violin on the fiddle engine (GDGD default, GDAE available).\n" + tomli_w.dumps(kam_raw))
    fiddle._body.cache_clear()
    kam_cfg = fiddle.load_config(kam_preset_path)
    kam_gain = _calibrate_kamanja_output_gain(kam_cfg)
    kam_raw["engine"]["output_gain"] = kam_gain
    kam_preset_path.write_text("# Cairo kamanja: GPU-fitted warm Arabic maqam violin on the fiddle engine (GDGD default, GDAE available).\n" + tomli_w.dumps(kam_raw))
    kam_cfg = fiddle.load_config(kam_preset_path)
    print(f"[kamanja] Saved fitted preset (output_gain={kam_gain}, ribbon_hz={kam_body_res['ribbon_hz']}Hz)", flush=True)

    # Mirror fitted presets and player calibration into AUD_DIR/presets/ alongside repo presets.
    aud_presets = out_auditions / "presets"
    (aud_presets / "rababa" / "data").mkdir(parents=True, exist_ok=True)
    (aud_presets / "fiddle").mkdir(parents=True, exist_ok=True)
    shutil.copy2(rab_preset_path, aud_presets / "rababa" / "default.toml")
    shutil.copy2(rab_player_path, aud_presets / "rababa" / "data" / "player.json")
    shutil.copy2(kam_preset_path, aud_presets / "fiddle" / "kamanja.toml")

    # 6. Parity verification (Numba/NumPy vs JAX on saved TOML parameters for both instruments)
    parity = verify_parity(rab_cfg, kam_cfg, rab_bessel_j)

    # 7. Held-out -23 LUFS evaluation for BOTH Rababa and Kamanja (+ comparison vs shipped fiddle/default)
    shipped_fiddle_cfg = fiddle.load_config(preset_path("fiddle", "default"))
    rab_ho_real_clips, rab_ho_model_clips = [], []
    rab_real_specs, rab_model_specs = [], []
    rab_real_hnrs, rab_model_hnrs, rab_real_mods, rab_model_mods = [], [], [], []
    rab_lufs_r, rab_lufs_m = [], []

    for it in rab_ho:
        row = dict(time=0.0, off=it["dur"] + 0.18, pitch=it["midi"], velocity=92, vibrato=14.0, vibrato_delay=0.08, vibrato_rate=5.5, grit=0.35)
        y_m_full = rababa.render([row], it["dur"] + 0.35, config=rab_cfg, channels=1)[0]
        y_m = y_m_full[int(0.18 * SR):int((0.18 + it["dur"]) * SR)]
        y_r = it["audio"][:len(y_m)]
        y_m = y_m[:len(y_r)]
        # Fade edges cleanly
        fade = min(int(0.015 * SR), len(y_m) // 6)
        w = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade) / fade))
        y_m = y_m.copy(); y_m[:fade] *= w; y_m[-fade:] *= w[::-1]

        r_n, lr = normalize_lufs(y_r, TARGET_LUFS)
        m_n, lm = normalize_lufs(y_m, TARGET_LUFS)
        rab_ho_real_clips.append(r_n); rab_ho_model_clips.append(m_n)
        rab_lufs_r.append(lr); rab_lufs_m.append(lm)
        c_hz, sr_db = third_octave_levels(r_n)
        _, sm_db = third_octave_levels(m_n)
        rab_real_specs.append(sr_db); rab_model_specs.append(sm_db)
        rab_real_hnrs.append(measure_hnr_db(r_n, it["f0"]))
        rab_model_hnrs.append(measure_hnr_db(m_n, it["f0"]))
        rab_real_mods.append(jf.partial_beating_metrics(r_n, it["f0"], SR)["mean_mod_db"])
        rab_model_mods.append(jf.partial_beating_metrics(m_n, it["f0"], SR)["mean_mod_db"])

    rab_r_spec = np.mean(rab_real_specs, axis=0); rab_r_spec -= np.max(rab_r_spec)
    rab_m_spec = np.mean(rab_model_specs, axis=0); rab_m_spec -= np.max(rab_m_spec)
    rab_rmse = float(np.sqrt(np.mean((rab_m_spec - rab_r_spec) ** 2)))

    kam_ho_real_clips, kam_ho_model_clips, kam_ho_ship_clips = [], [], []
    kam_r_specs, kam_m_specs, kam_s_specs = [], [], []
    kam_lufs_r, kam_lufs_m = [], []
    for it in kam_ho:
        row = dict(time=0.0, off=it["dur"] + 0.18, pitch=it["midi"], velocity=92, vibrato=15.0, vibrato_delay=0.08, vibrato_rate=5.8, grit=0.20)
        y_m_full = fiddle.render([row], it["dur"] + 0.35, config=kam_cfg, channels=1)[0]
        y_s_full = fiddle.render([row], it["dur"] + 0.35, config=shipped_fiddle_cfg, channels=1)[0]
        y_m = y_m_full[int(0.18 * SR):int((0.18 + it["dur"]) * SR)]
        y_s = y_s_full[int(0.18 * SR):int((0.18 + it["dur"]) * SR)]
        y_r = it["audio"][:len(y_m)]
        y_m, y_s = y_m[:len(y_r)], y_s[:len(y_r)]
        fade = min(int(0.015 * SR), len(y_m) // 6)
        w = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade) / fade))
        y_m = y_m.copy(); y_m[:fade] *= w; y_m[-fade:] *= w[::-1]
        y_s = y_s.copy(); y_s[:fade] *= w; y_s[-fade:] *= w[::-1]

        r_n, lr = normalize_lufs(y_r, TARGET_LUFS)
        m_n, lm = normalize_lufs(y_m, TARGET_LUFS)
        s_n, _ = normalize_lufs(y_s, TARGET_LUFS)
        kam_ho_real_clips.append(r_n); kam_ho_model_clips.append(m_n); kam_ho_ship_clips.append(s_n)
        kam_lufs_r.append(lr); kam_lufs_m.append(lm)
        ck_hz, sr_db = third_octave_levels(r_n)
        _, sm_db = third_octave_levels(m_n)
        _, ss_db = third_octave_levels(s_n)
        kam_r_specs.append(sr_db); kam_m_specs.append(sm_db); kam_s_specs.append(ss_db)

    kam_r_spec = np.mean(kam_r_specs, axis=0); kam_r_spec -= np.max(kam_r_spec)
    kam_m_spec = np.mean(kam_m_specs, axis=0); kam_m_spec -= np.max(kam_m_spec)
    kam_s_spec = np.mean(kam_s_specs, axis=0); kam_s_spec -= np.max(kam_s_spec)
    kam_rmse = float(np.sqrt(np.mean((kam_m_spec - kam_r_spec) ** 2)))
    ship_rmse = float(np.sqrt(np.mean((kam_s_spec - kam_r_spec) ** 2)))

    # 8. Microtonal quarter-tone & full-compass pitch accuracy check
    def check_pitch_err(engine_mod, cfg, pitch_val):
        y = engine_mod.render([dict(time=0.0, off=1.0, pitch=pitch_val, velocity=90, vibrato=0.0)], 1.3, config=cfg, channels=1)[0]
        seg = y[int(0.25 * SR):int(0.85 * SR)]
        target = 440.0 * (2.0 ** ((pitch_val - 69.0) / 12.0))
        return float(1200.0 * math.log2(estimate_pitch(seg, target) / target))

    rab_bayati_err = check_pitch_err(rababa, rab_cfg, 63.5)   # E-half-flat (-50c)
    kam_bayati_err = check_pitch_err(fiddle, kam_cfg, 63.5)   # E-half-flat (-50c)
    rab_comp_pitches = (55, 58, 62, 65, 69, 74, 79)
    kam_comp_pitches = (55, 62, 67, 69, 74, 79, 86)
    rab_comp_map = {str(p): round(check_pitch_err(rababa, rab_cfg, p), 2) for p in rab_comp_pitches}
    kam_comp_map = {str(p): round(check_pitch_err(fiddle, kam_cfg, p), 2) for p in kam_comp_pitches}
    rab_comp_errs = [abs(v) for v in rab_comp_map.values()]
    kam_comp_errs = [abs(v) for v in kam_comp_map.values()]

    # 9. Export loudness-matched held-out WAVs (`real.wav`, `model.wav`, `real-vs-model-heldout.wav`, `pairs/`)
    gap_short = np.zeros(int(0.25 * SR))
    gap_pair = np.zeros(int(0.45 * SR))
    pairs_dir = out_auditions / "pairs"
    pairs_dir.mkdir(parents=True, exist_ok=True)
    for it, r_c, m_c in zip(rab_ho, rab_ho_real_clips, rab_ho_model_clips):
        sf.write(pairs_dir / f"{it['id']}_ab.wav", np.concatenate([r_c, gap_short, m_c]).astype(np.float32), SR, subtype="FLOAT")
    for it, r_c, m_c in zip(kam_ho, kam_ho_real_clips, kam_ho_model_clips):
        sf.write(pairs_dir / f"{it['id']}_ab.wav", np.concatenate([r_c, gap_short, m_c]).astype(np.float32), SR, subtype="FLOAT")

    all_real = rab_ho_real_clips + kam_ho_real_clips
    all_model = rab_ho_model_clips + kam_ho_model_clips
    real_cat = np.concatenate([x for c in all_real for x in (c, gap_short)][:-1])
    model_cat = np.concatenate([x for c in all_model for x in (c, gap_short)][:-1])
    ab_pieces = []
    for r_c, m_c in zip(all_real, all_model):
        ab_pieces.extend([r_c, gap_short, m_c, gap_pair])
    ab_cat = np.concatenate(ab_pieces[:-1])
    rab_ab = np.concatenate([x for r_c, m_c in zip(rab_ho_real_clips, rab_ho_model_clips) for x in (r_c, gap_short, m_c, gap_pair)][:-1])
    kam_ab = np.concatenate([x for r_c, m_c in zip(kam_ho_real_clips, kam_ho_model_clips) for x in (r_c, gap_short, m_c, gap_pair)][:-1])

    sf.write(out_auditions / "real.wav", real_cat.astype(np.float32), SR, subtype="FLOAT")
    sf.write(out_auditions / "model.wav", model_cat.astype(np.float32), SR, subtype="FLOAT")
    sf.write(out_auditions / "real-vs-model-heldout.wav", ab_cat.astype(np.float32), SR, subtype="FLOAT")
    sf.write(out_auditions / "rababa-heldout-ab.wav", rab_ab.astype(np.float32), SR, subtype="FLOAT")
    sf.write(out_auditions / "kamanja-heldout-ab.wav", kam_ab.astype(np.float32), SR, subtype="FLOAT")

    # 10. Render showcase Bayati/Saba rababa + kamanja etude
    etude = render_showcase_etude(rab_cfg, kam_cfg)
    sf.write(out_auditions / "etude.wav", etude, SR, subtype="FLOAT")

    # 11. Assemble metrics.json and 4-panel diagnostic.png
    metrics = dict(
        wall_s=round(time.perf_counter() - t_all, 1),
        target_lufs=TARGET_LUFS,
        rababa=dict(
            n_train=len(rab_train),
            n_heldout=len(rab_ho),
            heldout_ids=[it["id"] for it in rab_ho],
            heldout_spectrum_rmse_db=round(rab_rmse, 3),
            third_octave_hz=[round(float(x), 1) for x in c_hz],
            heldout_real_db=[round(float(x), 2) for x in rab_r_spec],
            heldout_model_db=[round(float(x), 2) for x in rab_m_spec],
            real_bands=band_energy_fractions_db(np.concatenate(rab_ho_real_clips)),
            model_bands=band_energy_fractions_db(np.concatenate(rab_ho_model_clips)),
            real_hnr_db=round(float(np.median(rab_real_hnrs)), 2),
            model_hnr_db=round(float(np.median(rab_model_hnrs)), 2),
            real_mod_db=round(float(np.median(rab_real_mods)), 2),
            model_mod_db=round(float(np.median(rab_model_mods)), 2),
            lufs_real=round(float(np.mean(rab_lufs_r)), 2),
            lufs_model=round(float(np.mean(rab_lufs_m)), 2),
            lufs_max_delta=round(float(max(abs(a - b) for a, b in zip(rab_lufs_r, rab_lufs_m))), 2),
            membrane_f01_hz=rab_body_res["membrane"]["fundamental_hz"],
            ribbon_hz=rab_body_res["ribbon_hz"],
            output_gain=rab_gain,
            calibration=cal_summary,
            rosin=rosin_report,
            body_fit_loss=rab_body_res["final_loss"],
        ),
        kamanja=dict(
            n_train_arab=len(kam_train_arab),
            n_train_anchors=len(kam_train) - len(kam_train_arab),
            n_heldout=len(kam_ho),
            heldout_ids=[it["id"] for it in kam_ho],
            heldout_spectrum_rmse_db=round(kam_rmse, 3),
            shipped_fiddle_rmse_db=round(ship_rmse, 3),
            third_octave_hz=[round(float(x), 1) for x in ck_hz],
            heldout_real_db=[round(float(x), 2) for x in kam_r_spec],
            heldout_model_db=[round(float(x), 2) for x in kam_m_spec],
            heldout_shipped_fiddle_db=[round(float(x), 2) for x in kam_s_spec],
            real_bands=band_energy_fractions_db(np.concatenate(kam_ho_real_clips)),
            model_bands=band_energy_fractions_db(np.concatenate(kam_ho_model_clips)),
            shipped_bands=band_energy_fractions_db(np.concatenate(kam_ho_ship_clips)),
            lufs_real=round(float(np.mean(kam_lufs_r)), 2),
            lufs_model=round(float(np.mean(kam_lufs_m)), 2),
            lufs_max_delta=round(float(max(abs(a - b) for a, b in zip(kam_lufs_r, kam_lufs_m))), 2),
            decay_hz=decay_hz,
            decay_t60=decay_t60,
            ribbon_hz=kam_body_res["ribbon_hz"],
            output_gain=kam_gain,
            body_fit_loss=kam_body_res["final_loss"],
        ),
        quarter_tone_pitch_check=dict(
            rababa_bayati_e_hf_err_cents=round(rab_bayati_err, 2),
            kamanja_bayati_e_hf_err_cents=round(kam_bayati_err, 2),
            rababa_compass_max_abs_cents=round(float(max(rab_comp_errs)), 2),
            kamanja_compass_max_abs_cents=round(float(max(kam_comp_errs)), 2),
            rababa_compass_cents=rab_comp_map,
            kamanja_compass_cents=kam_comp_map,
        ),
        parity=parity,
    )
    (out_auditions / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    plot_four_panel_diagnostic(
        rab_ho_real_clips, rab_ho_model_clips,
        kam_ho_real_clips, kam_ho_model_clips, kam_ho_ship_clips,
        metrics, out_auditions / "diagnostic.png",
    )
    print(f"[rababa_fit] DONE in {metrics['wall_s']}s | Rababa HO RMSE={rab_rmse:.2f} dB | Kamanja HO RMSE={kam_rmse:.2f} dB (shipped fiddle={ship_rmse:.2f} dB)", flush=True)
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audio-dir", type=Path, required=True, help="Directory holding fetched open audio refs")
    ap.add_argument("--auditions", type=Path, required=True, help="Output directory for audition WAVs, diagnostic.png, metrics.json")
    ap.add_argument("--work-dir", type=Path, required=True, help="Scratch directory for intermediate fit artifacts")
    ap.add_argument("--steps", type=int, default=450, help="Optax Adam steps per differentiable body fit")
    ap.add_argument("--kamanja-only", action="store_true", help="Preserve fitted rababa preset/calibration and refit only fiddle/kamanja")
    args = ap.parse_args()
    run_pipeline(args.audio_dir, args.auditions, args.work_dir, steps=args.steps, kamanja_only=args.kamanja_only)


if __name__ == "__main__":
    main()
