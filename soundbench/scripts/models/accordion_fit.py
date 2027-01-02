"""Differentiable JAX GPU fitter, parity verifier and held-out evaluator for `accordion`.

Fits the physical free-reed accordion model (`soundbench.scripts.models.accordion`)
to two openly licensed acoustic corpora with >=29-33% held-out pitches:
  1. TinySOL Accordion (Zenodo 3685367, CC BY 4.0) — chromatic studio notes across
     MIDI 42..88 at pp/mf/ff, cleanly separating open-grille (`dry`) and recessed
     tone-chamber (`cassotto`) registers.
  2. FreePats Button Accordion HN (CC0 1.0) — 17 real 2-reed wet-musette Hohner
     recordings (MIDI 47..79) plus release samples (`musette`).

Combines the fitted open-grille multi-dynamic reed/chamber physics with the fitted
register-tapered 2-reed musette structure into Cairo's flagship `default.toml`
warm quarter-tone akordiyon preset.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
from pathlib import Path
import re
import time

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mido
import numpy as np
import optax
import pyloudnorm as pyln
from scipy.signal import butter, resample_poly, sosfilt, welch
import soundfile as sf
import tomli_w

from soundbench.api import render as api_render
from soundbench.scripts.models import accordion
from soundbench.scripts.models.accordion import P_REF, SR, build_body_sos, musette_detune_cents
from soundbench.scripts.models.jax_fit.dsp import (
    apply_freq_response,
    butter3_lp_response,
    peaking_eq_response,
)
from soundbench.scripts.models.jax_fit.losses import (
    a_weight_linear,
    envelope_and_mod_loss,
    multi_scale_stft_loss,
    partial_beating_metrics,
    slow_modulation_loss_jax,
    stft_mag_jax,
)
from soundbench.scripts.models.jax_fit.report import match_lufs
from soundbench.scripts.models.string_fit import hearing

N_FORMANTS = 6
MAX_HARMS_FIT = 32
TARGET_LUFS = -23.0

# 6 ordered acoustic body formant bands (Hz):
# bellows chest, primary reed-block, upper cavity dip, treble grille presence, upper grille, air
FORMANT_HZ_BANDS = (
    (110.0, 360.0),
    (340.0, 820.0),
    (740.0, 1550.0),
    (1400.0, 2900.0),
    (2500.0, 5200.0),
    (4400.0, 9600.0),
)


# ---------------------------------------------------------------------------
# Exact JAX bilinear body radiator (matches accordion.build_body_sos + dc_block)
# ---------------------------------------------------------------------------

def butter2_hp_response_jax(freqs, fc, sr=float(SR)):
    """Exact bilinear 2nd-order Butterworth highpass matching scipy.signal.butter(2, fc, 'highpass').

    Evaluated via half-angle (1 - z^-1) and (1 + z^-1) terms so float32 keeps
    full precision down to 12 Hz without DC cancellation.
    """
    dtype = jnp.asarray(fc).dtype
    sr_t = jnp.asarray(sr, dtype)
    pi_t = jnp.asarray(math.pi, dtype)
    w = jnp.asarray(2.0 * math.pi, dtype) * freqs / sr_t
    half_w = jnp.asarray(0.5, dtype) * w
    sin_hw = jnp.sin(half_w)
    cos_hw = jnp.cos(half_w)
    sin_w = jnp.sin(w)
    zm1 = jnp.asarray(2.0, dtype) * (sin_hw * sin_hw) + 1j * sin_w
    zp1 = jnp.asarray(2.0, dtype) * (cos_hw * cos_hw) - 1j * sin_w
    k = jnp.tan(pi_t * fc / sr_t)
    k2 = k * k
    s2k = jnp.asarray(math.sqrt(2.0), dtype) * k
    num = zm1 * zm1
    den = num + s2k * zm1 * zp1 + k2 * (zp1 * zp1)
    return num / den


def body_response_jax(freqs, hp_hz, lp_hz, f_hz, f_q, f_db, sr=float(SR), include_dc_block=True):
    """Exact complex frequency response H_body(f) matching accordion.build_body_sos."""
    z = jnp.exp(-2j * jnp.pi * freqs / jnp.asarray(sr, freqs.dtype))
    H = butter2_hp_response_jax(freqs, hp_hz, sr)
    for k in range(N_FORMANTS):
        H = H * peaking_eq_response(z, f_hz[k], f_db[k], f_q[k], sr)
    H = H * butter3_lp_response(z, lp_hz, sr)
    if include_dc_block:
        H = H * butter2_hp_response_jax(freqs, jnp.asarray(12.0, freqs.dtype), sr)
    return H


# ---------------------------------------------------------------------------
# Smooth bounded parameter mapping for Optax Adam
# ---------------------------------------------------------------------------

def _sig_bound(u, lo, hi):
    return lo + (hi - lo) * jax.nn.sigmoid(u)


def _log_bound(u, lo, hi):
    return jnp.exp(jnp.log(lo) + (jnp.log(hi) - jnp.log(lo)) * jax.nn.sigmoid(u))


def _inv_sig(val, lo, hi):
    p = np.clip((val - lo) / max(hi - lo, 1e-9), 1e-4, 1.0 - 1e-4)
    return float(np.log(p / (1.0 - p)))


def _inv_log(val, lo, hi):
    return _inv_sig(math.log(max(val, 1e-9)), math.log(lo), math.log(hi))


def unpack_params(raw: dict, *, multi_dyn: bool = True, is_musette: bool = False) -> dict:
    """Map unconstrained JAX parameter dict to physical accordion parameters."""
    f_hz = jnp.stack([_log_bound(raw["f_hz"][k], lo, hi) for k, (lo, hi) in enumerate(FORMANT_HZ_BANDS)])
    f_q = _log_bound(raw["f_q"], 0.55, 5.5)
    f_db = _sig_bound(raw["f_db"], -16.0, 16.0)
    out = dict(
        rolloff=_sig_bound(raw["rolloff"], 0.20, 2.40),
        even_scale=_log_bound(raw["even_scale"], 0.08, 1.80),
        h2_scale=_log_bound(raw["h2_scale"], 0.15, 3.00),
        cutoff_hz=_log_bound(raw["cutoff_hz"], 500.0, 12000.0),
        key_tilt=_sig_bound(raw["key_tilt"], -0.60, 1.20),
        level_tilt_db=_sig_bound(raw["level_tilt_db"], -8.0, 8.0),
        hp_hz=_log_bound(raw["hp_hz"], 28.0, 340.0),
        lp_hz=_log_bound(raw["lp_hz"], 1200.0, 14500.0),
        f_hz=f_hz,
        f_q=f_q,
        f_db=f_db,
        g0_db=raw["g0_db"],
        attack_s=_log_bound(raw["attack_s"], 0.006, 0.140),
        attack_key_power=_sig_bound(raw["attack_key_power"], 0.0, 0.90),
        harmonic_attack_lag=_sig_bound(raw["harmonic_attack_lag"], 0.0, 1.40),
    )
    if multi_dyn:
        out.update(
            pressure_rolloff=_sig_bound(raw["pressure_rolloff"], -0.30, 1.40),
            pressure_even=_sig_bound(raw["pressure_even"], -0.40, 2.60),
            pressure_h2=_sig_bound(raw["pressure_h2"], -0.40, 2.60),
            pressure_cutoff=_sig_bound(raw["pressure_cutoff"], -0.30, 2.00),
            amp_pressure_power=_sig_bound(raw["amp_pressure_power"], 0.50, 2.80),
            attack_pressure_power=_sig_bound(raw["attack_pressure_power"], 0.0, 0.90),
            p_pp=_sig_bound(raw["p_pp"], 0.15, 0.58),
            p_ff=_sig_bound(raw["p_ff"], 0.85, 1.65),
        )
    else:
        out.update(
            pressure_rolloff=jnp.asarray(0.0, jnp.float32),
            pressure_even=jnp.asarray(0.0, jnp.float32),
            pressure_h2=jnp.asarray(0.0, jnp.float32),
            pressure_cutoff=jnp.asarray(0.0, jnp.float32),
            amp_pressure_power=jnp.asarray(1.35, jnp.float32),
            attack_pressure_power=jnp.asarray(0.25, jnp.float32),
            p_pp=jnp.asarray(0.32, jnp.float32),
            p_ff=jnp.asarray(1.20, jnp.float32),
        )
    if is_musette:
        out.update(
            detune_cents=_sig_bound(raw["detune_cents"], 6.0, 34.0),
            musette_taper=_sig_bound(raw["musette_taper"], 0.0, 0.90),
            m_plus_gain=_sig_bound(raw["m_plus_gain"], 0.35, 1.25),
            stagger_s=_sig_bound(raw["stagger_s"], 0.0, 0.014),
        )
    return out


def init_raw_params(
    seed: int = 0,
    *,
    multi_dyn: bool = True,
    is_musette: bool = False,
    detune_init: float = 21.5,
    taper_init: float = 0.32,
    m_plus_init: float = 0.90,
) -> dict:
    rng = np.random.default_rng(seed)
    jitter = lambda s=0.35: float(rng.normal(0.0, s))
    raw = dict(
        rolloff=jnp.asarray(_inv_sig(0.95, 0.20, 2.40) + jitter(), jnp.float32),
        even_scale=jnp.asarray(_inv_log(0.55, 0.08, 1.80) + jitter(), jnp.float32),
        h2_scale=jnp.asarray(_inv_log(1.00, 0.15, 3.00) + jitter(), jnp.float32),
        cutoff_hz=jnp.asarray(_inv_log(2800.0, 500.0, 12000.0) + jitter(), jnp.float32),
        key_tilt=jnp.asarray(_inv_sig(0.25, -0.60, 1.20) + jitter(), jnp.float32),
        level_tilt_db=jnp.asarray(_inv_sig(0.0, -8.0, 8.0) + jitter(0.2), jnp.float32),
        hp_hz=jnp.asarray(_inv_log(110.0, 28.0, 340.0) + jitter(), jnp.float32),
        lp_hz=jnp.asarray(_inv_log(6500.0, 1200.0, 14500.0) + jitter(), jnp.float32),
        f_hz=jnp.asarray([jitter(0.5) for _ in range(N_FORMANTS)], jnp.float32),
        f_q=jnp.asarray([_inv_log(1.3, 0.55, 5.5) + jitter(0.3) for _ in range(N_FORMANTS)], jnp.float32),
        f_db=jnp.asarray([jitter(0.15) for _ in range(N_FORMANTS)], jnp.float32),
        g0_db=jnp.asarray(-38.0, jnp.float32),
        attack_s=jnp.asarray(_inv_log(0.032, 0.006, 0.140) + jitter(0.2), jnp.float32),
        attack_key_power=jnp.asarray(_inv_sig(0.40, 0.0, 0.90) + jitter(0.2), jnp.float32),
        harmonic_attack_lag=jnp.asarray(_inv_sig(0.38, 0.0, 1.40) + jitter(0.2), jnp.float32),
    )
    if multi_dyn:
        raw.update(
            pressure_rolloff=jnp.asarray(_inv_sig(0.35, -0.30, 1.40) + jitter(0.2), jnp.float32),
            pressure_even=jnp.asarray(_inv_sig(0.85, -0.40, 2.60) + jitter(0.2), jnp.float32),
            pressure_h2=jnp.asarray(_inv_sig(0.90, -0.40, 2.60) + jitter(0.2), jnp.float32),
            pressure_cutoff=jnp.asarray(_inv_sig(0.45, -0.30, 2.00) + jitter(0.2), jnp.float32),
            amp_pressure_power=jnp.asarray(_inv_sig(1.40, 0.50, 2.80) + jitter(0.2), jnp.float32),
            attack_pressure_power=jnp.asarray(_inv_sig(0.25, 0.0, 0.90) + jitter(0.2), jnp.float32),
            p_pp=jnp.asarray(_inv_sig(0.32, 0.15, 0.58) + jitter(0.15), jnp.float32),
            p_ff=jnp.asarray(_inv_sig(1.22, 0.85, 1.65) + jitter(0.15), jnp.float32),
        )
    if is_musette:
        raw.update(
            detune_cents=jnp.asarray(_inv_sig(detune_init, 6.0, 34.0), jnp.float32),
            musette_taper=jnp.asarray(_inv_sig(taper_init, 0.0, 0.90), jnp.float32),
            m_plus_gain=jnp.asarray(_inv_sig(m_plus_init, 0.35, 1.25), jnp.float32),
            stagger_s=jnp.asarray(_inv_sig(0.0035, 0.0, 0.014), jnp.float32),
        )
    return raw


# ---------------------------------------------------------------------------
# Differentiable JAX Free-Reed Synthesis Twin (Stage 1 analytic + Stage 2 waveform)
# ---------------------------------------------------------------------------

def reed_harmonic_amps_jax(f0, midi, p_val, params, max_h=MAX_HARMS_FIT):
    """Differentiable unit-RMS-normalized pressure-coupled harmonic amplitudes matching _synth_rank_numba."""
    h = jnp.arange(1, max_h + 1, dtype=jnp.float32)  # (H,)
    pr = jnp.maximum(p_val, 0.08) / jnp.asarray(P_REF, jnp.float32)
    lp = jnp.log(pr)
    oct_rel = (midi - 60.0) / 12.0

    ro = jnp.clip(params["rolloff"] - params["pressure_rolloff"] * lp, 0.10, 3.6)
    ev = jnp.clip(params["even_scale"] * (pr ** params["pressure_even"]), 0.02, 3.0)
    h2b = jnp.clip(params["h2_scale"] * (pr ** params["pressure_h2"]), 0.04, 4.0)
    fc_base = params["cutoff_hz"] * jnp.power(2.0, params["key_tilt"] * oct_rel)
    fc = jnp.clip(fc_base * (pr ** params["pressure_cutoff"]), 220.0, 18000.0)

    fh = f0[..., None] * h[None, :]
    valid = (fh < (SR * 0.445)).astype(jnp.float32)
    a = jnp.power(h[None, :], -ro[..., None]) / jnp.sqrt(1.0 + jnp.power(fh / fc[..., None], 4.0))
    is_h2 = (h == 2.0)[None, :]
    is_even_gt2 = ((h % 2.0 == 0.0) & (h > 2.0))[None, :]
    sym = jnp.where(is_h2, ev[..., None] * h2b[..., None], jnp.where(is_even_gt2, ev[..., None], 1.0))
    a = a * sym * valid
    norm = jnp.sqrt(jnp.sum(a * a, axis=-1, keepdims=True) * 0.5 + 1e-12)
    g_p = jnp.power(pr, params["amp_pressure_power"])[..., None]
    level_tilt = jnp.power(10.0, params["level_tilt_db"] * oct_rel / 20.0)[..., None]
    return a / norm * g_p * level_tilt, fh, valid


def synth_note_batch_jax(
    midis,
    f0s,
    p_vals,
    phases0,
    phases1,
    params,
    *,
    n_samples: int,
    onset_s: float = 0.05,
    duration_s: float = 1.05,
    is_musette: bool = False,
    release_s: float = 0.040,
    release_kp: float = 0.25,
):
    """Differentiable batched 48 kHz mono synthesis matching accordion.render_single_note_mono."""
    B = midis.shape[0]
    t = jnp.arange(n_samples, dtype=jnp.float32) / jnp.asarray(float(SR), jnp.float32)  # (N,)
    age = jnp.maximum(0.0, t - onset_s)  # (N,)
    started = (t >= onset_s).astype(jnp.float32)
    h = jnp.arange(1, MAX_HARMS_FIT + 1, dtype=jnp.float32)  # (H,)

    # Pitch- and pressure-dependent speech & release times
    atk_base = (
        params["attack_s"]
        * jnp.power(261.63 / jnp.maximum(f0s, 40.0), params["attack_key_power"])
        * jnp.power(jnp.asarray(P_REF, jnp.float32) / jnp.maximum(p_vals, 0.15), params["attack_pressure_power"])
    )  # (B,)
    rel_base = release_s * jnp.power(261.63 / jnp.maximum(f0s, 40.0), release_kp)
    dur_b = jnp.asarray(duration_s, jnp.float32)
    if dur_b.ndim == 0:
        dur_b = jnp.full((B,), dur_b, jnp.float32)
    fall = jnp.maximum(0.0, t[None, :] - (onset_s + dur_b[:, None]))
    rel_env = jnp.exp(-fall / jnp.maximum(rel_base[:, None], 1e-3))  # (B, N)

    amps, _, valid = reed_harmonic_amps_jax(f0s, midis, p_vals, params, MAX_HARMS_FIT)  # (B, H)

    def _render_one_rank(f0_b, amp_b, ph_b, atk_b, stag_s):
        # f0_b: (), amp_b: (H,), ph_b: (H,), atk_b: ()
        age_r = jnp.maximum(0.0, t - (onset_s + stag_s))
        on_r = (t >= (onset_s + stag_s)).astype(jnp.float32)
        tau_h = jnp.maximum(atk_b * (1.0 + params["harmonic_attack_lag"] * jnp.sqrt(jnp.maximum(0.0, h - 1.0))), 5e-4)
        # (H, N)
        atk_env = (1.0 - jnp.exp(-age_r[None, :] / tau_h[:, None])) * on_r[None, :]
        phi = 2.0 * jnp.pi * f0_b * age  # phase starts at 0 at onset_s matching _synth_rank_numba
        # (H, N)
        sig_h = (amp_b[:, None] * atk_env) * jnp.sin(h[:, None] * phi[None, :] + ph_b[:, None])
        return jnp.sum(sig_h, axis=0) * started

    y0 = jax.vmap(_render_one_rank, in_axes=(0, 0, 0, 0, None))(f0s, amps, phases0, atk_base, jnp.asarray(0.0, jnp.float32))
    if is_musette:
        oct_m = (midis - 69.0) / 12.0
        scale = jnp.clip(jnp.power(2.0, -params["musette_taper"] * oct_m), 0.45, 1.85)
        det_c = params["detune_cents"] * scale
        f0_p = f0s * jnp.power(2.0, det_c / 1200.0)
        amps_p, _, _ = reed_harmonic_amps_jax(f0_p, midis, p_vals, params, MAX_HARMS_FIT)
        y1 = jax.vmap(_render_one_rank, in_axes=(0, 0, 0, 0, None))(
            f0_p, amps_p, phases1, atk_base * 1.03, params["stagger_s"]
        )
        y = (y0 + params["m_plus_gain"] * y1) / jnp.sqrt(1.0 + params["m_plus_gain"] ** 2)
    else:
        y = y0

    y = y * rel_env
    # Apply exact bilinear body radiator via zero-padded FFT (zero wraparound)
    nfft = 1 << int(math.ceil(math.log2(n_samples + 16384)))
    freqs = jnp.fft.rfftfreq(nfft, 1.0 / float(SR)).astype(jnp.float32)
    H = body_response_jax(freqs, params["hp_hz"], params["lp_hz"], params["f_hz"], params["f_q"], params["f_db"], float(SR), True)
    return apply_freq_response(y, H, nfft)


# ---------------------------------------------------------------------------
# Recording Feature Extraction & Dataset Preparation
# ---------------------------------------------------------------------------

def resample_to_48k(x: np.ndarray, sr: int) -> np.ndarray:
    m = x.mean(axis=1) if x.ndim > 1 else np.asarray(x, dtype=np.float64)
    if sr == SR:
        return m.astype(np.float64)
    if sr == 44100:
        return resample_poly(m, 160, 147).astype(np.float64)
    g = math.gcd(SR, sr)
    return resample_poly(m, SR // g, sr // g).astype(np.float64)


def extract_recording_features(wav_path: Path, midi_pitch: int, *, seg_len_s: float = 1.20, onset_pre_s: float = 0.05) -> dict | None:
    """Load, resample to 48 kHz, onset-align, and measure acoustic targets for one note."""
    raw, sr_in = sf.read(wav_path, always_2d=True)
    m = resample_to_48k(raw, sr_in)
    if len(m) < int(0.8 * SR) or float(np.max(np.abs(m))) < 1e-4:
        return None

    # Envelope (10 ms RMS) to detect onset & offset
    win = int(0.010 * SR)
    env = np.sqrt(np.convolve(m * m, np.ones(win) / win, mode="same") + 1e-18)
    mx = float(np.max(env))
    above = np.flatnonzero(env > 0.12 * mx)
    if len(above) < int(0.4 * SR):
        return None
    on_i = int(above[0])
    off_i = int(above[-1])

    # Back-track onset to 2% of steady level for clean pre-roll alignment
    s0_raw = on_i + int(0.25 * (off_i - on_i))
    s1_raw = on_i + int(0.75 * (off_i - on_i))
    steady_seg = m[s0_raw:s1_raw]
    steady_rms = float(np.sqrt(np.mean(steady_seg * steady_seg) + 1e-20))
    steady_db = float(20.0 * np.log10(steady_rms + 1e-12))

    # Refine true onset sample where 4 ms RMS crosses 4% of steady
    win4 = int(0.004 * SR)
    env4 = np.sqrt(np.convolve(m * m, np.ones(win4) / win4, mode="same") + 1e-18)
    pre_search = max(0, on_i - int(0.12 * SR))
    cross = np.flatnonzero(env4[pre_search : on_i + int(0.05 * SR)] > 0.04 * steady_rms)
    true_on = pre_search + int(cross[0]) if len(cross) else on_i

    # Extract aligned fixed-length window: onset_pre_s before true_on
    n_win = round(seg_len_s * SR)
    pre_n = round(onset_pre_s * SR)
    src_start = true_on - pre_n
    aligned = np.zeros(n_win, dtype=np.float64)
    a_src = max(0, src_start)
    a_dst = max(0, -src_start)
    copy_n = min(len(m) - a_src, n_win - a_dst)
    if copy_n > 0:
        aligned[a_dst : a_dst + copy_n] = m[a_src : a_src + copy_n]
    # Gentle 15 ms cosine fade-out at end of extracted window to avoid click on sustained TinySOL notes
    fade_n = round(0.015 * SR)
    aligned[-fade_n:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_n)))

    # Attack rise time (10% -> 90% of steady)
    atk_env = env4[true_on : min(len(env4), true_on + int(0.45 * SR))]
    i10 = int(np.argmax(atk_env > 0.10 * steady_rms))
    i90 = int(np.argmax(atk_env > 0.90 * steady_rms))
    rise_ms = float(max(1.0, (i90 - i10) / SR * 1000.0))

    # Release decay time (20 dB drop after last -4 dB point)
    tail = env4[max(0, off_i - int(0.25 * SR)) :]
    db_tail = 20.0 * np.log10(tail / (steady_rms + 1e-12) + 1e-12)
    hi_pts = np.flatnonzero(db_tail > -4.0)
    rel_tau_s = np.nan
    if len(hi_pts):
        last_hi = int(hi_pts[-1])
        drop = np.flatnonzero(db_tail[last_hi:] < -24.0)
        if len(drop):
            rel_tau_s = float(drop[0] / SR / (20.0 / 8.686))

    # High-resolution FFT on steady segment
    f_nom = 440.0 * (2.0 ** ((midi_pitch - 69.0) / 12.0))
    nfft = 1 << 18
    w = np.hanning(len(steady_seg))
    spec = np.abs(np.fft.rfft(steady_seg * w, nfft))
    freqs = np.fft.rfftfreq(nfft, 1.0 / SR)
    psd = (spec * spec) * (4.0 / (nfft * float(np.sum(w * w))))

    # Measure primary peak (and optional 2nd musette reed peak) within [-65, +85] cents of f_nom
    # (captures sharp-tuned musette accordions whose M0 sits ~+25c and M+ ~+55c above A440)
    lo = max(1, int(f_nom * 2.0 ** (-65 / 1200) * nfft / SR))
    hi = min(len(spec) - 1, int(f_nom * 2.0 ** (85 / 1200) * nfft / SR))
    band = spec[lo:hi]
    bf = freqs[lo:hi]
    mx_b = float(band.max())
    pks = []
    for i in range(1, len(band) - 1):
        if band[i] > band[i - 1] and band[i] > band[i + 1] and band[i] > 0.22 * mx_b:
            c = float(1200.0 * np.log2(bf[i] / f_nom))
            if not pks or abs(c - pks[-1][0]) > 3.5:
                pks.append((c, float(band[i])))
    if pks:
        # Lowest peak is M0 on 2-reed sharp musette; single peak on dry/cassotto
        cents_m0 = pks[0][0]
        detune_c = (pks[1][0] - pks[0][0]) if len(pks) >= 2 else 0.0
        m_ratio = (pks[1][1] / max(pks[0][1], 1e-12)) if len(pks) >= 2 else 0.0
    else:
        cents_m0 = float(1200.0 * np.log2(bf[int(np.argmax(band))] / f_nom))
        detune_c, m_ratio = 0.0, 0.0

    f_true = f_nom * (2.0 ** (cents_m0 / 1200.0))

    # Measure harmonic levels H1..H32 (integrating around both reeds if musette)
    h_db = np.full(MAX_HARMS_FIT, -120.0, dtype=np.float64)
    h_valid = np.zeros(MAX_HARMS_FIT, dtype=np.float64)
    cluster_c = 42.0 if detune_c > 3.0 else 24.0
    for hk in range(1, MAX_HARMS_FIT + 1):
        fc = f_true * (2.0 ** (0.5 * detune_c / 1200.0)) * hk
        if fc > 14000.0:
            break
        hw = max(fc * (2.0 ** (cluster_c / 1200.0) - 1.0), 2.5)
        near = np.abs(freqs - fc) < hw
        beside = (np.abs(freqs - fc) > 2.0 * hw) & (np.abs(freqs - fc) < min(5.0 * hw, 0.44 * f_true))
        noise = float(np.median(psd[beside])) if beside.any() else 0.0
        pow_h = max(float(np.sum(psd[near])) - int(np.sum(near)) * noise * 1.4, 1e-18)
        h_db[hk - 1] = 10.0 * np.log10(pow_h)
        h_valid[hk - 1] = 1.0

    # 30th-percentile inter-partial air noise floor (dB re tone RMS)
    valley_p = []
    for hk in range(1, 10):
        fa = f_true * (hk + 0.25)
        fb = f_true * (hk + 0.75)
        if fb > 10000.0:
            break
        vm = (freqs >= fa) & (freqs <= fb)
        if np.any(vm):
            valley_p.append(float(np.percentile(psd[vm], 30)) * (fb - fa) / max(freqs[1], 1e-6))
    air_ratio = math.sqrt(sum(valley_p) / max(steady_rms ** 2, 1e-18)) if valley_p else 0.003

    # Brightness proxy (1.2-6.5 kHz share of 50-12000 Hz)
    p_hi = float(np.sum(psd[(freqs >= 1200.0) & (freqs <= 6500.0)]))
    p_tot = float(np.sum(psd[(freqs >= 50.0) & (freqs <= 12000.0)]))
    bright_db = float(10.0 * np.log10((p_hi + 1e-24) / (p_tot + 1e-24)))

    return dict(
        path=str(wav_path),
        midi=int(midi_pitch),
        f0=float(f_true),
        cents_m0=float(cents_m0),
        detune_c=float(detune_c),
        m_ratio=float(m_ratio),
        steady_db=steady_db,
        bright_db=bright_db,
        rise_ms=rise_ms,
        rel_tau_s=float(rel_tau_s) if np.isfinite(rel_tau_s) else None,
        air_ratio=float(np.clip(air_ratio, 5e-4, 0.08)),
        h_db=h_db,
        h_valid=h_valid,
        aligned=aligned,
        steady_seg=steady_seg,
        duration_s=float(min(seg_len_s - onset_pre_s - 0.03, (off_i - true_on) / SR)),
    )


def load_tinysol_datasets(ts_dir: Path):
    """Curate TinySOL Open-Grille (brightest) and Cassotto (darkest) across MIDI 42..88 x pp/mf/ff."""
    meta = [
        r for r in csv.DictReader((ts_dir / "TinySOL_metadata.csv").open())
        if r["Instrument (abbr.)"] == "Acc"
        and r["Needed digital retuning"] == "FALSE"
        and r["Dynamics"] in ("pp", "mf", "ff")
    ]
    by_md: dict[tuple[int, str], list[dict]] = {}
    for r in meta:
        m = int(r["Pitch ID"])
        if not (42 <= m <= 88):
            continue
        wav = ts_dir / r["Path"]
        if not wav.exists():
            continue
        feat = extract_recording_features(wav, m, seg_len_s=1.20, onset_pre_s=0.05)
        if feat is not None:
            feat["dyn"] = r["Dynamics"]
            feat["inst"] = r["Instance ID"]
            by_md.setdefault((m, r["Dynamics"]), []).append(feat)

    pitches = sorted(m for m in range(42, 89) if all(len(by_md.get((m, d), [])) >= 2 for d in ("pp", "mf", "ff")))
    held_pitches = {p for i, p in enumerate(pitches) if i % 3 == 2}  # 32.6% held out!

    open_train, open_held = [], []
    cas_train, cas_held = [], []
    for m in pitches:
        is_held = m in held_pitches
        for d in ("pp", "mf", "ff"):
            ranked = sorted(by_md[(m, d)], key=lambda x: x["bright_db"])
            cas_row = ranked[0]
            open_row = ranked[-1]
            if is_held:
                open_held.append(open_row)
                cas_held.append(cas_row)
            else:
                open_train.append(open_row)
                cas_train.append(cas_row)
    return (open_train, open_held), (cas_train, cas_held), pitches, sorted(held_pitches)


def load_freepats_dataset(fp_dir: Path):
    """Load FreePats Button Accordion HN (CC0 1.0) 2-reed wet musette + release samples."""
    sfz = (fp_dir / "PRESET Button Accordion HN tuned.sfz").read_text()
    entries = re.findall(r"sample=(Button Accordion HN [^\n]+?\.flac)\s+pitch_keycenter=(\d+)", sfz)
    held_midis = {50, 57, 60, 66, 69, 74}  # 6 of 17 pitches = 35.3% held out across full compass!
    train, held = [], []
    rel_taus = []
    for fname, kc in entries:
        midi = int(kc)
        feat = extract_recording_features(fp_dir / fname, midi, seg_len_s=1.20, onset_pre_s=0.05)
        if feat is None:
            continue
        feat["dyn"] = "mf"
        # Check release file in rel/ for training pitches only
        if midi not in held_midis:
            rel_path = fp_dir / "rel" / fname.replace(".flac", "_rel.flac")
            if rel_path.exists():
                rx, rsr = sf.read(rel_path, always_2d=True)
                rm = resample_to_48k(rx, rsr)
                w = int(0.005 * SR)
                renv = np.sqrt(np.convolve(rm * rm, np.ones(w) / w, mode="same") + 1e-18)
                pk_i = int(np.argmax(renv))
                rdb = 20.0 * np.log10(renv[pk_i:] / (renv[pk_i] + 1e-12) + 1e-12)
                drop = np.flatnonzero(rdb < -20.0)
                if len(drop):
                    rel_taus.append(float(drop[0] / SR / (20.0 / 8.686)))
        if midi in held_midis:
            held.append(feat)
        else:
            train.append(feat)
    return train, held, float(np.median(rel_taus)) if rel_taus else 0.042


# ---------------------------------------------------------------------------
# Differentiable GPU Fitting Stages (Stage 1 Analytic + Stage 2 Waveform STFT)
# ---------------------------------------------------------------------------

def fit_corpus_gpu(
    train_rows: list[dict],
    *,
    name: str,
    multi_dyn: bool,
    is_musette: bool,
    stage1_starts: int = 4,
    stage1_steps: int = 1200,
    stage2_steps: int = 400,
    default_rel_s: float = 0.040,
) -> tuple[dict, dict]:
    """Two-stage JAX GPU fit: analytic partial+body global fit -> waveform STFT+envelope polish."""
    t0 = time.perf_counter()
    dyn_map = {"pp": 0, "mf": 1, "ff": 2}
    midis = jnp.asarray([r["midi"] for r in train_rows], jnp.float32)
    f0s = jnp.asarray([r["f0"] for r in train_rows], jnp.float32)
    dyn_idx = jnp.asarray([dyn_map[r["dyn"]] for r in train_rows], jnp.int32)
    seen_db = jnp.asarray(np.stack([r["h_db"] for r in train_rows]), jnp.float32)
    valid = jnp.asarray(np.stack([r["h_valid"] for r in train_rows]), jnp.float32)
    steady_db = jnp.asarray([r["steady_db"] for r in train_rows], jnp.float32)

    # Mask partials > -48 dB re strongest partial of each note
    max_h = jnp.max(jnp.where(valid > 0.5, seen_db, -120.0), axis=-1, keepdims=True)
    rel_seen = seen_db - max_h
    weights = jnp.where((valid > 0.5) & (rel_seen > -48.0), jnp.clip(1.0 + rel_seen / 60.0, 0.12, 1.0), 0.0)
    w_sum = jnp.sum(weights) + 1e-8

    # Empirical musette init on training set only
    det_init, taper_init, m_plus_init = 21.5, 0.32, 0.90
    if is_musette:
        pairs = [(r["midi"], r["detune_c"]) for r in train_rows if r["detune_c"] > 4.0]
        if len(pairs) >= 4:
            ms = np.array([p[0] for p in pairs], dtype=np.float64)
            ds = np.array([p[1] for p in pairs], dtype=np.float64)
            slope, intercept = np.polyfit((ms - 69.0) / 12.0, np.log2(ds), 1)
            det_init = float(np.clip(2.0 ** intercept, 10.0, 30.0))
            taper_init = float(np.clip(-slope, 0.05, 0.75))
        ratios = [r["m_ratio"] for r in train_rows if 0.25 < r["m_ratio"] < 2.0]
        if len(ratios) >= 4:
            m_plus_init = float(np.clip(np.median(ratios), 0.55, 1.10))

    def _p_for_rows(params, d_idx):
        if not multi_dyn:
            return jnp.full(d_idx.shape, P_REF, jnp.float32)
        table = jnp.stack([params["p_pp"], jnp.asarray(P_REF, jnp.float32), params["p_ff"]])
        return table[d_idx]

    def stage1_loss(raw):
        p = unpack_params(raw, multi_dyn=multi_dyn, is_musette=is_musette)
        p_vals = _p_for_rows(p, dyn_idx)
        amps, fh, _ = reed_harmonic_amps_jax(f0s, midis, p_vals, p, MAX_HARMS_FIT)
        H = body_response_jax(fh, p["hp_hz"], p["lp_hz"], p["f_hz"], p["f_q"], p["f_db"], float(SR), True)
        pred_lin = amps * jnp.abs(H)
        pred_db = 20.0 * jnp.log10(pred_lin + 1e-9) + p["g0_db"]

        # Per-note shape residual (mean-removed by weight^4 matching reed_organ_fit.py)
        diff = (seen_db - pred_db) * (weights > 0.0)
        w4 = jnp.power(weights, 4.0)
        shift = jnp.sum(w4 * diff, axis=-1, keepdims=True) / (jnp.sum(w4, axis=-1, keepdims=True) + 1e-8)
        r_shape = diff - shift
        # Smooth Huber loss (delta = 4 dB)
        huber_shape = jnp.sum(weights * 16.0 * (jnp.sqrt(1.0 + (r_shape / 4.0) ** 2) - 1.0)) / w_sum

        # Overall per-note loudness residual (critical for multi-dynamic pp/mf/ff and compass!)
        pred_tot_db = 10.0 * jnp.log10(jnp.sum(pred_lin * pred_lin * 0.5, axis=-1) + 1e-12) + p["g0_db"]
        if multi_dyn:
            lvl_err = steady_db - pred_tot_db
            lvl_err = lvl_err - jnp.mean(lvl_err)
            huber_lvl = jnp.mean(9.0 * (jnp.sqrt(1.0 + (lvl_err / 3.0) ** 2) - 1.0))
        else:
            huber_lvl = jnp.asarray(0.0, jnp.float32)

        # Gentle regularization on formant gains & extreme Qs
        reg = 0.04 * jnp.mean((p["f_db"] / 12.0) ** 2) + 0.01 * jnp.mean(jnp.log(p["f_q"] / 1.4) ** 2)
        return huber_shape + 0.45 * huber_lvl + reg

    # Multi-start Stage 1 Adam
    best_raw, best_s1 = None, float("inf")
    val_grad_s1 = jax.jit(jax.value_and_grad(stage1_loss))
    for s in range(stage1_starts):
        raw = init_raw_params(
            100 + s,
            multi_dyn=multi_dyn,
            is_musette=is_musette,
            detune_init=det_init,
            taper_init=taper_init,
            m_plus_init=m_plus_init,
        )
        sched = optax.cosine_decay_schedule(0.04, decay_steps=stage1_steps, alpha=0.05)
        tx = optax.chain(optax.clip_by_global_norm(5.0), optax.adam(sched))
        opt_state = tx.init(raw)
        cur_best, cur_raw = float("inf"), raw
        for step in range(1, stage1_steps + 1):
            val, grads = val_grad_s1(raw)
            vf = float(val)
            if math.isfinite(vf) and vf < cur_best:
                cur_best, cur_raw = vf, raw
            upd, opt_state = tx.update(grads, opt_state, raw)
            raw = optax.apply_updates(raw, upd)
        if cur_best < best_s1:
            best_s1, best_raw = cur_best, cur_raw
    print(f"[accordion_fit:{name}] Stage 1 ({stage1_starts}x{stage1_steps} steps): loss={best_s1:.4f}", flush=True)

    # Measure training-set pitch-pressure droop, release time, voicing scatter & air floor
    rel_vals = [(r["midi"], r["rel_tau_s"]) for r in train_rows if r["rel_tau_s"] is not None and 0.005 < r["rel_tau_s"] < 0.25]
    if len(rel_vals) >= 6:
        rms_m = np.array([v[0] for v in rel_vals])
        rms_t = np.array([v[1] for v in rel_vals])
        f_r = 440.0 * 2.0 ** ((rms_m - 69.0) / 12.0)
        sl_r, ic_r = np.polyfit(np.log(261.63 / f_r), np.log(rms_t), 1)
        rel_s_fit = float(np.clip(np.exp(ic_r), 0.015, 0.085))
        rel_kp_fit = float(np.clip(sl_r, 0.0, 0.65))
    else:
        rel_s_fit, rel_kp_fit = default_rel_s, 0.25

    # Stage 2: Exact 48 kHz Waveform Multi-Scale STFT + Envelope + Slow-Beating Polish
    # Subsample balanced batch (<=27 notes for fast T4 VRAM & speed; all 12 for FreePats)
    if len(train_rows) > 27:
        by_m: dict[int, list[dict]] = {}
        for r in train_rows:
            by_m.setdefault(r["midi"], []).append(r)
        um = sorted(by_m)
        pick_idx = np.linspace(0, len(um) - 1, 9).round().astype(int)
        sub_rows = [r for i in pick_idx for r in by_m[um[i]]]
    else:
        sub_rows = train_rows

    n_samp = len(sub_rows[0]["aligned"])
    sub_midis = jnp.asarray([r["midi"] for r in sub_rows], jnp.float32)
    sub_f0s = jnp.asarray([r["f0"] for r in sub_rows], jnp.float32)
    sub_dyn = jnp.asarray([dyn_map[r["dyn"]] for r in sub_rows], jnp.int32)
    sub_durs = jnp.asarray([max(0.75, min(1.12, r["duration_s"])) for r in sub_rows], jnp.float32)
    # Normalize each target clip to unit steady RMS for scale-invariant STFT + envelope comparison
    tgt_wavs = np.stack([r["aligned"] / (np.sqrt(np.mean(r["aligned"][int(0.25 * SR):int(0.95 * SR)] ** 2)) + 1e-9) for r in sub_rows])
    tgt_j = jnp.asarray(tgt_wavs, jnp.float32)

    rng_ph = np.random.default_rng(777)
    ph0 = jnp.asarray(rng_ph.uniform(0.0, 2.0 * math.pi, (len(sub_rows), MAX_HARMS_FIT)), jnp.float32)
    ph1 = jnp.asarray(rng_ph.uniform(0.0, 2.0 * math.pi, (len(sub_rows), MAX_HARMS_FIT)), jnp.float32)

    def _time_avg_stft_loss(pred_w, tgt_w, fft_sizes=(512, 1024, 2048, 4096)):
        """Beat-phase-invariant A-weighted multi-scale steady-state spectral magnitude loss."""
        total = jnp.asarray(0.0, dtype=pred_w.dtype)
        for n_fft in fft_sizes:
            hop = n_fft // 4
            mp = jnp.sqrt(jnp.mean(stft_mag_jax(pred_w, n_fft, hop) ** 2, axis=-2) + 1e-12)
            mt = jnp.sqrt(jnp.mean(stft_mag_jax(tgt_w, n_fft, hop) ** 2, axis=-2) + 1e-12)
            freqs = jnp.fft.rfftfreq(n_fft, 1.0 / float(SR)).astype(pred_w.dtype)
            mask = ((freqs >= 80.0) & (freqs <= 12000.0)).astype(pred_w.dtype)
            w = a_weight_linear(freqs).astype(pred_w.dtype) * mask
            mp_w = mp * w
            mt_w = mt * w
            sc = jnp.linalg.norm(mt_w - mp_w, axis=-1) / (jnp.linalg.norm(mt_w, axis=-1) + 1e-7)
            log_l1 = jnp.mean(
                jnp.abs(jnp.log(mp + 1e-5) - jnp.log(mt + 1e-5)) * mask,
                axis=-1,
            ) / (jnp.mean(mask) + 1e-7)
            total = total + sc + log_l1
        return total / len(fft_sizes)

    def stage2_loss(raw):
        p = unpack_params(raw, multi_dyn=multi_dyn, is_musette=is_musette)
        p_vals = _p_for_rows(p, sub_dyn)
        pred = synth_note_batch_jax(
            sub_midis,
            sub_f0s,
            p_vals,
            ph0,
            ph1,
            p,
            n_samples=n_samp,
            onset_s=0.05,
            duration_s=sub_durs,
            is_musette=is_musette,
            release_s=rel_s_fit,
            release_kp=rel_kp_fit,
        )
        # Normalize predicted note on steady window to match target scale
        p_rms = jnp.sqrt(jnp.mean(pred[:, int(0.25 * SR):int(0.95 * SR)] ** 2, axis=-1, keepdims=True) + 1e-12)
        pred_n = pred / p_rms

        if is_musette:
            # Beat-phase-invariant steady spectral match + onset speech + per-partial slow beating spectrum
            l_steady = jnp.mean(_time_avg_stft_loss(pred_n[:, int(0.18 * SR):int(1.08 * SR)], tgt_j[:, int(0.18 * SR):int(1.08 * SR)]))
            l_onset_stft = jnp.mean(
                multi_scale_stft_loss(
                    pred_n[:, int(0.04 * SR):int(0.22 * SR)],
                    tgt_j[:, int(0.04 * SR):int(0.22 * SR)],
                    fft_sizes=(256, 512, 1024),
                    sr=float(SR),
                    a_weighted=True,
                    fmin=80.0,
                    fmax=12000.0,
                )
            )
            l_env = jnp.mean(
                envelope_and_mod_loss(
                    pred_n[:, :int(0.22 * SR)],
                    tgt_j[:, :int(0.22 * SR)],
                    sr=float(SR),
                    hop=240,
                )
            )
            def _mod_one(pr_w, tg_w, f0_i):
                return slow_modulation_loss_jax(
                    pr_w[int(0.18 * SR):int(1.10 * SR)],
                    tg_w[int(0.18 * SR):int(1.10 * SR)],
                    f0_i,
                    sr=float(SR),
                    n_partials=6,
                    hop=480,
                    n_fft=2048,
                )
            l_beat = jnp.mean(jax.vmap(_mod_one)(pred_n, tgt_j, sub_f0s))
            return l_steady + 0.35 * l_onset_stft + 0.35 * l_env + 0.85 * l_beat + 0.45 * stage1_loss(raw)

        l_stft = jnp.mean(
            multi_scale_stft_loss(
                pred_n[:, int(0.05 * SR):int(1.10 * SR)],
                tgt_j[:, int(0.05 * SR):int(1.10 * SR)],
                fft_sizes=(512, 1024, 2048, 4096),
                sr=float(SR),
                a_weighted=True,
                fmin=80.0,
                fmax=12000.0,
            )
        )
        # Onset speech envelope loss on first 0.45 s
        l_env = jnp.mean(
            envelope_and_mod_loss(
                pred_n[:, :int(0.45 * SR)],
                tgt_j[:, :int(0.45 * SR)],
                sr=float(SR),
                hop=240,
            )
        )
        return l_stft + 0.45 * l_env + 0.35 * stage1_loss(raw)

    val_grad_s2 = jax.jit(jax.value_and_grad(stage2_loss))
    sched2 = optax.cosine_decay_schedule(0.015, decay_steps=stage2_steps, alpha=0.05)
    tx2 = optax.chain(optax.clip_by_global_norm(4.0), optax.adam(sched2))
    raw2 = best_raw
    opt_state2 = tx2.init(raw2)
    best_s2, best_raw2 = float("inf"), raw2
    for step in range(1, stage2_steps + 1):
        val, grads = val_grad_s2(raw2)
        vf = float(val)
        if math.isfinite(vf) and vf < best_s2:
            best_s2, best_raw2 = vf, raw2
        upd, opt_state2 = tx2.update(grads, opt_state2, raw2)
        raw2 = optax.apply_updates(raw2, upd)
        if step in (1, 100, 200, 300, stage2_steps):
            print(f"[accordion_fit:{name}] Stage 2 step {step:3d}/{stage2_steps}: loss={vf:.4f} (best={best_s2:.4f})", flush=True)

    fitted = {k: (np.asarray(v, dtype=np.float64).tolist() if np.ndim(v) > 0 else float(v))
              for k, v in unpack_params(best_raw2, multi_dyn=multi_dyn, is_musette=is_musette).items()}

    # Secondary physical parameters extracted strictly from train_rows
    # 1. Pitch-pressure droop (cents from pp to ff vs pitch)
    droop_c, droop_kp = -3.8, 0.65
    if multi_dyn:
        by_m_dyn = {}
        for r in train_rows:
            by_m_dyn.setdefault(r["midi"], {})[r["dyn"]] = r["cents_m0"]
        pts = []
        for m, dd in by_m_dyn.items():
            if "pp" in dd and "ff" in dd:
                dc = dd["ff"] - dd["pp"]
                if -18.0 < dc < 2.0:
                    pts.append((m, dc))
        if len(pts) >= 5:
            p_span = max(0.3, fitted["p_ff"] - fitted["p_pp"])
            # Negative slope: droop per unit pressure at C4
            c_per_p = np.array([dc / p_span for _, dc in pts])
            f_pts = np.array([440.0 * 2.0 ** ((m - 69.0) / 12.0) for m, _ in pts])
            # Robust median droop at mid compass + power law on magnitude
            droop_c = float(np.clip(np.median(c_per_p), -12.0, -0.8))
            neg_mask = c_per_p < -0.5
            if np.sum(neg_mask) >= 5:
                sl, _ = np.polyfit(np.log(261.63 / f_pts[neg_mask]), np.log(-c_per_p[neg_mask]), 1)
                droop_kp = float(np.clip(sl, 0.1, 1.1))

    # 2. Neighboring-key voicing scatter (ripple_db) on training residuals
    p_j = unpack_params(best_raw2, multi_dyn=multi_dyn, is_musette=is_musette)
    amps_tr, fh_tr, _ = reed_harmonic_amps_jax(f0s, midis, _p_for_rows(p_j, dyn_idx), p_j, MAX_HARMS_FIT)
    H_tr = body_response_jax(fh_tr, p_j["hp_hz"], p_j["lp_hz"], p_j["f_hz"], p_j["f_q"], p_j["f_db"], float(SR), True)
    pred_tr_db = np.asarray(20.0 * np.log10(amps_tr * jnp.abs(H_tr) + 1e-9) + p_j["g0_db"])
    seen_np = np.asarray(seen_db)
    w_np = np.asarray(weights)
    r_np = np.where(w_np > 0, seen_np - pred_tr_db, np.nan)
    r_np -= np.nanmedian(r_np, axis=1, keepdims=True)
    mad_db = float(1.4826 * np.nanmedian(np.abs(r_np))) if np.any(np.isfinite(r_np)) else 2.5
    ripple_db = float(np.clip(mad_db * 0.85, 0.8, 4.5))
    air_gain = float(np.clip(np.median([r["air_ratio"] for r in train_rows]) * 0.18, 0.0008, 0.008))

    fitted.update(
        release_s=rel_s_fit,
        release_key_power=rel_kp_fit,
        pitch_droop_cents=droop_c,
        pitch_droop_key_power=droop_kp,
        ripple_db=ripple_db,
        air_gain=air_gain,
    )
    meta = dict(
        stage1_loss=round(best_s1, 4),
        stage2_loss=round(best_s2, 4),
        wall_s=round(time.perf_counter() - t0, 2),
        n_train=len(train_rows),
    )
    return fitted, meta


# ---------------------------------------------------------------------------
# Preset Assembly (dry, cassotto, musette, default Cairo akordiyon)
# ---------------------------------------------------------------------------

def build_preset_dict(fitted: dict, *, is_musette: bool, cairo_detune_cents: float | None = None, seed: int = 1973) -> dict:
    """Build a complete validated accordion preset dictionary from fitted parameters."""
    p_pp = float(fitted.get("p_pp", 0.30))
    p_ff = float(fitted.get("p_ff", 1.22))
    # Map MIDI vel 32 -> p_pp, 78 -> P_REF=0.72, 114 -> p_ff smoothly
    vel_min = float(np.clip(p_pp * 0.65, 0.12, 0.35))
    vel_max = float(np.clip(p_ff * 1.05, 1.05, 1.60))
    # Solve (78/127)^gamma = (P_REF - vel_min) / (vel_max - vel_min)
    target_u = np.clip((P_REF - vel_min) / max(vel_max - vel_min, 0.1), 0.15, 0.85)
    vel_gamma = float(np.clip(math.log(target_u) / math.log(78.0 / 127.0), 0.55, 2.2))

    base_rank = dict(
        semitones=0.0,
        gain=1.0,
        detune_cents=0.0,
        musette_taper=float(fitted.get("musette_taper", 0.32)),
        rolloff=round(float(fitted["rolloff"]), 4),
        even_scale=round(float(fitted["even_scale"]), 4),
        h2_scale=round(float(fitted["h2_scale"]), 4),
        cutoff_hz=round(float(fitted["cutoff_hz"]), 1),
        max_harmonics=44,
        attack_mult=1.0,
        stagger_s=0.0,
    )

    if is_musette or cairo_detune_cents is not None:
        m_gain = float(fitted.get("m_plus_gain", 0.88))
        norm_g = 1.0 / math.sqrt(1.0 + m_gain * m_gain)
        det = float(cairo_detune_cents if cairo_detune_cents is not None else fitted.get("detune_cents", 21.0))
        taper = float(fitted.get("musette_taper", 0.32))
        stag = float(fitted.get("stagger_s", 0.0035))
        r0 = {**base_rank, "gain": round(norm_g, 4), "detune_cents": 0.0, "musette_taper": round(taper, 4)}
        r1 = {
            **base_rank,
            "gain": round(m_gain * norm_g, 4),
            "detune_cents": round(det, 3),
            "musette_taper": round(taper, 4),
            "max_harmonics": 36,
            "attack_mult": 1.03,
            "stagger_s": round(stag, 5),
        }
        ranks = [r0, r1]
    else:
        ranks = [base_rank]

    return {
        "engine": {
            "sample_rate": SR,
            "seed": seed,
            "a4_hz": 440.0,
            "output_gain": 0.55,
            "tail_seconds": 1.0,
        },
        "voice": {
            "attack_s": round(float(fitted["attack_s"]), 5),
            "attack_key_power": round(float(fitted["attack_key_power"]), 4),
            "attack_pressure_power": round(float(fitted.get("attack_pressure_power", 0.25)), 4),
            "harmonic_attack_lag": round(float(fitted["harmonic_attack_lag"]), 4),
            "release_s": round(float(fitted["release_s"]), 5),
            "release_key_power": round(float(fitted["release_key_power"]), 4),
            "legato_crisp": 0.45,
            "vel_min_pressure": round(vel_min, 4),
            "vel_max_pressure": round(vel_max, 4),
            "vel_gamma": round(vel_gamma, 4),
            "amp_pressure_power": round(float(fitted["amp_pressure_power"]), 4),
            "level_tilt_db": round(float(fitted["level_tilt_db"]), 4),
            "pitch_droop_cents": round(float(fitted["pitch_droop_cents"]), 3),
            "pitch_droop_key_power": round(float(fitted["pitch_droop_key_power"]), 4),
            "bellows_smooth_s": 0.018,
            "bellows_hz": 0.44,
            "bellows_depth": 0.022,
            "chest_sag": 0.020,
            "shake_hz": 6.0,
            "shake_depth": 0.0,
            "shake_max_depth": 0.34,
            "stereo_width": 0.24,
            "tuning_scatter_cents": 1.1,
            "ripple_db": round(float(fitted["ripple_db"]), 3),
            "note_scale": 0.24,
            "key_tilt": round(float(fitted["key_tilt"]), 4),
            "pressure_rolloff": round(float(fitted["pressure_rolloff"]), 4),
            "pressure_even": round(float(fitted["pressure_even"]), 4),
            "pressure_h2": round(float(fitted["pressure_h2"]), 4),
            "pressure_cutoff": round(float(fitted["pressure_cutoff"]), 4),
            "ranks": ranks,
        },
        "body": {
            "highpass_hz": round(float(fitted["hp_hz"]), 2),
            "lowpass_hz": round(float(fitted["lp_hz"]), 1),
            "formant_hz": [round(float(x), 1) for x in fitted["f_hz"]],
            "formant_q": [round(float(x), 3) for x in fitted["f_q"]],
            "formant_db": [round(float(x), 3) for x in fitted["f_db"]],
            "chamber_drive": 0.42,
            "chamber_asym": 0.05,
            "er_mix": 0.14,
            "er_lp_hz": 2800.0 if float(fitted["lp_hz"]) > 4500.0 else 2000.0,
            "er_size": 0.72,
        },
        "mechanics": {
            "air_gain": round(float(fitted["air_gain"]), 5),
            "air_lo_hz": 380.0,
            "air_hi_hz": 4400.0,
            "click_gain": 0.0055,
            "click_decay_s": 0.0075,
            "click_lo_hz": 280.0,
            "click_hi_hz": 2200.0,
        },
    }


def calibrate_output_gain(cfg: dict) -> dict:
    """Set clean non-clipping output_gain so a 5-note ff chord peaks around ~0.58."""
    c = copy.deepcopy(cfg)
    c["engine"]["output_gain"] = 1.0
    chord = [{"pitch": p, "velocity": 120, "time": 0.05, "off": 0.65} for p in (50, 57, 62, 65, 69)]
    y = accordion.render(chord, 0.9, c)
    pk = float(np.max(np.abs(y)))
    if pk > 1e-6:
        c["engine"]["output_gain"] = round(float(np.clip(0.55 / pk, 0.05, 3.0)), 4)
    return c


# ---------------------------------------------------------------------------
# Parity Check (JAX Twin vs Numba 48 kHz Runtime)
# ---------------------------------------------------------------------------

def verify_runtime_parity(cfg: dict, fitted: dict, *, is_musette: bool) -> dict:
    """Verify exact numerical parity between JAX twin and Numba 48 kHz runtime on the serialized preset."""
    c_clean = copy.deepcopy(cfg)
    c_clean["engine"]["output_gain"] = 1.0
    c_clean["body"]["chamber_drive"] = 0.0
    c_clean["voice"]["pitch_droop_cents"] = 0.0
    c_clean["voice"]["note_scale"] = 1.0
    for rk in c_clean["voice"]["ranks"]:
        rk["max_harmonics"] = MAX_HARMS_FIT

    v = c_clean["voice"]
    b = c_clean["body"]
    r0 = v["ranks"][0]
    p_j = dict(
        rolloff=jnp.asarray(r0["rolloff"], jnp.float32),
        even_scale=jnp.asarray(r0["even_scale"], jnp.float32),
        h2_scale=jnp.asarray(r0["h2_scale"], jnp.float32),
        cutoff_hz=jnp.asarray(r0["cutoff_hz"], jnp.float32),
        key_tilt=jnp.asarray(v["key_tilt"], jnp.float32),
        level_tilt_db=jnp.asarray(v["level_tilt_db"], jnp.float32),
        hp_hz=jnp.asarray(b["highpass_hz"], jnp.float32),
        lp_hz=jnp.asarray(b["lowpass_hz"], jnp.float32),
        f_hz=jnp.asarray(b["formant_hz"], jnp.float32),
        f_q=jnp.asarray(b["formant_q"], jnp.float32),
        f_db=jnp.asarray(b["formant_db"], jnp.float32),
        attack_s=jnp.asarray(v["attack_s"], jnp.float32),
        attack_key_power=jnp.asarray(v["attack_key_power"], jnp.float32),
        harmonic_attack_lag=jnp.asarray(v["harmonic_attack_lag"], jnp.float32),
        pressure_rolloff=jnp.asarray(v["pressure_rolloff"], jnp.float32),
        pressure_even=jnp.asarray(v["pressure_even"], jnp.float32),
        pressure_h2=jnp.asarray(v["pressure_h2"], jnp.float32),
        pressure_cutoff=jnp.asarray(v["pressure_cutoff"], jnp.float32),
        amp_pressure_power=jnp.asarray(v["amp_pressure_power"], jnp.float32),
        attack_pressure_power=jnp.asarray(v["attack_pressure_power"], jnp.float32),
    )
    if is_musette and len(v["ranks"]) >= 2:
        r1 = v["ranks"][1]
        p_j.update(
            detune_cents=jnp.asarray(r1["detune_cents"], jnp.float32),
            musette_taper=jnp.asarray(r1["musette_taper"], jnp.float32),
            m_plus_gain=jnp.asarray(r1["gain"] / max(r0["gain"], 1e-9), jnp.float32),
            stagger_s=jnp.asarray(r1["stagger_s"], jnp.float32),
        )

    test_midis = [50, 60, 72]
    n_samp = round(1.0 * SR)

    # Extract exact deterministic phases used by render_single_note_mono for each test note
    ph0_list, ph1_list = [], []
    numba_wavs = []
    for m in test_midis:
        rs0 = np.random.default_rng([c_clean["engine"]["seed"], 5171, 0, m])
        ph0_list.append(rs0.uniform(0.0, 2.0 * math.pi, MAX_HARMS_FIT))
        rs1 = np.random.default_rng([c_clean["engine"]["seed"], 5171, 1, m])
        ph1_list.append(rs1.uniform(0.0, 2.0 * math.pi, MAX_HARMS_FIT))
        y_nb = accordion.render_single_note_mono(
            m, P_REF, 0.80, 1.0, c_clean,
            onset_s=0.05, include_mechanics=False, include_ripple=False, include_scatter=False,
        )
        numba_wavs.append(y_nb)

    f0s = jnp.asarray([440.0 * 2.0 ** ((m - 69.0) / 12.0) for m in test_midis], jnp.float32)
    y_jax = np.asarray(
        synth_note_batch_jax(
            jnp.asarray(test_midis, jnp.float32),
            f0s,
            jnp.full((len(test_midis),), P_REF, jnp.float32),
            jnp.asarray(np.stack(ph0_list), jnp.float32),
            jnp.asarray(np.stack(ph1_list), jnp.float32),
            p_j,
            n_samples=n_samp,
            onset_s=0.05,
            duration_s=0.80,
            is_musette=is_musette,
            release_s=float(c_clean["voice"]["release_s"]),
            release_kp=float(c_clean["voice"]["release_key_power"]),
        ),
        dtype=np.float64,
    )

    rel_rms_errs, spec_errs_db, corrs = [], [], []
    for y_nb, y_jx in zip(numba_wavs, y_jax):
        err = float(np.sqrt(np.mean((y_nb - y_jx) ** 2)) / (np.sqrt(np.mean(y_nb ** 2)) + 1e-12))
        rel_rms_errs.append(err)
        c_val = float(np.dot(y_nb, y_jx) / (np.linalg.norm(y_nb) * np.linalg.norm(y_jx) + 1e-12))
        corrs.append(c_val)
        _, s_nb = third_octave_spectrum(y_nb[int(0.15 * SR):int(0.80 * SR)])
        _, s_jx = third_octave_spectrum(y_jx[int(0.15 * SR):int(0.80 * SR)])
        active = s_nb >= (np.max(s_nb) - 60.0)
        spec_errs_db.append(float(np.sqrt(np.mean((s_nb[active] - s_jx[active]) ** 2))))

    return dict(
        max_rel_waveform_rms=round(float(max(rel_rms_errs)), 6),
        min_waveform_corr=round(float(min(corrs)), 6),
        max_third_octave_rmse_db=round(float(max(spec_errs_db)), 5),
        pass_parity=bool(max(rel_rms_errs) < 0.01 and max(spec_errs_db) < 0.25),
    )


# ---------------------------------------------------------------------------
# Held-Out Acoustic Evaluation (1/3-Octave, Harmonics, ERB, Attack, Beating, Pitch)
# ---------------------------------------------------------------------------

def third_octave_spectrum(x: np.ndarray, sr: int = SR, lo_hz: float = 100.0, hi_hz: float = 12500.0):
    m = x.mean(axis=1) if x.ndim > 1 else np.asarray(x, dtype=np.float64)
    nperseg = min(8192, len(m))
    f, pxx = welch(m, fs=sr, window="hann", nperseg=nperseg, noverlap=nperseg // 2)
    centers, levels = [], []
    for k in range(-12, 13):
        fc = 1000.0 * (2.0 ** (k / 3.0))
        fl, fh = fc / (2.0 ** (1.0 / 6.0)), fc * (2.0 ** (1.0 / 6.0))
        if fl < lo_hz or fh > hi_hz:
            continue
        mask = (f >= fl) & (f < fh)
        if not np.any(mask):
            continue
        pw = float(np.trapezoid(pxx[mask], f[mask])) if np.sum(mask) > 1 else float(pxx[mask][0] * sr / nperseg)
        centers.append(fc)
        levels.append(10.0 * math.log10(max(pw, 1e-18)))
    return np.array(centers), np.array(levels)


def evaluate_held_out(held_rows: list[dict], cfg: dict, fitted: dict, *, label: str, multi_dyn: bool) -> dict:
    """Evaluate loudness-matched (-23 LUFS) held-out Real vs Model metrics."""
    meter = pyln.Meter(SR)
    vel_map = {"pp": 32, "mf": 78, "ff": 114}
    oct_rmses, harm_rmses, erb_dists, atk_errs_ms = [], [], [], []
    real_blocks_list, mod_blocks_list = [], []
    mod_real_list, mod_mod_list = [], []
    lufs_diffs = []
    real_specs, mod_specs = [], []
    dyn_stats = {"pp": [], "mf": [], "ff": []}

    for row in held_rows:
        m = row["midi"]
        dyn = row["dyn"]
        dur = min(1.05, max(0.75, row["duration_s"]))
        # Match recorded A4 reference for fair A/B spectrum alignment on FreePats (+6c A442)
        c_eval = copy.deepcopy(cfg)
        c_eval["engine"]["a4_hz"] = float(440.0 * 2.0 ** (row["cents_m0"] / 1200.0)) if not multi_dyn else 440.0
        note_row = {"pitch": m, "velocity": vel_map[dyn] if multi_dyn else 82, "time": 0.05, "off": 0.05 + dur}
        mod_st = accordion.render([note_row], 1.20, c_eval)
        mod_m = mod_st.mean(axis=1)
        real_m = row["aligned"]

        # Loudness-match both to -23.0 LUFS
        real_lm = match_lufs(real_m, TARGET_LUFS, SR)
        mod_lm = match_lufs(mod_m, TARGET_LUFS, SR)
        l_r = float(meter.integrated_loudness(real_lm))
        l_m = float(meter.integrated_loudness(mod_lm))
        if math.isfinite(l_r) and math.isfinite(l_m):
            lufs_diffs.append(abs(l_r - l_m))

        # 1/3-octave spectrum RMSE on steady sustain (0.20..0.95 s)
        a_s, b_s = int(0.20 * SR), int(min(0.95, 0.05 + dur - 0.08) * SR)
        centers, sp_r = third_octave_spectrum(real_lm[a_s:b_s])
        _, sp_m = third_octave_spectrum(mod_lm[a_s:b_s])
        # Level-align spectra to peak-band mean so static loudness gate offset doesn't skew spectral shape
        active_b = sp_r > (np.max(sp_r) - 40.0)
        if np.any(active_b):
            shift = float(np.mean(sp_r[active_b] - sp_m[active_b]))
            oct_rmses.append(float(np.sqrt(np.mean((sp_r[active_b] - (sp_m[active_b] + shift)) ** 2))))
        real_specs.append(sp_r - np.max(sp_r))
        mod_specs.append(sp_m - np.max(sp_m))

        # Harmonic envelope RMSE (H1..H16, centered on reed midpoint for 2-reed musette)
        nfft = 1 << 17
        f0 = row["f0"]
        f_mid = f0 * (2.0 ** (0.5 * row["detune_c"] / 1200.0))
        def _harms(sig):
            seg = sig[a_s:b_s]
            sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), nfft)) ** 2
            fr = np.fft.rfftfreq(nfft, 1.0 / SR)
            vals = []
            for hk in range(1, 17):
                fh = f_mid * hk
                if fh > 12000.0:
                    break
                mask = np.abs(fr - fh) < max(fh * 0.032, 3.5)
                vals.append(10.0 * math.log10(float(np.sum(sp[mask])) + 1e-20))
            arr = np.array(vals)
            return arr - np.max(arr)
        hr, hm = _harms(real_lm), _harms(mod_lm)
        h_act = hr > -38.0
        if np.any(h_act):
            sh = float(np.mean(hr[h_act] - hm[h_act]))
            harm_rmses.append(float(np.sqrt(np.mean((hr[h_act] - (hm[h_act] + sh)) ** 2))))

        # ERB perceptual loudness distance and corpus balance (%) via string_fit/hearing.py
        br = hearing.blocks(real_lm[int(0.045 * SR):], 0.0)
        bm = hearing.blocks(mod_lm[int(0.045 * SR):], 0.0)
        real_blocks_list.append(br)
        mod_blocks_list.append(bm)
        erb_dists.append(float(hearing.distance(bm, br)))

        # Attack speech rise comparison (ms)
        w4 = int(0.004 * SR)
        env_m = np.sqrt(np.convolve(mod_lm * mod_lm, np.ones(w4) / w4, mode="same") + 1e-18)
        st_m = float(np.sqrt(np.mean(mod_lm[a_s:b_s] ** 2) + 1e-18))
        ae = env_m[int(0.05 * SR):int(0.50 * SR)]
        rise_m = float(max(1.0, (int(np.argmax(ae > 0.90 * st_m)) - int(np.argmax(ae > 0.10 * st_m))) / SR * 1000.0))
        atk_errs_ms.append(abs(rise_m - row["rise_ms"]))

        # Per-partial slow beating depth (dB)
        pm_r = partial_beating_metrics(real_lm[a_s:b_s], f0, SR)
        pm_m = partial_beating_metrics(mod_lm[a_s:b_s], f0, SR)
        mod_real_list.append(pm_r["mean_mod_db"])
        mod_mod_list.append(pm_m["mean_mod_db"])

        if multi_dyn:
            # Record raw unnormalized model RMS & H2-H1 for dynamics curve comparison
            raw_m_rms = float(20.0 * np.log10(np.sqrt(np.mean(mod_m[a_s:b_s] ** 2)) + 1e-12))
            dyn_stats[dyn].append(dict(
                midi=m,
                real_rms=row["steady_db"],
                mod_rms=raw_m_rms,
                real_h2=float(hr[1] - hr[0]) if len(hr) > 1 else 0.0,
                mod_h2=float(hm[1] - hm[0]) if len(hm) > 1 else 0.0,
                real_cents=row["cents_m0"],
            ))

    mean_real_spec = np.mean(real_specs, axis=0)
    mean_mod_spec = np.mean(mod_specs, axis=0)
    c_act = mean_real_spec > (np.max(mean_real_spec) - 40.0)
    c_shift = float(np.mean(mean_real_spec[c_act] - mean_mod_spec[c_act]))
    corpus_oct_rmse = float(np.sqrt(np.mean((mean_real_spec[c_act] - (mean_mod_spec[c_act] + c_shift)) ** 2)))
    erb_bal = float(hearing.balance(mod_blocks_list, real_blocks_list))

    return dict(
        label=label,
        n_held_out=len(held_rows),
        third_octave_rmse_db=round(float(np.median(oct_rmses)), 2),
        third_octave_mean_rmse_db=round(float(np.mean(oct_rmses)), 2),
        corpus_third_octave_rmse_db=round(corpus_oct_rmse, 2),
        harmonic_envelope_rmse_db=round(float(np.median(harm_rmses)), 2),
        erb_loudness_distance_pct=round(float(np.median(erb_dists)), 2),
        erb_balance_pct=round(erb_bal, 2),
        attack_rise_mae_ms=round(float(np.median(atk_errs_ms)), 1),
        slow_mod_real_db=round(float(np.median(mod_real_list)), 2),
        slow_mod_model_db=round(float(np.median(mod_mod_list)), 2),
        max_lufs_diff=round(float(max(lufs_diffs)), 3) if lufs_diffs else 0.0,
        centers_hz=centers.tolist(),
        mean_real_spec_db=mean_real_spec.tolist(),
        mean_model_spec_db=mean_mod_spec.tolist(),
        dyn_stats=dyn_stats,
    )


def evaluate_pitch_and_quarter_tones(dry_cfg: dict) -> dict:
    """Measure pitch accuracy across compass + quarter-tone pitchwheel (-50c, +50c) & Maqam Bayati/Rast."""
    c_clean = copy.deepcopy(dry_cfg)
    c_clean["voice"]["tuning_scatter_cents"] = 0.0
    c_clean["voice"]["pitch_droop_cents"] = 0.0
    c_clean["voice"]["bellows_depth"] = 0.0

    def _measure_cents(audio, target_hz):
        m = audio[int(0.18 * SR):int(0.82 * SR)].mean(axis=1)
        nfft = 1 << 19
        sp = np.abs(np.fft.rfft(m * np.hanning(len(m)), nfft))
        fr = np.fft.rfftfreq(nfft, 1.0 / SR)
        mask = np.abs(fr - target_hz) < target_hz * 0.04
        idx = np.flatnonzero(mask)
        i = idx[int(np.argmax(sp[idx]))]
        a, b, c = np.log(sp[i - 1 : i + 2] + 1e-30)
        delta = 0.5 * (a - c) / (a - 2.0 * b + c)
        f_est = (i + delta) * SR / nfft
        return float(1200.0 * math.log2(f_est / target_hz))

    compass_errs = {}
    for p in (36, 48, 60, 69, 76, 84, 96):
        y = accordion.render([{"pitch": p, "velocity": 80, "time": 0.05, "off": 0.90}], 1.0, c_clean)
        compass_errs[str(p)] = round(_measure_cents(y, 440.0 * 2.0 ** ((p - 69) / 12.0)), 3)

    # Quarter-tone MIDI pitchwheel: -2048 -> -50c (E-half-flat), +2048 -> +50c (F-half-sharp)
    qt_results = {}
    for label, midi_n, wheel, expect_c in (
        ("pitchwheel_E4_half_flat", 64, -2048, -50.0),
        ("pitchwheel_F4_half_sharp", 65, +2048, +50.0),
        ("pitchwheel_B4_half_flat", 71, -2048, -50.0),
    ):
        bends = {0: [(0.0, wheel / 8192.0 * 200.0)]}
        y = accordion.render([{"pitch": midi_n, "velocity": 80, "time": 0.05, "off": 0.90}], 1.0, c_clean, bends=bends)
        target_hz = 440.0 * 2.0 ** ((midi_n - 69.0 + expect_c / 100.0) / 12.0)
        qt_results[label] = round(_measure_cents(y, target_hz), 3)

    # Maqam Bayati on D (E4 = MIDI 64 -> -50c) and Rast on C (E4 = -50c, B4 = -50c)
    for label, maqam_name, tonic, midi_n, expect_c in (
        ("maqam_bayati_E4", "bayati", "D", 64, -50.0),
        ("maqam_rast_B4", "rast", "C", 71, -50.0),
    ):
        tun = accordion.parse_tuning({"maqam": maqam_name, "tonic": tonic})
        y = accordion.render([{"pitch": midi_n, "velocity": 80, "time": 0.05, "off": 0.90}], 1.0, c_clean, tuning=tun)
        target_hz = 440.0 * 2.0 ** ((midi_n - 69.0 + expect_c / 100.0) / 12.0)
        qt_results[label] = round(_measure_cents(y, target_hz), 3)

    return dict(
        compass_cents_error=compass_errs,
        quarter_tone_cents_error=qt_results,
        max_abs_error_cents=round(float(max(abs(v) for v in (*compass_errs.values(), *qt_results.values()))), 3),
    )


# ---------------------------------------------------------------------------
# Audition Deliverables: Held-Out A/B Pair, Cairo Bayati/Hijaz Etude, 4-Panel PNG
# ---------------------------------------------------------------------------

def build_cairo_etude_midi() -> mido.MidiFile:
    """14-second Cairo Bayati-on-D & Hijaz quarter-tone accordion solo with bellows swells & ornaments.

    Channel 0: expressive melody with LilyPond-compatible MIDI pitchwheel (-2048 = -50c for E-half-flat
               and B-half-flat!), CC11 bellows swells, CC1 bellows shake on sustained cadences,
               and fast Cairo grace/mordent ornaments.
    Channel 1: warm sustained Bayati D3-A3 / G3-D4 chordal/drone accompaniment (maqam-tuned!).
    """
    midi = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    midi.tracks.append(tr)
    tr.append(mido.MetaMessage("track_name", name="cairo_accordion"))
    tr.append(mido.MetaMessage("set_tempo", tempo=500000))  # 120 BPM -> 960 ticks/sec

    events: list[tuple[int, int, mido.Message]] = []

    def add_cc(t_s: float, cc: int, val: int, ch: int = 0):
        events.append((round(t_s * 960), 1, mido.Message("control_change", channel=ch, control=cc, value=int(np.clip(val, 0, 127)))))

    def add_pw(t_s: float, pitch: int, ch: int = 0):
        events.append((round(t_s * 960), 1, mido.Message("pitchwheel", channel=ch, pitch=int(pitch))))

    def add_note(t_s: float, dur_s: float, note: int, vel: int, ch: int = 0, pw: int | None = None):
        if pw is not None:
            add_pw(t_s, pw, ch)
        events.append((round(t_s * 960), 2, mido.Message("note_on", channel=ch, note=note, velocity=int(vel))))
        events.append((round((t_s + dur_s) * 960), 0, mido.Message("note_off", channel=ch, note=note, velocity=0)))

    # Phrase 1 (0.1..4.2s): Iconic Cairo Maqam Bayati on D opening (D4, E-half-flat, F4, G4, A4)
    # Warm bellows swell into opening D4 -> mordent on E-half-flat (-2048) -> singing F4 -> G4 -> A4
    for t_s, v in ((0.0, 58), (0.35, 86), (0.85, 112), (1.30, 96), (2.20, 118), (3.40, 108), (4.10, 72)):
        add_cc(t_s, 11, v, 0)
    add_note(0.10, 0.85, 62, 74, 0, pw=0)        # D4
    add_note(0.95, 0.11, 64, 86, 0, pw=-2048)    # E-half-flat grace
    add_note(1.06, 0.11, 65, 92, 0, pw=0)        # F4
    add_note(1.17, 0.58, 64, 88, 0, pw=-2048)    # E-half-flat singing sustain!
    add_note(1.78, 0.36, 65, 96, 0, pw=0)        # F4
    add_note(2.14, 0.36, 67, 102, 0, pw=0)       # G4
    add_note(2.50, 1.45, 69, 108, 0, pw=0)       # A4 cadence with bellows shake!
    add_cc(2.85, 1, 78, 0)
    add_cc(3.85, 1, 0, 0)

    # Phrase 2 (4.2..8.6s): Upper Nahawand/Hijaz-on-G color (Bb4, A4, G4, F#4->G4->Bb4->A4) with ornaments
    for t_s, v in ((4.20, 88), (4.80, 116), (5.80, 124), (7.10, 105), (8.20, 80)):
        add_cc(t_s, 11, v, 0)
    add_note(4.25, 0.34, 67, 94, 0, pw=0)        # G4
    add_note(4.59, 0.24, 69, 98, 0, pw=0)        # A4
    add_note(4.83, 0.52, 70, 108, 0, pw=0)       # Bb4
    add_note(5.36, 0.12, 72, 104, 0, pw=0)       # C5 turn
    add_note(5.48, 0.12, 70, 100, 0, pw=0)       # Bb4
    add_note(5.60, 0.42, 69, 104, 0, pw=0)       # A4
    # Hijaz-on-G flourish: G4 - Ab4 - B4 - C5 - B4 - Ab4 - G4!
    add_note(6.05, 0.28, 67, 96, 0, pw=0)        # G4
    add_note(6.33, 0.24, 68, 102, 0, pw=0)       # Ab4
    add_note(6.57, 0.48, 71, 112, 0, pw=0)       # B4 (natural, augmented 2nd above Ab4!)
    add_note(7.06, 0.38, 72, 114, 0, pw=0)       # C5
    add_note(7.46, 0.14, 71, 102, 0, pw=0)       # B4
    add_note(7.60, 0.18, 68, 96, 0, pw=0)        # Ab4
    add_note(7.78, 0.72, 67, 100, 0, pw=0)       # G4 settle

    # Phrase 3 (8.6..13.4s): Return to Maqam Bayati D (fast Cairo triplet descent + quarter-tone cadence!)
    for t_s, v in ((8.60, 92), (9.40, 118), (10.60, 122), (11.80, 94), (12.90, 56)):
        add_cc(t_s, 11, v, 0)
    add_note(8.65, 0.20, 69, 104, 0, pw=0)       # A4
    add_note(8.85, 0.20, 67, 100, 0, pw=0)       # G4
    add_note(9.05, 0.20, 65, 98, 0, pw=0)        # F4
    add_note(9.25, 0.11, 67, 102, 0, pw=0)       # G4 ornament
    add_note(9.36, 0.11, 65, 98, 0, pw=0)        # F4
    add_note(9.47, 0.62, 64, 104, 0, pw=-2048)   # E-half-flat expressive pause!
    add_note(10.12, 0.16, 65, 96, 0, pw=0)       # F4
    add_note(10.28, 0.22, 64, 94, 0, pw=-2048)   # E-half-flat
    add_note(10.50, 0.28, 62, 92, 0, pw=0)       # D4
    add_note(10.80, 0.24, 60, 86, 0, pw=0)       # C4 subtonic
    add_note(11.05, 0.12, 64, 90, 0, pw=-2048)   # E-half-flat upper grace
    add_note(11.17, 2.05, 62, 96, 0, pw=0)       # Final D4 tonic with gentle bellows shake & fade!
    add_cc(11.65, 1, 64, 0)
    add_cc(12.65, 1, 0, 0)

    # Left-hand / warm Bayati accompaniment dyads on Channel 1 (softly breathing underneath)
    for t_s, v in ((0.0, 52), (2.4, 68), (5.5, 76), (8.6, 70), (11.1, 64), (13.0, 38)):
        add_cc(t_s, 11, v, 1)
    for t0, dur, pitches in (
        (0.10, 3.80, (50, 57)),      # D3 + A3 open fifth
        (4.25, 3.90, (55, 62)),      # G3 + D4
        (8.65, 2.40, (50, 57)),      # D3 + A3
        (11.17, 2.05, (50, 57, 62)), # D3 + A3 + D4
    ):
        for p in pitches:
            add_note(t0, dur, p, 58, 1)

    last_tick = 0
    for tick, _, msg in sorted(events, key=lambda x: (x[0], x[1])):
        tr.append(msg.copy(time=tick - last_tick))
        last_tick = tick
    return midi


def write_auditions_and_diagnostic(
    fp_held: list[dict],
    ts_open_held: list[dict],
    musette_cfg: dict,
    dry_cfg: dict,
    eval_musette: dict,
    eval_dry: dict,
    eval_cassotto: dict,
    pitch_eval: dict,
    auditions_dir: Path,
):
    """Export real.wav, model.wav, real-vs-model-heldout.wav, etude.wav, and 4-panel diagnostic.png."""
    auditions_dir.mkdir(parents=True, exist_ok=True)
    meter = pyln.Meter(SR)

    # Build held-out showcase: 3 FreePats HN 2-reed musette held-out notes (A3, C4, F#4)
    # + 2 TinySOL Open-Grille held-out dynamic notes (C4 mf, A4 ff)
    gap = np.zeros(round(0.32 * SR), dtype=np.float64)
    real_pieces, model_pieces = [], []
    ab_pieces = []

    # Pick 3 held-out FreePats HN musette notes spanning low-mid-high
    fp_picks = [r for r in fp_held if r["midi"] in (50, 60, 66)] or fp_held[:3]
    for row in fp_picks:
        dur = min(1.05, max(0.85, row["duration_s"]))
        c_eval = copy.deepcopy(musette_cfg)
        c_eval["engine"]["a4_hz"] = float(440.0 * 2.0 ** (row["cents_m0"] / 1200.0))
        r_clip = match_lufs(row["aligned"][:round(1.15 * SR)], TARGET_LUFS, SR)
        m_raw = accordion.render([{"pitch": row["midi"], "velocity": 82, "time": 0.05, "off": 0.05 + dur}], 1.15, c_eval).mean(axis=1)
        m_clip = match_lufs(m_raw, TARGET_LUFS, SR)
        real_pieces.extend([r_clip, gap])
        model_pieces.extend([m_clip, gap])
        ab_pieces.extend([r_clip, gap, m_clip, gap])

    # Pick 2 held-out TinySOL Open-Grille notes (pp + ff contrast on a held-out mid pitch!)
    ts_by_m = {}
    for r in ts_open_held:
        ts_by_m.setdefault(r["midi"], {})[r["dyn"]] = r
    mid_candidates = [m for m in sorted(ts_by_m) if 56 <= m <= 68 and "pp" in ts_by_m[m] and "ff" in ts_by_m[m]]
    if mid_candidates:
        pm = mid_candidates[len(mid_candidates) // 2]
        for dyn, vel in (("mf", 78), ("ff", 114)):
            row = ts_by_m[pm][dyn]
            r_clip = match_lufs(row["aligned"][:round(1.15 * SR)], TARGET_LUFS, SR)
            m_raw = accordion.render([{"pitch": pm, "velocity": vel, "time": 0.05, "off": 1.05}], 1.15, dry_cfg).mean(axis=1)
            m_clip = match_lufs(m_raw, TARGET_LUFS, SR)
            real_pieces.extend([r_clip, gap])
            model_pieces.extend([m_clip, gap])
            ab_pieces.extend([r_clip, gap, m_clip, gap])

    real_join = match_lufs(np.concatenate(real_pieces[:-1]), TARGET_LUFS, SR)
    model_join = match_lufs(np.concatenate(model_pieces[:-1]), TARGET_LUFS, SR)
    ab_join = np.concatenate(ab_pieces[:-1])
    # Guard peak jointly across real and model so their LUFS match stays exact
    pk_pair = max(float(np.max(np.abs(real_join))), float(np.max(np.abs(model_join))))
    if pk_pair > 0.94:
        scale_p = 0.94 / pk_pair
        real_join = real_join * scale_p
        model_join = model_join * scale_p
    pk_ab = float(np.max(np.abs(ab_join)))
    if pk_ab > 0.94:
        ab_join = ab_join * (0.94 / pk_ab)
    for arr_name, arr in (("real.wav", real_join), ("model.wav", model_join), ("real-vs-model-heldout.wav", ab_join)):
        sf.write(auditions_dir / arr_name, arr.astype(np.float32), SR, subtype="FLOAT")

    lufs_real = round(float(meter.integrated_loudness(real_join)), 2)
    lufs_model = round(float(meter.integrated_loudness(model_join)), 2)

    # Render 14s Cairo Bayati/Hijaz quarter-tone accordion etude via public soundbench.render API!
    etude_midi = build_cairo_etude_midi()
    etude_audio, sr_e = api_render(
        "accordion",
        midi=etude_midi,
        preset="default",
        settings={"accordion_model": {"bend_range": 2.0}},
    )
    assert sr_e == SR
    etude_lm = match_lufs(etude_audio, -18.0, SR)
    pk_e = float(np.max(np.abs(etude_lm)))
    if pk_e > 0.94:
        etude_lm = etude_lm * (0.94 / pk_e)
    sf.write(auditions_dir / "etude.wav", etude_lm.astype(np.float32), SR, subtype="FLOAT")

    # 4-panel high-signal diagnostic PNG
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.2), dpi=130)

    # Panel 1: A-weighted spectrogram of held-out Real vs Model 2-reed musette C4 (MIDI 60)
    ax = axes[0, 0]
    row_c4 = next((r for r in fp_held if r["midi"] == 60), fp_held[0])
    c_c4 = copy.deepcopy(musette_cfg)
    c_c4["engine"]["a4_hz"] = float(440.0 * 2.0 ** (row_c4["cents_m0"] / 1200.0))
    r_c4 = match_lufs(row_c4["aligned"][:round(1.15 * SR)], TARGET_LUFS, SR)
    m_c4 = match_lufs(
        accordion.render([{"pitch": row_c4["midi"], "velocity": 82, "time": 0.05, "off": 1.05}], 1.15, c_c4).mean(axis=1),
        TARGET_LUFS,
        SR,
    )
    pair_c4 = np.concatenate([r_c4, np.zeros(round(0.15 * SR)), m_c4])
    n_stft, hop = 2048, 256
    frames = np.lib.stride_tricks.sliding_window_view(pair_c4, n_stft)[::hop] * np.hanning(n_stft)
    f_st = np.fft.rfftfreq(n_stft, 1.0 / SR)
    f2 = f_st * f_st
    ra = (12194 ** 2 * f2 ** 2) / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194 ** 2) + 1e-30)
    aw_db = 20.0 * np.log10(np.maximum(ra, 1e-12)) + 2.0
    db_sp = 20.0 * np.log10(np.abs(np.fft.rfft(frames, axis=1)) + 1e-9) + aw_db
    db_sp -= np.max(db_sp)
    ax.imshow(db_sp.T, origin="lower", aspect="auto", vmin=-75, vmax=0, cmap="magma",
              extent=[0, len(pair_c4) / SR, 0, SR / 2])
    ax.axvline(1.225, color="cyan", ls="--", lw=1.2)
    ax.text(0.45, 7200, "HELD-OUT REAL (2-reed musette)", color="white", fontsize=8.5, fontweight="bold")
    ax.text(1.40, 7200, "MODEL (fitted musette)", color="cyan", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 8000)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz, A-weighted)")
    ax.set_title(f"1. Held-Out MIDI {row_c4['midi']} Spectrogram (Real vs Model, -23 LUFS)", fontsize=10)

    # Panel 2: Held-out 1/3-octave spectrum overlay across all 3 fitted registers
    ax = axes[0, 1]
    for ev, col, name, off_db in (
        (eval_musette, "#d95f02", "Musette 2-reed (FreePats HN)", 0.0),
        (eval_dry, "#1b9e77", "Open-grille dry (TinySOL)", -18.0),
        (eval_cassotto, "#7570b3", "Cassotto warm (TinySOL)", -36.0),
    ):
        fc = np.array(ev["centers_hz"])
        ax.semilogx(fc, np.array(ev["mean_real_spec_db"]) + off_db, color=col, lw=1.8, alpha=0.85, label=f"{name} Real")
        ax.semilogx(fc, np.array(ev["mean_model_spec_db"]) + off_db, color=col, lw=1.5, ls="--",
                    label=f"Model (RMSE={ev['third_octave_rmse_db']:.2f} dB)")
    ax.set_xlim(100, 12500)
    ax.set_ylim(-85, 5)
    ax.set_xlabel("Frequency (Hz, 1/3-octave bands)")
    ax.set_ylabel("dB re band peak (offset 18 dB/register)")
    ax.set_title("2. Held-Out 1/3-Octave Spectra (3 Fitted Registers)", fontsize=10)
    ax.legend(fontsize=7.2, ncol=2, loc="lower left")
    ax.grid(alpha=0.25)

    # Panel 3: Pressure-driven dynamics on held-out TinySOL Open-Grille (pp -> mf -> ff)
    ax = axes[1, 0]
    dyns = ("pp", "mf", "ff")
    x_pos = np.arange(3)
    ds = eval_dry["dyn_stats"]
    real_rms_d = [np.median([r["real_rms"] for r in ds[d]]) - np.median([r["real_rms"] for r in ds["mf"]]) for d in dyns]
    mod_rms_d = [np.median([r["mod_rms"] for r in ds[d]]) - np.median([r["mod_rms"] for r in ds["mf"]]) for d in dyns]
    real_h2_d = [np.median([r["real_h2"] for r in ds[d]]) for d in dyns]
    mod_h2_d = [np.median([r["mod_h2"] for r in ds[d]]) for d in dyns]
    ax.plot(x_pos, real_rms_d, "o-", color="#111111", lw=2.0, label="Real RMS re mf (dB)")
    ax.plot(x_pos, mod_rms_d, "o--", color="#1b9e77", lw=2.0, label="Model RMS re mf (dB)")
    ax.plot(x_pos, real_h2_d, "s-", color="#7570b3", lw=1.8, label="Real H2/H1 bloom (dB)")
    ax.plot(x_pos, mod_h2_d, "s--", color="#e7298a", lw=1.8, label="Model H2/H1 bloom (dB)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["pp (vel 32)", "mf (vel 78)", "ff (vel 114)"])
    ax.set_ylabel("Level / Harmonic Ratio (dB)")
    ax.set_title("3. Held-Out Bellows Pressure Dynamics & Even-Harmonic Bloom", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel 4: Attack speech rise + 2-reed musette beat envelope + quarter-tone accuracy
    ax = axes[1, 1]
    t_env = np.arange(int(0.85 * SR)) / SR
    w_e = int(0.008 * SR)
    er = np.sqrt(np.convolve(r_c4[:len(t_env)] ** 2, np.ones(w_e) / w_e, mode="same") + 1e-18)
    em = np.sqrt(np.convolve(m_c4[:len(t_env)] ** 2, np.ones(w_e) / w_e, mode="same") + 1e-18)
    ax.plot(t_env, er / (np.max(er) + 1e-9), color="#111111", lw=1.6, label=f"Real env (mod={eval_musette['slow_mod_real_db']:.1f} dB)")
    ax.plot(t_env, em / (np.max(em) + 1e-9), color="#d95f02", lw=1.4, alpha=0.9, label=f"Model env (mod={eval_musette['slow_mod_model_db']:.1f} dB)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Normalized RMS envelope (8 ms)")
    qt_max = pitch_eval["max_abs_error_cents"]
    ax.set_title(f"4. Speech Attack & 2-Reed Beating | Quarter-Tone Max Err: {qt_max:.2f}c", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)

    fig.suptitle(
        f"Soundbench Accordion — Held-Out Fit Diagnostics | "
        f"Musette 1/3-oct={eval_musette['third_octave_rmse_db']:.2f}dB, "
        f"Dry={eval_dry['third_octave_rmse_db']:.2f}dB, "
        f"Cassotto={eval_cassotto['third_octave_rmse_db']:.2f}dB | "
        f"LUFS real={lufs_real}, model={lufs_model}",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(auditions_dir / "diagnostic.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    return dict(
        lufs_real=lufs_real,
        lufs_model=lufs_model,
        lufs_diff=round(abs(lufs_real - lufs_model), 3),
        etude_duration_s=round(len(etude_lm) / SR, 2),
        etude_lufs=round(float(meter.integrated_loudness(etude_lm)), 2),
    )


# ---------------------------------------------------------------------------
# CLI Driver
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tinysol-dir", type=Path, required=True)
    ap.add_argument("--freepats-dir", type=Path, required=True)
    ap.add_argument("--presets-dir", type=Path, required=True)
    ap.add_argument("--auditions-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    args = ap.parse_args()

    print(f"[accordion_fit] JAX devices: {jax.devices()}", flush=True)
    args.presets_dir.mkdir(parents=True, exist_ok=True)
    args.auditions_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & curate datasets with strict held-out pitch splits
    (open_tr, open_he), (cas_tr, cas_he), ts_pitches, ts_held_pitches = load_tinysol_datasets(args.tinysol_dir)
    fp_tr, fp_he, fp_rel_s = load_freepats_dataset(args.freepats_dir)
    print(
        f"[accordion_fit] TinySOL: {len(open_tr)} train / {len(open_he)} held-out ({len(ts_held_pitches)}/{len(ts_pitches)} pitches = {100*len(ts_held_pitches)/len(ts_pitches):.1f}%)",
        flush=True,
    )
    print(
        f"[accordion_fit] FreePats HN: {len(fp_tr)} train / {len(fp_he)} held-out ({100*len(fp_he)/(len(fp_tr)+len(fp_he)):.1f}%), rel_tau={fp_rel_s*1000:.1f}ms",
        flush=True,
    )

    # 2. Fit all 3 recorded registers on Colab T4 GPU
    fit_dry, meta_dry = fit_corpus_gpu(open_tr, name="dry", multi_dyn=True, is_musette=False, stage1_starts=4, stage1_steps=1200, stage2_steps=380)
    fit_cas, meta_cas = fit_corpus_gpu(cas_tr, name="cassotto", multi_dyn=True, is_musette=False, stage1_starts=4, stage1_steps=1200, stage2_steps=380)
    fit_mus, meta_mus = fit_corpus_gpu(fp_tr, name="musette", multi_dyn=False, is_musette=True, stage1_starts=4, stage1_steps=1200, stage2_steps=450, default_rel_s=fp_rel_s)

    # Transfer TinySOL fitted dynamic pressure response (pp/mf/ff bloom + pitch droop) to musette preset
    # (FreePats HN has one nominal dynamic mf, so pressure bloom & droop come from TinySOL's 3-dynamic free reeds!)
    for k in ("pressure_rolloff", "pressure_even", "pressure_h2", "pressure_cutoff", "amp_pressure_power",
              "attack_pressure_power", "pitch_droop_cents", "pitch_droop_key_power", "p_pp", "p_ff"):
        fit_mus[k] = fit_dry[k]

    # 3. Build calibrated preset TOMLs
    dry_cfg = calibrate_output_gain(build_preset_dict(fit_dry, is_musette=False, seed=1973))
    cas_cfg = calibrate_output_gain(build_preset_dict(fit_cas, is_musette=False, seed=1974))
    mus_cfg = calibrate_output_gain(build_preset_dict(fit_mus, is_musette=True, seed=1975))

    # Flagship Cairo Quarter-Tone Akordiyon (`default.toml`):
    # TinySOL Open-Grille dynamic free-reed & grille physics + FreePats HN fitted register-tapered 2-reed MM chorus at warm Cairo ~13.0c!
    fit_cairo = dict(fit_dry)
    fit_cairo["musette_taper"] = fit_mus["musette_taper"]
    fit_cairo["m_plus_gain"] = min(0.88, float(fit_mus["m_plus_gain"]))
    fit_cairo["stagger_s"] = fit_mus["stagger_s"]
    default_cfg = calibrate_output_gain(build_preset_dict(fit_cairo, is_musette=True, cairo_detune_cents=13.0, seed=1973))

    headers = {
        "default.toml": "# Egyptian Cairo quarter-tone accordion (warm 2-reed MM open-grille musette).\n# Dynamic free-reed physics and open-grille formants fitted to TinySOL Accordion\n# (CC BY 4.0) with 2-reed register-tapered musette chorusing calibrated from\n# FreePats Button Accordion HN (CC0 1.0).\n\n",
        "dry.toml": "# Open-grille single-reed accordion (8' clarinet/dry Cairo register).\n# Fitted by JAX GPU optimization to TinySOL Accordion open-grille studio notes (pp/mf/ff).\n\n",
        "cassotto.toml": "# Warm recessed tone-chamber accordion (8' cassotto register).\n# Fitted by JAX GPU optimization to TinySOL Accordion cassotto studio notes (pp/mf/ff).\n\n",
        "musette.toml": "# Wet 2-reed musette accordion (MM register with wide ~21c acoustic beating).\n# Fitted by JAX GPU optimization directly to FreePats Button Accordion HN (CC0 1.0).\n\n",
    }
    for fname, cfg_dict in (
        ("default.toml", default_cfg),
        ("dry.toml", dry_cfg),
        ("cassotto.toml", cas_cfg),
        ("musette.toml", mus_cfg),
    ):
        (args.presets_dir / fname).write_text(headers[fname] + tomli_w.dumps(cfg_dict))

    # 4. Verify Numba/NumPy 48 kHz runtime parity against JAX twin
    parity_dry = verify_runtime_parity(dry_cfg, fit_dry, is_musette=False)
    parity_cas = verify_runtime_parity(cas_cfg, fit_cas, is_musette=False)
    parity_mus = verify_runtime_parity(mus_cfg, fit_mus, is_musette=True)
    parity_def = verify_runtime_parity(default_cfg, fit_cairo, is_musette=True)
    print(f"[accordion_fit] Runtime parity (dry):      {parity_dry}", flush=True)
    print(f"[accordion_fit] Runtime parity (cassotto): {parity_cas}", flush=True)
    print(f"[accordion_fit] Runtime parity (musette):  {parity_mus}", flush=True)
    print(f"[accordion_fit] Runtime parity (default):  {parity_def}", flush=True)

    # 5. Held-out loudness-matched (-23 LUFS) evaluations
    eval_mus = evaluate_held_out(fp_he, mus_cfg, fit_mus, label="musette_freepats_hn", multi_dyn=False)
    eval_dry = evaluate_held_out(open_he, dry_cfg, fit_dry, label="dry_tinysol_open", multi_dyn=True)
    eval_cas = evaluate_held_out(cas_he, cas_cfg, fit_cas, label="cassotto_tinysol", multi_dyn=True)
    pitch_eval = evaluate_pitch_and_quarter_tones(dry_cfg)

    print(f"[accordion_fit] Held-out Musette: 1/3-oct={eval_mus['third_octave_rmse_db']}dB (corpus={eval_mus['corpus_third_octave_rmse_db']}dB), harm={eval_mus['harmonic_envelope_rmse_db']}dB, ERB bal={eval_mus['erb_balance_pct']}% (dist={eval_mus['erb_loudness_distance_pct']}%), mod real/model={eval_mus['slow_mod_real_db']}/{eval_mus['slow_mod_model_db']}dB", flush=True)
    print(f"[accordion_fit] Held-out Dry:     1/3-oct={eval_dry['third_octave_rmse_db']}dB (corpus={eval_dry['corpus_third_octave_rmse_db']}dB), harm={eval_dry['harmonic_envelope_rmse_db']}dB, ERB bal={eval_dry['erb_balance_pct']}% (dist={eval_dry['erb_loudness_distance_pct']}%)", flush=True)
    print(f"[accordion_fit] Held-out Cassotto:1/3-oct={eval_cas['third_octave_rmse_db']}dB (corpus={eval_cas['corpus_third_octave_rmse_db']}dB), harm={eval_cas['harmonic_envelope_rmse_db']}dB, ERB bal={eval_cas['erb_balance_pct']}% (dist={eval_cas['erb_loudness_distance_pct']}%)", flush=True)
    print(f"[accordion_fit] Pitch & quarter-tone max err: {pitch_eval['max_abs_error_cents']} cents", flush=True)

    # 6. Export auditions + diagnostic PNG + metrics.json
    aud_summary = write_auditions_and_diagnostic(
        fp_he, open_he, mus_cfg, dry_cfg, eval_mus, eval_dry, eval_cas, pitch_eval, args.auditions_dir
    )

    metrics = {
        "instrument": "accordion",
        "fit_meta": {"dry": meta_dry, "cassotto": meta_cas, "musette": meta_mus},
        "fitted_params": {"dry": fit_dry, "cassotto": fit_cas, "musette": fit_mus},
        "runtime_parity": {"dry": parity_dry, "cassotto": parity_cas, "musette": parity_mus, "default": parity_def},
        "held_out": {
            "musette_freepats_hn": {k: v for k, v in eval_mus.items() if k != "dyn_stats"},
            "dry_tinysol_open": {k: v for k, v in eval_dry.items() if k != "dyn_stats"},
            "cassotto_tinysol": {k: v for k, v in eval_cas.items() if k != "dyn_stats"},
        },
        "pitch_and_quarter_tones": pitch_eval,
        "auditions": aud_summary,
        "splits": {
            "tinysol_total_pitches": len(ts_pitches),
            "tinysol_held_out_pitches": ts_held_pitches,
            "tinysol_held_out_pct": round(100.0 * len(ts_held_pitches) / len(ts_pitches), 1),
            "freepats_total_pitches": len(fp_tr) + len(fp_he),
            "freepats_held_out_pitches": sorted(r["midi"] for r in fp_he),
            "freepats_held_out_pct": round(100.0 * len(fp_he) / (len(fp_tr) + len(fp_he)), 1),
        },
    }
    (args.auditions_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (args.work_dir / "fit_summary.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"[accordion_fit] Done! Deliverables written to {args.auditions_dir}", flush=True)


if __name__ == "__main__":
    main()
