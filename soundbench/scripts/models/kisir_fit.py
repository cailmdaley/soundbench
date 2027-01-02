#!/usr/bin/env python3
"""Differentiable JAX GPU fitter for Nubian kisir / tanbura and Egyptian simsimiyya.

Fits the exact discrete traveling-waveguide string loops (65-tap homomorphic
minimum-phase FIR loss, 3-stage dispersion, dual-polarization beating), plectrum
excitation, and 40-mode circular Bessel stretched-skin membrane + shallow bowl
cavity to openly licensed isolated recordings with held-out pitches.

Verifies 48 kHz Numba runtime parity against the JAX twin, exports fitted TOML
presets, runs loudness-matched (-23 LUFS) held-out evaluation (1/3-octave RMSE,
attack/sustain, Schroeder T20/T30, ERB loudness distance, pitch accuracy in
cents), and writes the 4-panel diagnostic PNG and audition WAVs.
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optax
import pyloudnorm as pyln
from scipy import signal
from scipy.integrate import trapezoid
import soundfile as sf
import tomli_w

from soundbench.scripts.models import kisir
from soundbench.scripts.models.kisir import SR, load_config, modal_coefficients
from soundbench.scripts.models.string_fit.hearing import blocks as erb_blocks, distance as erb_distance, level as erb_level

jax.config.update("jax_enable_x64", True)

KNOTS = np.array([80.0, 220.0, 450.0, 800.0, 1300.0, 2000.0, 3200.0, 5000.0, 8000.0, 24000.0], dtype=np.float64)
MIN_RATE = math.log(1000.0) / 3.0
STFT_WINDOWS = (128, 256, 512, 1024, 2048, 4096)


def fft_size(seconds: float) -> int:
    return 2 ** math.ceil(math.log2(max(seconds + 0.5, 2.7) * SR))


def decay_rate_jax(frequency, rates, multiplier=1.0):
    interp = jnp.interp(jnp.log(jnp.maximum(frequency, 1.0)), jnp.log(jnp.array(KNOTS)), rates)
    return jnp.maximum(interp * multiplier, MIN_RATE)


def fir_loss_jax(rates, f0):
    """Differentiable 65-tap homomorphic minimum-phase FIR matching string_loss.design_loss."""
    grid = jnp.linspace(0.0, SR / 2.0, 257)
    target = jnp.exp(-2.0 * decay_rate_jax(grid, rates) / f0)
    spectrum = target * jnp.exp(-2j * jnp.pi * grid * 64.0 / SR)
    linear = jnp.fft.irfft(spectrum, 512)[:129] * jnp.hamming(129)
    spec = jnp.fft.fft(linear, 32768)
    mag = jnp.sqrt(spec.real ** 2 + spec.imag ** 2 + 1e-18)
    log_mag = 0.5 * jnp.log(mag + 1e-7 * jnp.min(mag))
    cepstrum = jnp.fft.ifft(log_mag).real
    causal = jnp.concatenate((jnp.ones(1), jnp.full(16383, 2.0), jnp.ones(1), jnp.zeros(16383)))
    h = jnp.fft.ifft(jnp.exp(jnp.fft.fft(cepstrum * causal))).real[:65]
    spec_h = jnp.fft.fft(h, 32768)
    resp = jnp.sqrt(spec_h.real ** 2 + spec_h.imag ** 2 + 1e-18)
    bound = jnp.max(resp) + jnp.pi / 32768.0 * jnp.sum(jnp.arange(65) * jnp.abs(h))
    return h * jnp.minimum(1.0, (1.0 - 1e-7) / bound)


def discrete_loop_jax(f, pitch, rates, dispersion, stages):
    """Exact FIR, 3-stage dispersion cascade, and fundamental-compensated Thiran loop."""
    low = jnp.floor(pitch)
    fraction = pitch - low
    h = (1.0 - fraction) * fir_loss_jax(rates, 440.0 * 2.0 ** ((low - 69.0) / 12.0)) + fraction * fir_loss_jax(
        rates, 440.0 * 2.0 ** ((low + 1.0 - 69.0) / 12.0)
    )
    f0 = 440.0 * 2.0 ** ((pitch - 69.0) / 12.0)
    w0 = 2.0 * jnp.pi * f0 / SR
    phase = -jnp.angle(jnp.sum(h * jnp.exp(-1j * w0 * jnp.arange(65))))
    ds = jnp.concatenate((jnp.array([dispersion]), stages))
    phase = phase + jnp.sum(2.0 * jnp.arctan((1.0 - ds) / (1.0 + ds) * jnp.tan(w0 / 2.0)))
    delay = jnp.maximum(1.5, SR / f0 - phase / w0)
    integer = jnp.floor(delay - 0.5)
    t = jnp.tan(w0 / 2.0)
    u = jnp.tan(w0 * (delay - integer) / 2.0)
    a = (t - u) / (t + u)
    z = jnp.exp(-2j * jnp.pi * f / SR)
    loop = (z ** integer) * (a + z) / (1.0 + a * z) * jnp.fft.rfft(h, (len(f) - 1) * 2)
    for d in ds:
        loop = loop * (d + z) / (1.0 + d * z)
    return loop


def body_response_jax(f, q, config):
    """Parallel causal biquads for the circular skin drumhead and shallow bowl cavity."""
    z = jnp.exp(-2j * jnp.pi * f / SR)

    def add(total, mode):
        hz, t60, weight = mode
        r = jnp.exp(-jnp.log(1000.0) / (SR * t60))
        angle = 2.0 * jnp.pi * hz / SR
        b = 0.5 * (t60 / 0.12) * (1.0 - r) * jnp.abs(1.0 - r * jnp.exp(-2j * angle))
        return total + weight * b / (1.0 - 2.0 * r * jnp.cos(angle) * z + r * r * z * z), None

    response, _ = jax.lax.scan(add, jnp.zeros_like(z), (q["frequency"], q["t60"], q["gain"]))
    return config["pickups"]["string"] + config["pickups"]["head"] * 0.03931491719806966 * response


def initial_parameters(config, modes=40, shared_strings=False):
    """Select the strongest radiating circular Bessel membrane modes + bowl cavity."""
    _, _, _, weights = modal_coefficients(config)
    h = config["head"]
    frequencies = np.array(h["ratios"], dtype=np.float64) * float(h["fundamental_hz"])
    times = np.array(h["t60_seconds"], dtype=np.float64)
    energy = weights[:-1] ** 2 * times
    k_head = min(modes - 1, len(frequencies))
    chosen = np.sort(np.argsort(energy)[-k_head:])
    chosen = np.unique(np.r_[0, chosen])
    if len(chosen) > k_head:
        chosen = np.delete(chosen, int(np.argmin(energy[chosen[1:]])) + 1)
    fs = np.r_[frequencies[chosen], config["bowl"]["frequency_hz"]]
    ts = np.r_[times[chosen], config["bowl"]["t60_seconds"]]
    fundamental_weight = h["weights"][int(np.argmin(h["ratios"]))]
    ws = np.r_[np.array(h["weights"])[chosen] / fundamental_weight, config["bowl"]["weight"]]

    n_strings = len(config["strings"]["open_midi"])
    n_groups = 2 if shared_strings else n_strings
    rates = []
    for g in range(n_groups):
        s = 0 if g == 0 else (n_strings - 1 if shared_strings else g)
        f0 = 440.0 * 2.0 ** ((config["strings"]["open_midi"][s] - 69.0) / 12.0)
        mix = config["strings"]["loss_mix"][s]
        z = np.exp(-2j * np.pi * KNOTS / SR)
        rate = np.log(1000.0) / config["strings"]["t60"][s] - f0 * np.log(abs(1.0 - mix + mix * z))
        increments = np.diff(np.r_[MIN_RATE, rate])
        rates.append(np.log(np.maximum(increments, 0.02)))

    pos0 = config["excitation"]["pluck_position"]
    pos_logit = math.log((pos0 - 0.03) / (0.45 - pos0))
    params = dict(
        loss=jnp.array(rates, dtype=jnp.float64),
        stages=jnp.full((n_groups, 3), -1.4, dtype=jnp.float64),
        mode_frequency=jnp.zeros(len(fs), dtype=jnp.float64),
        mode_time=jnp.zeros(len(fs), dtype=jnp.float64),
        mode_gain=jnp.array(np.log(np.maximum(ws, 1e-4)), dtype=jnp.float64),
        width=jnp.zeros(n_groups, dtype=jnp.float64),
        corner=jnp.zeros(n_groups, dtype=jnp.float64),
        position=jnp.full(n_groups, pos_logit, dtype=jnp.float64),
        second_mix=jnp.full(n_groups, -1.6, dtype=jnp.float64),
        second_rate=jnp.full(n_groups, 0.35, dtype=jnp.float64),
        second_detune=jnp.full(n_groups, 0.35, dtype=jnp.float64),
    )
    return params, (fs, ts, ws), shared_strings


def _expand_groups(arr, n_strings, shared_strings):
    if not shared_strings:
        return arr
    w = jnp.linspace(0.0, 1.0, n_strings)
    if arr.ndim == 1:
        return (1.0 - w) * arr[0] + w * arr[1]
    return (1.0 - w[:, None]) * arr[0:1] + w[:, None] * arr[1:2]


def physical(p, base, config, shared_strings=False):
    fs, ts, _ = base
    n_strings = len(config["strings"]["open_midi"])
    rates_g = MIN_RATE + jnp.cumsum(jnp.exp(jnp.clip(p["loss"], -10.0, 8.0)), axis=-1)
    stages_g = -0.92 * jax.nn.sigmoid(p["stages"])
    width_g = (config["excitation"]["pick_ms"] / 1000.0) * jnp.exp(jnp.clip(p["width"], -2.2, 2.0))
    corner_g = config["excitation"]["lowpass_hz"] * jnp.exp(jnp.clip(p["corner"], -2.5, 1.3))
    pos_g = 0.03 + 0.42 * jax.nn.sigmoid(p["position"])
    pol_mix_g = 0.45 * jax.nn.sigmoid(p["second_mix"])
    pol_rate_g = jnp.exp(jnp.clip(p["second_rate"], -2.0, 2.2))
    pol_cents_g = 9.0 * jnp.tanh(p["second_detune"])
    return dict(
        rates=_expand_groups(rates_g, n_strings, shared_strings),
        stages=_expand_groups(stages_g, n_strings, shared_strings),
        width=_expand_groups(width_g, n_strings, shared_strings),
        corner=_expand_groups(corner_g, n_strings, shared_strings),
        position=_expand_groups(pos_g, n_strings, shared_strings),
        second_mix=_expand_groups(pol_mix_g, n_strings, shared_strings),
        second_rate=_expand_groups(pol_rate_g, n_strings, shared_strings),
        second_detune=_expand_groups(pol_cents_g, n_strings, shared_strings),
        frequency=jnp.clip(jnp.array(fs) * jnp.exp(0.28 * jnp.tanh(p["mode_frequency"])), 55.0, 20000.0),
        t60=jnp.clip(jnp.array(ts) * jnp.exp(jnp.clip(p["mode_time"], -2.5, 2.5)), 0.012, 1.0),
        gain=jnp.exp(jnp.clip(p["mode_gain"], -12.0, 6.0)),
    )


def twin_render(p, base, config, notes, samples, shared_strings=False):
    """Differentiable deployable twin with exact Numba discrete loop parity."""
    nfft = fft_size(samples / SR)
    f = jnp.fft.rfftfreq(nfft, 1.0 / SR)
    z = jnp.exp(-2j * jnp.pi * f / SR)
    q = physical(p, base, config, shared_strings=shared_strings)
    body = body_response_jax(f, q, config)
    strings = jnp.array([int(n["string"]) - 1 for n in notes], dtype=jnp.int32)
    freqs = jnp.array([float(n["frequency"]) for n in notes], dtype=jnp.float64)
    dispersion = jnp.array(config["strings"]["dispersion"], dtype=jnp.float64)

    def one(values):
        s, f0 = values
        pitch = 69.0 + 12.0 * jnp.log2(f0 / 440.0)
        loop = discrete_loop_jax(f, pitch, q["rates"][s], dispersion[s], q["stages"][s])
        string_resp = 1.0 / (1.0 - loop)

        second_pitch = pitch + q["second_detune"][s] / 100.0
        second_loop = discrete_loop_jax(
            f,
            second_pitch,
            jnp.maximum(q["rates"][s] * q["second_rate"][s], MIN_RATE),
            dispersion[s],
            q["stages"][s],
        )
        mix2 = q["second_mix"][s]

        alpha = 1.0 - jnp.exp(-2.0 * jnp.pi * jnp.minimum(q["corner"][s], 20000.0) / SR)
        pole = jnp.exp(-2.0 / (SR * q["width"][s]))
        pulse = (1.0 - pole) / (1.0 - pole * z) * alpha / (1.0 - (1.0 - alpha) * z)

        travel = jnp.maximum(1.0, q["position"][s] * SR / f0)
        comb = jnp.floor(travel)
        frac = travel - comb
        comb_delay = (1.0 - frac) * (z ** comb) + frac * (z ** (comb + 1.0))

        f0_2 = f0 * (2.0 ** (q["second_detune"][s] / 1200.0))
        travel2 = jnp.maximum(1.0, q["position"][s] * SR / f0_2)
        comb2 = jnp.floor(travel2)
        frac2 = travel2 - comb2
        comb_delay2 = (1.0 - frac2) * (z ** comb2) + frac2 * (z ** (comb2 + 1.0))

        spectrum = pulse * ((1.0 - mix2) * (1.0 - comb_delay) * string_resp + mix2 * (1.0 - comb_delay2) / (1.0 - second_loop))
        raw = jnp.fft.irfft(spectrum * body, nfft)[:samples]
        return raw * 0.05 / jnp.sqrt(jnp.mean(raw ** 2) + 1e-20)

    return jax.lax.map(jax.checkpoint(one), (strings, freqs))


def stft_mag(y, window):
    y32 = y.astype(jnp.float32)
    hop = window // 4
    padded = jnp.pad(y32, ((0, 0), (window // 2, window // 2)))
    starts = jnp.arange(0, y32.shape[-1], hop)
    frames = padded[:, starts[:, None] + jnp.arange(window)]
    win = jnp.hanning(window).astype(jnp.float32)
    spec = jnp.fft.rfft(frames * win, axis=-1)
    return jnp.sqrt(spec.real ** 2 + spec.imag ** 2 + 1e-10)


def prepare_loss(target, notes):
    spectra = tuple(stft_mag(target, w) for w in STFT_WINDOWS)
    freqs = np.fft.rfftfreq(4096, 1.0 / SR)
    masks = []
    for note in notes:
        partials = note["frequency"] * np.arange(1, 17)
        mask = (np.abs(freqs[None, :] - partials[:, None]) < SR / 4096.0 * 1.5).astype(np.float64)
        mask /= np.maximum(mask.sum(axis=-1, keepdims=True), 1.0)
        masks.append(mask)
    masks = jnp.array(masks, dtype=jnp.float32)
    envelopes = jnp.einsum("ntf,npf->ntp", spectra[-1], masks)
    weights = (jnp.max(envelopes, axis=1) > 0.01 * jnp.max(envelopes, axis=(1, 2))[:, None]).astype(jnp.float32)
    return spectra, masks, envelopes, weights


def loss_objective(predicted, prepared, p, base, shared_strings):
    target_specs, masks, envelopes, weights = prepared
    spectral = 0.0
    for w, ref in zip(STFT_WINDOWS, target_specs):
        est = stft_mag(predicted, w)
        floor = 0.001 * jnp.max(ref, axis=(1, 2), keepdims=True) + 1e-5
        log_l1 = jnp.mean(jnp.abs(jnp.log(est + floor) - jnp.log(ref + floor)))
        sc = jnp.mean(
            jnp.sqrt(jnp.sum((est - ref) ** 2, axis=(1, 2)) + 1e-8)
            / (jnp.sqrt(jnp.sum(ref ** 2, axis=(1, 2))) + 1e-8)
        )
        spectral = spectral + log_l1 + sc
    spectral = spectral / len(STFT_WINDOWS)

    pred_env = jnp.einsum("ntf,npf->ntp", stft_mag(predicted, 4096), masks)
    floor_e = 0.001 * jnp.max(envelopes, axis=1, keepdims=True) + 1e-5
    env_loss = jnp.sum(jnp.abs(jnp.log(pred_env + floor_e) - jnp.log(envelopes + floor_e)) * weights[:, None, :]) / (
        jnp.sum(weights) * envelopes.shape[1] + 1e-8
    )

    # Mild regularization on body gains, frequency drift, and adjacent-string smoothness.
    sparsity = 0.0025 * jnp.mean(jnp.exp(jnp.clip(p["mode_gain"], -12.0, 6.0)) / jnp.maximum(jnp.array(base[2]), 1e-3))
    prior = 0.003 * jnp.mean(p["mode_frequency"] ** 2) + 0.001 * jnp.mean(p["mode_time"] ** 2)
    smooth = 0.0
    if not shared_strings and p["loss"].shape[0] > 1:
        smooth = 0.01 * jnp.mean(jnp.diff(p["loss"], axis=0) ** 2) + 0.01 * jnp.mean(jnp.diff(p["corner"]) ** 2)
    return spectral + 0.30 * env_loss + sparsity + prior + smooth


def _resolve_clip_path(entry: dict, work_dir: Path | None = None) -> Path:
    raw = Path(entry["path"])
    if raw.exists():
        return raw
    if work_dir is not None:
        for candidate in (work_dir / raw.parent.name / raw.name, work_dir / raw.name):
            if candidate.exists():
                return candidate
    raise FileNotFoundError(f"audio clip not found: {raw} (work_dir={work_dir})")


def load_clips(notes, seconds, work_dir: Path | None = None):
    n_samp = round(seconds * SR)
    audio = []
    for n in notes:
        y, sr = sf.read(_resolve_clip_path(n, work_dir))
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != SR:
            g = math.gcd(sr, SR)
            y = signal.resample_poly(y, SR // g, sr // g)
        if len(y) < n_samp:
            y = np.pad(y, (0, n_samp - len(y)))
        else:
            y = y[:n_samp]
        y = y * (0.05 / max(float(np.sqrt(np.mean(y ** 2))), 1e-12))
        audio.append(y)
    return np.asarray(audio, dtype=np.float64)


def export_preset(p, base, seed_config, shared_strings, *, buzz_override=None, coupling_override=None):
    """Project fitted JAX parameters into a clean Soundbench kisir TOML dict."""
    q = physical(p, base, seed_config, shared_strings=shared_strings)
    cfg = copy.deepcopy(seed_config)
    freqs = np.asarray(q["frequency"], dtype=np.float64)
    t60s = np.asarray(q["t60"], dtype=np.float64)
    gains = np.asarray(q["gain"], dtype=np.float64)
    head_f = freqs[:-1]
    head_t = t60s[:-1]
    head_g = gains[:-1]
    order = np.argsort(head_f)
    head_f, head_t, head_g = head_f[order], head_t[order], head_g[order]
    f0_head = float(head_f[0])
    fundamental = max(float(head_g[0]), 1e-12)
    cfg["head"] = {
        "fundamental_hz": f0_head,
        "ratios": [float(x / f0_head) for x in head_f],
        "weights": [float(x) for x in head_g],
        "t60_seconds": [float(x) for x in head_t],
    }
    cfg["bowl"] = {
        "frequency_hz": float(freqs[-1]),
        "t60_seconds": float(t60s[-1]),
        "weight": float(gains[-1] / fundamental),
    }
    cfg["pickups"]["head"] = float(cfg["pickups"]["head"] * fundamental)

    rates = np.asarray(q["rates"], dtype=np.float64)
    cfg["strings"]["decay_hz"] = [float(x) for x in KNOTS]
    cfg["strings"]["decay_t60"] = [[float(math.log(1000.0) / r) for r in row] for row in rates]
    cfg["strings"]["dispersion_stages"] = [[float(v) for v in row] for row in np.asarray(q["stages"])]
    cfg["strings"]["polarization_mix"] = [float(v) for v in np.asarray(q["second_mix"])]
    cfg["strings"]["polarization_rate"] = [float(v) for v in np.asarray(q["second_rate"])]
    cfg["strings"]["polarization_cents"] = [float(v) for v in np.asarray(q["second_detune"])]

    widths_ms = np.clip(np.asarray(q["width"], dtype=np.float64) * 1000.0, 0.03, 4.95)
    corners = np.clip(np.asarray(q["corner"], dtype=np.float64), 100.0, 23900.0)
    positions = np.clip(np.asarray(q["position"], dtype=np.float64), 0.02, 0.48)
    cfg["excitation"]["pick_ms"] = float(np.median(widths_ms))
    cfg["excitation"]["lowpass_hz"] = float(np.median(corners))
    cfg["excitation"]["pluck_position"] = float(np.median(positions))
    cfg["excitation"]["pick_ms_strings"] = [float(v) for v in widths_ms]
    cfg["excitation"]["lowpass_hz_strings"] = [float(v) for v in corners]
    cfg["excitation"]["pluck_position_strings"] = [float(v) for v in positions]
    cfg["excitation"]["exponential_pick"] = 1
    cfg["excitation"]["fractional_pluck"] = True

    if buzz_override is not None:
        cfg["buzz"]["amount"] = float(buzz_override)
    if coupling_override is not None:
        cfg["bridge"]["coupling"] = float(coupling_override)
    return cfg


def calibrate_output_gain(cfg, target_rms=0.14):
    """Set engine.output_gain so a vel=90 pluck sits comfortably without clipping."""
    p0 = float(cfg["strings"]["open_midi"][len(cfg["strings"]["open_midi"]) // 2])
    ev = [[0, 0, len(cfg["strings"]["open_midi"]) // 2, 0, p0, 90, 0, 0, 0.0, 0.0, 1, 1.0]]
    y = kisir.render(ev, 1.0, 1, cfg)[0]
    rms = float(np.sqrt(np.mean(y[: SR // 2] ** 2) + 1e-20))
    peak = float(np.max(np.abs(y)))
    scale = target_rms / max(rms, 1e-12)
    if peak * scale > 0.72:
        scale = 0.72 / max(peak, 1e-12)
    cfg["engine"]["output_gain"] = float(cfg["engine"]["output_gain"] * scale)
    return cfg


def verify_parity(p, base, seed_config, fitted_cfg, notes, samples, shared_strings):
    """Verify exact dry Numba 48 kHz runtime parity vs JAX twin."""
    dry_cfg = copy.deepcopy(fitted_cfg)
    dry_cfg["excitation"]["position_jitter"] = 0.0
    dry_cfg["excitation"]["velocity_corner_exponent"] = 0.0
    dry_cfg["excitation"]["skin_thump_gain"] = 0.0
    dry_cfg["bridge"]["coupling"] = 0.0
    dry_cfg["bridge"]["head_feedback"] = 0.0
    dry_cfg["buzz"]["amount"] = 0.0
    dry_cfg["engine"].pop("peak_knee", None)
    dry_cfg["engine"].pop("peak_ceiling", None)

    jax_out = np.asarray(twin_render(p, base, seed_config, notes, samples, shared_strings=shared_strings))
    corrs, rel_errs = [], []
    for i, n in enumerate(notes):
        s_idx = int(n["string"]) - 1
        pitch = 69.0 + 12.0 * math.log2(float(n["frequency"]) / 440.0)
        ev = [[0, 0, s_idx, 0, pitch, 127, 0, 0, 0.0, 0.0, i + 1, 0.0]]
        nb = kisir.render(ev, samples / SR, 1, dry_cfg)[0][:samples]
        nb = nb * (0.05 / max(float(np.sqrt(np.mean(nb ** 2))), 1e-12))
        jx = jax_out[i]
        c = float(np.dot(nb, jx) / (np.linalg.norm(nb) * np.linalg.norm(jx) + 1e-20))
        rel = float(np.linalg.norm(nb - jx) / (np.linalg.norm(jx) + 1e-20))
        corrs.append(c)
        rel_errs.append(rel)
    return {
        "mean_corr": round(float(np.mean(corrs)), 6),
        "min_corr": round(float(np.min(corrs)), 6),
        "mean_rel_l2": round(float(np.mean(rel_errs)), 5),
        "max_rel_l2": round(float(np.max(rel_errs)), 5),
    }


def _pad_lufs(x, sr=SR):
    min_len = int(0.45 * sr)
    return x if len(x) >= min_len else np.pad(x, (0, min_len - len(x)))


def match_lufs(x, target_lufs=-23.0, sr=SR):
    meter = pyln.Meter(sr)
    y = np.asarray(x, dtype=np.float64)
    for _ in range(4):
        lu = float(meter.integrated_loudness(_pad_lufs(y, sr)))
        if not math.isfinite(lu) or abs(target_lufs - lu) < 0.01:
            break
        y = y * (10.0 ** ((target_lufs - lu) / 20.0))
    return y


def third_octave_db(audio, sr=SR, low_hz=100.0, high_hz=10000.0):
    nperseg = min(8192, len(audio))
    freqs, psd = signal.welch(audio, fs=sr, window="hann", nperseg=nperseg, noverlap=nperseg // 2)
    centers, levels = [], []
    for k in range(-12, 12):
        c = 1000.0 * (2.0 ** (k / 3.0))
        lo, hi = c / (2.0 ** (1.0 / 6.0)), c * (2.0 ** (1.0 / 6.0))
        if lo < low_hz or hi > high_hz:
            continue
        idx = np.flatnonzero((freqs >= lo) & (freqs < hi))
        if not len(idx):
            continue
        pwr = float(trapezoid(psd[idx], freqs[idx])) if len(idx) > 1 else float(psd[idx[0]] * sr / nperseg)
        centers.append(c)
        levels.append(10.0 * math.log10(max(pwr, 1e-24)))
    return np.array(centers), np.array(levels)


def schroeder_t20_t30(y, sr=SR):
    """Noise-floor-aware (Lundeby-style) Schroeder T20 and T30 in seconds."""
    e = np.asarray(y, dtype=np.float64) ** 2
    n = len(e)
    floor = float(np.median(e[int(0.85 * n) :])) if n > 4096 else 0.0
    e_clean = np.maximum(e - floor, 0.0)
    sch = np.cumsum(e_clean[::-1])[::-1]
    if sch[0] <= 1e-24:
        return float("nan"), float("nan")
    db = 10.0 * np.log10(sch / sch[0] + 1e-20)
    t = np.arange(n) / sr

    def slope_t60(hi_db, lo_db):
        i0 = int(np.argmax(db <= hi_db))
        i1 = int(np.argmax(db <= lo_db))
        if i1 <= i0 + 16 or db[i1] > lo_db + 0.5:
            return float("nan")
        slope, _ = np.polyfit(t[i0:i1], db[i0:i1], 1)
        return float(-60.0 / slope) if slope < -1e-6 else float("nan")

    return slope_t60(-5.0, -25.0), slope_t60(-5.0, -35.0)


def measure_pitch_cents(y, target_hz, sr=SR):
    seg = y[1200 : min(len(y), 33968)] if len(y) > 4800 else y
    n = min(len(seg), 32768)
    S = np.abs(np.fft.rfft(seg[:n] * np.hanning(n), 65536))
    ff = np.fft.rfftfreq(65536, 1.0 / sr)
    m = (ff > target_hz * 0.92) & (ff < target_hz * 1.08)
    if not np.any(m):
        return float("nan")
    k = int(np.flatnonzero(m)[np.argmax(S[m])])
    f_est = ff[k]
    if 1 <= k < len(S) - 1:
        a, b, c = math.log(S[k - 1] + 1e-12), math.log(S[k] + 1e-12), math.log(S[k + 1] + 1e-12)
        d = 0.5 * (a - c) / (a - 2.0 * b + c + 1e-12)
        if abs(d) < 1.0:
            f_est = (k + d) * sr / 65536.0
    return float(1200.0 * math.log2(max(f_est, 1e-6) / target_hz))


def evaluate_heldout(fitted_cfg, heldout_notes, seconds, out_dir: Path, work_dir: Path | None = None):
    """Render held-out notes on the Numba engine, loudness-match to -23 LUFS, and audit."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n_samp = round(seconds * SR)
    real_clips, model_clips = [], []
    per_note = []
    gap = np.zeros(round(0.30 * SR), dtype=np.float64)

    for i, n in enumerate(heldout_notes):
        yr, sr = sf.read(_resolve_clip_path(n, work_dir))
        if yr.ndim > 1:
            yr = yr.mean(axis=1)
        if sr != SR:
            g = math.gcd(sr, SR)
            yr = signal.resample_poly(yr, SR // g, sr // g)
        yr = np.pad(yr, (0, max(0, n_samp - len(yr))))[:n_samp]

        s_idx = int(n["string"]) - 1
        pitch = 69.0 + 12.0 * math.log2(float(n["frequency"]) / 440.0)
        ev = [[0, 0, s_idx, 0, pitch, 95, 0, 0, 0.0, 0.0, i + 1, 1.0]]
        ym = kisir.render(ev, seconds, 1, fitted_cfg)[0][:n_samp]

        yr_lu = match_lufs(yr, -23.0, SR)
        ym_lu = match_lufs(ym, -23.0, SR)
        meter = pyln.Meter(SR)
        lu_r = float(meter.integrated_loudness(_pad_lufs(yr_lu)))
        lu_m = float(meter.integrated_loudness(_pad_lufs(ym_lu)))

        c_hz, sp_r = third_octave_db(yr_lu)
        _, sp_m = third_octave_db(ym_lu)
        rmse_db = float(np.sqrt(np.mean((sp_m - sp_r) ** 2)))

        att_r = 20.0 * math.log10(max(np.sqrt(np.mean(yr_lu[:2640] ** 2)), 1e-12) / max(np.sqrt(np.mean(yr_lu[3600:12000] ** 2)), 1e-12))
        att_m = 20.0 * math.log10(max(np.sqrt(np.mean(ym_lu[:2640] ** 2)), 1e-12) / max(np.sqrt(np.mean(ym_lu[3600:12000] ** 2)), 1e-12))
        t20_r, t30_r = schroeder_t20_t30(yr_lu)
        t20_m, t30_m = schroeder_t20_t30(ym_lu)
        cents_err = measure_pitch_cents(ym_lu, float(n["frequency"]))
        erb_dist = float(erb_distance(erb_blocks(ym_lu, 0.0), erb_blocks(yr_lu, 0.0)))

        real_clips.append(yr_lu)
        model_clips.append(ym_lu)
        per_note.append(
            dict(
                midi=n["midi"],
                frequency_hz=n["frequency"],
                string=n["string"],
                source=n["source_name"],
                lufs_real=round(lu_r, 2),
                lufs_model=round(lu_m, 2),
                third_oct_rmse_db=round(rmse_db, 2),
                attack_sustain_real_db=round(att_r, 2),
                attack_sustain_model_db=round(att_m, 2),
                t20_real_s=round(t20_r, 3) if math.isfinite(t20_r) else None,
                t20_model_s=round(t20_m, 3) if math.isfinite(t20_m) else None,
                t30_real_s=round(t30_r, 3) if math.isfinite(t30_r) else None,
                t30_model_s=round(t30_m, 3) if math.isfinite(t30_m) else None,
                pitch_err_cents=round(cents_err, 2),
                erb_distance_pct=round(erb_dist, 2),
            )
        )

    real_cat = match_lufs(np.concatenate([x for c in real_clips for x in (c, gap)][:-1]), -23.0, SR)
    model_cat = match_lufs(np.concatenate([x for c in model_clips for x in (c, gap)][:-1]), -23.0, SR)
    pair_gap = np.zeros(round(0.40 * SR), dtype=np.float64)
    interleaved = []
    for yr_lu, ym_lu in zip(real_clips, model_clips):
        interleaved.extend([yr_lu, pair_gap, ym_lu, np.zeros(round(0.65 * SR), dtype=np.float64)])
    pair_audio = np.concatenate(interleaved[:-1])

    # Shared headroom guard without disturbing relative loudness.
    peak = max(float(np.max(np.abs(real_cat))), float(np.max(np.abs(model_cat))), float(np.max(np.abs(pair_audio))))
    if peak > 0.95:
        scale = 0.95 / peak
        real_cat *= scale
        model_cat *= scale
        pair_audio *= scale

    sf.write(out_dir / "real.wav", real_cat.astype(np.float32), SR, subtype="FLOAT")
    sf.write(out_dir / "model.wav", model_cat.astype(np.float32), SR, subtype="FLOAT")
    sf.write(out_dir / "real-vs-model-heldout.wav", pair_audio.astype(np.float32), SR, subtype="FLOAT")

    meter = pyln.Meter(SR)
    lu_real_all = float(meter.integrated_loudness(_pad_lufs(real_cat)))
    lu_model_all = float(meter.integrated_loudness(_pad_lufs(model_cat)))

    # 4-panel diagnostic PNG (real spec, model spec, floor-masked residual diff, 1/3-oct + decay overlay).
    _write_diagnostic_png(real_clips, model_clips, heldout_notes, per_note, out_dir / "diagnostic.png")

    def _med(key):
        vals = [r[key] for r in per_note if r[key] is not None and math.isfinite(r[key])]
        return round(float(np.median(vals)), 3) if vals else None

    summary = dict(
        heldout_count=len(per_note),
        lufs_real=round(lu_real_all, 2),
        lufs_model=round(lu_model_all, 2),
        lufs_diff=round(abs(lu_real_all - lu_model_all), 3),
        median_third_oct_rmse_db=_med("third_oct_rmse_db"),
        mean_third_oct_rmse_db=round(float(np.mean([r["third_oct_rmse_db"] for r in per_note])), 2),
        median_attack_sustain_real_db=_med("attack_sustain_real_db"),
        median_attack_sustain_model_db=_med("attack_sustain_model_db"),
        median_t20_real_s=_med("t20_real_s"),
        median_t20_model_s=_med("t20_model_s"),
        median_t30_real_s=_med("t30_real_s"),
        median_t30_model_s=_med("t30_model_s"),
        median_abs_pitch_err_cents=round(float(np.median([abs(r["pitch_err_cents"]) for r in per_note])), 2),
        median_erb_distance_pct=_med("erb_distance_pct"),
        per_note=per_note,
    )
    return summary


def _a_weight_db(f):
    f2 = np.asarray(f, dtype=np.float64) ** 2
    ra = (12194.0 ** 2) * (f2 ** 2) / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194.0 ** 2))
    return 20.0 * np.log10(np.maximum(ra, 1e-12)) + 2.0


def _write_diagnostic_png(real_clips, model_clips, notes, per_note, out_png: Path):
    """4-panel held-out diagnostic: Real spec, Model spec, floor-masked residual, 1/3-oct & decay."""
    # Concatenate held-out notes with short gaps for full-compass spectrogram inspection.
    gap = np.zeros(round(0.12 * SR), dtype=np.float64)
    yr_all = np.concatenate([x for c in real_clips for x in (c, gap)][:-1])
    ym_all = np.concatenate([x for c in model_clips for x in (c, gap)][:-1])

    n_fft, hop = 2048, 256
    freqs = np.fft.rfftfreq(n_fft, 1.0 / SR)
    aw = _a_weight_db(freqs)

    def spec_db(x):
        frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop] * np.hanning(n_fft)
        db = 20.0 * np.log10(np.abs(np.fft.rfft(frames, axis=1)) + 1e-9) + aw
        return db

    db_r = spec_db(yr_all)
    db_m = spec_db(ym_all)
    ref_max = max(float(db_r.max()), float(db_m.max()))
    db_r_rel = db_r - ref_max
    db_m_rel = db_m - ref_max
    # Noise-floor-masked residual diff (cyan = missing, amber = excess).
    floor_mask = -60.0
    diff = np.maximum(db_m_rel, floor_mask) - np.maximum(db_r_rel, floor_mask)

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2))
    dur = len(yr_all) / SR
    fmax = 8000.0
    ext = [0, dur, 0, SR / 2.0]

    im0 = axes[0, 0].imshow(db_r_rel.T, origin="lower", aspect="auto", vmin=-75, vmax=0, cmap="magma", extent=ext)
    axes[0, 0].set_ylim(0, fmax)
    axes[0, 0].set_title(f"Held-out Real ({len(notes)} unseen pitches, -23 LUFS)", fontsize=10)
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Frequency (Hz, A-wt)")
    fig.colorbar(im0, ax=axes[0, 0], label="dB re peak", fraction=0.04, pad=0.02)

    im1 = axes[0, 1].imshow(db_m_rel.T, origin="lower", aspect="auto", vmin=-75, vmax=0, cmap="magma", extent=ext)
    axes[0, 1].set_ylim(0, fmax)
    axes[0, 1].set_title("Held-out Kisir Model (48 kHz Numba, -23 LUFS)", fontsize=10)
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Frequency (Hz, A-wt)")
    fig.colorbar(im1, ax=axes[0, 1], label="dB re peak", fraction=0.04, pad=0.02)

    im2 = axes[1, 0].imshow(diff.T, origin="lower", aspect="auto", vmin=-18, vmax=18, cmap="PuOr_r", extent=ext)
    axes[1, 0].set_ylim(0, fmax)
    axes[1, 0].set_title("Floor-Masked Residual (Model - Real, +/-18 dB)", fontsize=10)
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("Frequency (Hz)")
    fig.colorbar(im2, ax=axes[1, 0], label="dB diff", fraction=0.04, pad=0.02)

    # Panel 4: Average 1/3-octave spectrum + Schroeder decay inset/summary.
    ax = axes[1, 1]
    c_hz, sp_r = third_octave_db(yr_all)
    _, sp_m = third_octave_db(ym_all)
    rmse_all = float(np.sqrt(np.mean((sp_m - sp_r) ** 2)))
    ax.semilogx(c_hz, sp_r, "o-", color="#111111", lw=2.0, ms=4, label="Real (held-out avg)")
    ax.semilogx(c_hz, sp_m, "s--", color="#1b9e77", lw=2.0, ms=4, label="Model (held-out avg)")
    ax.fill_between(c_hz, sp_r, sp_m, color="#1b9e77", alpha=0.15)
    ax.set_xlim(100, 10000)
    ax.set_xlabel("Frequency (Hz, 1/3-octave bands)")
    ax.set_ylabel("Band level (dB)")
    ax.set_title(f"1/3-Octave Spectrum (pooled RMSE = {rmse_all:.2f} dB)", fontsize=10)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", fontsize=8.5)

    med_rmse = float(np.median([r["third_oct_rmse_db"] for r in per_note]))
    med_erb = float(np.median([r["erb_distance_pct"] for r in per_note]))
    med_c = float(np.median([abs(r["pitch_err_cents"]) for r in per_note]))
    t30_r = np.nanmedian([r["t30_real_s"] if r["t30_real_s"] is not None else np.nan for r in per_note])
    t30_m = np.nanmedian([r["t30_model_s"] if r["t30_model_s"] is not None else np.nan for r in per_note])
    att_r = float(np.median([r["attack_sustain_real_db"] for r in per_note]))
    att_m = float(np.median([r["attack_sustain_model_db"] for r in per_note]))
    box = (
        f"Per-note med RMSE: {med_rmse:.2f} dB\n"
        f"ERB distance: {med_erb:.1f}%\n"
        f"Att/Sus: {att_r:.1f} vs {att_m:.1f} dB\n"
        f"T30: {t30_r:.2f} vs {t30_m:.2f} s\n"
        f"Pitch err: {med_c:.2f} c"
    )
    ax.text(
        0.97,
        0.96,
        box,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f8f5", edgecolor="#888888", alpha=0.92),
    )

    fig.suptitle("Soundbench Nubian Kisir — Held-Out Real vs Differentiable Physical Model", fontsize=12.5, y=0.995)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=120, bbox_inches="tight")
    plt.close(fig)


def render_etude(default_cfg, simsimiyya_cfg, out_wav: Path):
    """Render a 14-second showcase: Nubian pentatonic strum-and-block kisir + Suez simsimiyya."""
    # Part 1 (0..8.6 s): Hypnotic Nubian 5-string kisir pentatonic strum-and-block groove (112 BPM, D-E-G-A-B).
    bpm = 112.0
    beat = 60.0 / bpm
    half = beat / 2.0
    ev1 = []
    tok = 100
    # 4 bars of authentic Nubian syncopated kaf/aragid strum-and-block + ringing melody.
    pattern = [
        # (step_8th, kind, pitches, vel, dir, let_ring)
        (0, "strum", [50, 57], 96, "down", True),
        (1, "chuck", [], 78, "up", False),
        (2, "strum", [55], 90, "down", True),
        (3, "strum", [57], 84, "up", True),
        (4, "chuck", [], 82, "down", False),
        (5, "strum", [59], 92, "up", True),
        (6, "strum", [57, 50], 94, "down", True),
        (7, "pluck", [55], 76, "up", True),
    ]
    for bar in range(4):
        base_t = bar * 4.0 * beat
        for step, kind, pitches, vel, direction, lr in pattern:
            t = base_t + step * half
            if bar == 1 and step == 5:
                pitches = [62]  # D4 peak accent
            elif bar == 2 and step == 2:
                pitches = [52, 59]  # E3 + B3 open fifth
            elif bar == 3 and step in (5, 6):
                pitches = [55, 62] if step == 5 else [50, 57]
            if kind == "chuck":
                ev1.extend(kisir.chuck(t, default_cfg, velocity=vel, direction=direction, strum_ms=14.0, token=tok))
                tok += 8
            elif kind == "strum":
                ev1.extend(
                    kisir.strum_block(
                        t,
                        t + half * 1.6,
                        pitches,
                        default_cfg,
                        velocity=vel,
                        direction=direction,
                        strum_ms=15.5,
                        token=tok,
                        let_ring=lr,
                    )
                )
                tok += 8
            else:
                for p in pitches:
                    s = kisir.assign_string(p, default_cfg)
                    ev1.extend(kisir.note(t, t + half * 1.8, p, vel, s + 1, tok, direction=direction, let_ring=lr))
                    tok += 1
    # Final ringing Nubian open chord at bar 4 beat 1.
    t_end1 = 16.0 * beat
    ev1.extend(kisir.strum_block(t_end1, t_end1 + 1.1, [50, 55, 57, 59], default_cfg, velocity=92, direction="down", strum_ms=26.0, token=tok, let_ring=True))
    part1 = kisir.render(ev1, t_end1 + 1.4, 1, default_cfg)[0]

    # Part 2 (5.4 s): Sparkling Suez / Red Sea 7-string simsimiyya melody with Maqam Rast E-half-flat (-50c)!
    ev2 = []
    tok = 2000
    # Maqam Rast phrase on D (D-E-F#-G-A with neutral 3rd F#-half-flat = 65.5 -> 53.5/65.5, classic Red Sea dance!).
    sim_phrase = [
        (0.00, 62.0, 92, "down"),
        (0.22, 64.0, 86, "up"),
        (0.44, 65.5, 94, "down"),  # Quarter-tone neutral third!
        (0.72, 67.0, 96, "up"),
        (0.96, 65.5, 84, "down"),
        (1.18, 64.0, 88, "up"),
        (1.42, 62.0, 90, "down"),
        (1.75, 59.0, 85, "up"),
        (1.98, 62.0, 95, "down"),
        (2.22, 64.0, 88, "up"),
        (2.44, 67.0, 98, "down"),
        (2.70, 69.0, 94, "up"),
        (2.96, 67.0, 86, "down"),
        (3.20, 65.5, 90, "up"),
        (3.48, 64.0, 86, "down"),
        (3.74, 62.0, 96, "down"),
    ]
    for idx_n, (t, p, vel, direction) in enumerate(sim_phrase):
        if idx_n % 4 == 0:
            ev2.extend(kisir.strum_block(t, t + 0.45, [p, 50.0], simsimiyya_cfg, velocity=vel, direction=direction, strum_ms=13.0, token=tok, let_ring=True))
            tok += 10
        else:
            s = kisir.assign_string(p, simsimiyya_cfg)
            ev2.extend(kisir.note(t, t + 0.55, p, vel, s + 1, tok, direction=direction, let_ring=True))
            tok += 1
    ev2.extend(kisir.strum_block(4.05, 5.2, [50.0, 57.0, 62.0, 67.0], simsimiyya_cfg, velocity=94, direction="down", strum_ms=28.0, token=tok, let_ring=True))
    part2 = kisir.render(ev2, 5.4, 1, simsimiyya_cfg)[0]

    # Loudness-match both parts cleanly and crossfade-join into a ~14.5 s stereo showcase!
    p1 = match_lufs(part1, -18.5, SR)
    p2 = match_lufs(part2, -18.5, SR)
    gap = np.zeros(round(0.25 * SR), dtype=np.float64)
    joined = np.concatenate([p1, gap, p2])
    peak = float(np.max(np.abs(joined)))
    if peak > 0.92:
        joined *= 0.92 / peak
    # Dual-mono 48 kHz WAV matching Soundbench stem layout.
    stereo = np.column_stack([joined, joined])
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_wav, stereo.astype(np.float32), SR, subtype="FLOAT")
    return round(len(joined) / SR, 2)


def fit_corpus(corpus_path: Path, seed_path: Path, out_preset: Path, *, work_dir: Path | None = None, steps=260, lr=0.018, seconds=1.25, modes=40, shared_strings=False, buzz_export=0.14, coupling_export=0.0012):
    corpus = json.loads(corpus_path.read_text())
    clip_root = corpus_path.parent if work_dir is None else work_dir
    train_notes = [n for n in corpus if n["split"] == "train"]
    heldout_notes = [n for n in corpus if n["split"] == "heldout"]
    target_train = load_clips(train_notes, seconds, work_dir=clip_root)
    seed_cfg = load_config(seed_path)
    p, base, shared = initial_parameters(seed_cfg, modes=modes, shared_strings=shared_strings)
    prepared = prepare_loss(jnp.array(target_train), train_notes)

    schedule = optax.cosine_decay_schedule(init_value=lr, decay_steps=max(steps, 1), alpha=0.08)
    optimizer = optax.chain(optax.clip_by_global_norm(8.0), optax.adam(schedule))
    state = optimizer.init(p)
    n_samp = target_train.shape[-1]

    def objective(params):
        pred = twin_render(params, base, seed_cfg, train_notes, n_samp, shared_strings=shared)
        return loss_objective(pred, prepared, params, base, shared)

    @jax.jit
    def step_fn(params, opt_state):
        val, grad = jax.value_and_grad(objective)(params)
        updates, opt_state = optimizer.update(grad, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, val

    init_loss = float(objective(p))
    best_p, best_loss = p, init_loss
    t0 = time.monotonic()
    print(f"[{out_preset.stem}] JAX devices={jax.devices()} train={len(train_notes)} heldout={len(heldout_notes)} init_loss={init_loss:.4f}", flush=True)
    for k in range(steps):
        p_next, state, val = step_fn(p, state)
        loss_val = float(val)
        if not math.isfinite(loss_val):
            raise FloatingPointError(f"non-finite loss at step {k}")
        if loss_val < best_loss:
            best_p, best_loss = p, loss_val
        p = p_next
        if k % 25 == 0 or k == steps - 1:
            print(f"  step {k + 1:3d}/{steps}: loss={loss_val:.5f} (best={best_loss:.5f}) [{time.monotonic() - t0:.1f}s]", flush=True)
    final_loss = float(objective(p))
    if final_loss < best_loss:
        best_p, best_loss = p, final_loss

    # Dry fitted preset (exact parity check & held-out acoustic audit) + musical preset with buzz & coupling.
    dry_fitted = export_preset(best_p, base, seed_cfg, shared, buzz_override=0.0, coupling_override=0.0)
    dry_fitted = calibrate_output_gain(dry_fitted)
    parity = verify_parity(best_p, base, seed_cfg, dry_fitted, heldout_notes[:4], n_samp, shared)

    fitted_cfg = export_preset(best_p, base, seed_cfg, shared, buzz_override=buzz_export, coupling_override=coupling_export)
    fitted_cfg = calibrate_output_gain(fitted_cfg)

    out_preset.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# Differentiable JAX GPU fit for kisir/{out_preset.stem} (see presets/PROVENANCE.toml).\n"
        f"# Train pitches: {len(train_notes)}, held-out pitches: {len(heldout_notes)}, "
        f"loss {init_loss:.4f} -> {best_loss:.4f}.\n\n"
    )
    out_preset.write_text(header + tomli_w.dumps(fitted_cfg))
    load_config(out_preset)
    return dict(
        preset=str(out_preset),
        init_loss=round(init_loss, 5),
        best_loss=round(best_loss, 5),
        train_count=len(train_notes),
        heldout_count=len(heldout_notes),
        parity=parity,
        fitted_cfg=fitted_cfg,
        dry_fitted_cfg=dry_fitted,
        heldout_notes=heldout_notes,
        elapsed_s=round(time.monotonic() - t0, 1),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kisir-corpus", type=Path, required=True)
    parser.add_argument("--simsimiyya-corpus", type=Path, required=True)
    parser.add_argument("--seed-default", type=Path, required=True)
    parser.add_argument("--seed-simsimiyya", type=Path, required=True)
    parser.add_argument("--out-default", type=Path, required=True)
    parser.add_argument("--out-simsimiyya", type=Path, required=True)
    parser.add_argument("--auditions-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=260)
    parser.add_argument("--sim-steps", type=int, default=220)
    parser.add_argument("--seconds", type=float, default=1.25)
    parser.add_argument("--modes", type=int, default=40)
    args = parser.parse_args()

    work_dir_default = args.work_dir or args.kisir_corpus.parent
    work_dir_sim = args.work_dir or args.simsimiyya_corpus.parent

    res_default = fit_corpus(
        args.kisir_corpus,
        args.seed_default,
        args.out_default,
        work_dir=work_dir_default,
        steps=args.steps,
        lr=0.018,
        seconds=args.seconds,
        modes=args.modes,
        shared_strings=False,
        buzz_export=0.11,
        coupling_export=0.0012,
    )
    res_sim = fit_corpus(
        args.simsimiyya_corpus,
        args.seed_simsimiyya,
        args.out_simsimiyya,
        work_dir=work_dir_sim,
        steps=args.sim_steps,
        lr=0.018,
        seconds=args.seconds,
        modes=args.modes,
        shared_strings=True,
        buzz_export=0.05,
        coupling_export=0.0014,
    )

    # Evaluate shipped default kisir preset on its 6 strictly unseen held-out pitches.
    heldout_metrics = evaluate_heldout(
        res_default["fitted_cfg"],
        res_default["heldout_notes"],
        args.seconds,
        args.auditions_dir,
        work_dir=work_dir_default,
    )
    # Evaluate simsimiyya on its 3 unseen held-out pitches and retain its diagnostic plot.
    sim_eval_dir = args.auditions_dir / "_simsimiyya_check"
    sim_metrics = evaluate_heldout(
        res_sim["fitted_cfg"],
        res_sim["heldout_notes"],
        args.seconds,
        sim_eval_dir,
        work_dir=work_dir_sim,
    )
    sim_png = sim_eval_dir / "diagnostic.png"
    if sim_png.exists():
        sim_png.replace(args.auditions_dir / "simsimiyya_diagnostic.png")
    for p in sim_eval_dir.glob("*"):
        p.unlink()
    sim_eval_dir.rmdir()

    etude_dur = render_etude(res_default["fitted_cfg"], res_sim["fitted_cfg"], args.auditions_dir / "etude.wav")

    # Verify quarter-tone (-50c) accuracy through render_kisir / maqam pitchwheel contract.
    from soundbench import Note, render as api_render
    import mido

    midi_qt = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    midi_qt.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=500000))
    tr.append(mido.Message("pitchwheel", pitch=-2048, time=0))  # -50c half-flat
    tr.append(mido.Message("note_on", note=52, velocity=95, time=0))
    tr.append(mido.Message("note_off", note=52, velocity=0, time=960))
    qt_audio, _ = api_render("kisir", midi=midi_qt)
    target_e_hf = 440.0 * (2.0 ** ((51.5 - 69.0) / 12.0))
    qt_err = measure_pitch_cents(qt_audio[:, 0], target_e_hf, SR)

    report = dict(
        instrument="kisir",
        default_fit={k: v for k, v in res_default.items() if k not in ("fitted_cfg", "dry_fitted_cfg", "heldout_notes")},
        simsimiyya_fit={k: v for k, v in res_sim.items() if k not in ("fitted_cfg", "dry_fitted_cfg", "heldout_notes")},
        heldout_default=heldout_metrics,
        heldout_simsimiyya=sim_metrics,
        quarter_tone_pitchwheel_err_cents=round(qt_err, 2),
        etude_seconds=etude_dur,
    )
    (args.auditions_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print("\n=== KISIR FIT SUMMARY ===")
    print(json.dumps({
        "default_loss": f"{res_default['init_loss']} -> {res_default['best_loss']}",
        "default_parity": res_default["parity"],
        "default_heldout_rmse_db": heldout_metrics["median_third_oct_rmse_db"],
        "default_lufs": (heldout_metrics["lufs_real"], heldout_metrics["lufs_model"]),
        "default_erb_pct": heldout_metrics["median_erb_distance_pct"],
        "simsimiyya_loss": f"{res_sim['init_loss']} -> {res_sim['best_loss']}",
        "simsimiyya_parity": res_sim["parity"],
        "simsimiyya_heldout_rmse_db": sim_metrics["median_third_oct_rmse_db"],
        "quarter_tone_err_cents": round(qt_err, 2),
        "etude_seconds": etude_dur,
    }, indent=2))


if __name__ == "__main__":
    main()
