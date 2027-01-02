"""Differentiable JAX GPU stroke fitter for `hand-percussion` (`drums.measured_stroke`).

Fits modal frequencies, T60 decays, amplitudes, phases, velocity growth rates,
per-mode tension pitch-bend weights (`modes_bend_w`, `bend_cents`, `bend_ms`),
attack onset ramp (`attack_ms`), upper-mode shell bloom (`bloom_depth`,
`bloom_ms`), and 16 half-octave two-part transient noise bands (88 Hz–16 kHz)
jointly via Optax Adam on GPU/CPU to real recorded strokes, with held-out
velocity/take evaluation.

Stage 1 harvests modal peaks via dual-window FFT (long window for resolved low
and beating modes + early short window for crisp high impact modes, inspired by
Anomaly `blood-sound` MIT) combined with ESPRIT and zooming T60 regression.
Stage 2 refines all modal and noise parameters jointly under a multi-resolution
STFT, progressive time-windowed band-energy, and onset/decay envelope loss.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import soundfile as sf
from scipy.signal import resample_poly

from soundbench.scripts.models.drum_fit import level, poles
from soundbench.scripts.models.drums import band_masks, measured_stroke
from soundbench.scripts.models.jax_fit.losses import a_weight_linear, stft_mag_jax

SR = 48000

PROFILES = {
    "skin_low": dict(
        n_modes=16, fmin=38.0, fmax=2400.0, n_samples=72000,
        long_win_s=0.45, short_win_s=0.045, esprit_sr=4000, esprit_top=1200.0,
        max_t60=2.0, min_t60=0.025, init_bend_cents=32.0, init_bend_ms=28.0,
        init_attack_ms=1.4, max_attack_ms=3.5, init_bloom=0.0, allow_bloom=False,
        flat_weight=0.75, steps=550, lr=0.03,
    ),
    "skin_crisp": dict(
        n_modes=18, fmin=45.0, fmax=6000.0, n_samples=48000,
        long_win_s=0.22, short_win_s=0.032, esprit_sr=8000, esprit_top=2800.0,
        max_t60=1.0, min_t60=0.015, init_bend_cents=18.0, init_bend_ms=16.0,
        init_attack_ms=0.5, max_attack_ms=3.5, init_bloom=0.0, allow_bloom=False,
        flat_weight=0.55, steps=550, lr=0.03,
    ),
    "metal_open": dict(
        n_modes=32, fmin=1800.0, fmax=16500.0, n_samples=96000,
        long_win_s=0.85, short_win_s=0.040, esprit_sr=0, esprit_top=0.0,
        max_t60=15.0, min_t60=0.04, init_bend_cents=0.0, init_bend_ms=20.0,
        init_attack_ms=0.2, max_attack_ms=1.5, init_bloom=0.12, allow_bloom=True,
        flat_weight=0.45, steps=700, lr=0.025,
    ),
    "metal_choke": dict(
        n_modes=24, fmin=1800.0, fmax=16500.0, n_samples=24000,
        long_win_s=0.16, short_win_s=0.028, esprit_sr=0, esprit_top=0.0,
        max_t60=0.45, min_t60=0.012, init_bend_cents=0.0, init_bend_ms=15.0,
        init_attack_ms=0.2, max_attack_ms=1.5, init_bloom=0.04, allow_bloom=True,
        flat_weight=0.45, steps=550, lr=0.025,
    ),
}


def load_stroke_wav(path: Path, n_samples: int, pre_samples: int = 48) -> np.ndarray:
    """Load mono 48 kHz stroke aligned to its first contact, length `n_samples`."""
    x, sr = sf.read(path, always_2d=True)
    x = x.mean(1).astype(np.float64)
    if sr != SR:
        g = math.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g)
    peak = float(np.abs(x[:min(len(x), 2 * SR)]).max())
    if peak < 1e-8:
        return np.zeros(n_samples, dtype=np.float64)
    onset = int(np.argmax(np.abs(x) > 0.04 * peak))
    x = x[max(0, onset - pre_samples):]
    if len(x) < n_samples:
        x = np.pad(x, (0, n_samples - len(x)))
    else:
        x = x[:n_samples]
    return x


def _estimate_mode_t60(strokes: list[np.ndarray], freq_hz: float, min_t60: float, max_t60: float) -> float:
    """Zooming single-frequency Hann DFT envelope regression with tail floor guard."""
    win_n = max(128, min(4096, int(round(max(0.012, min(0.06, 6.0 / max(freq_hz, 35.0))) * SR))))
    hop = max(32, win_n // 4)
    n_tot = len(strokes[0])
    n_hops = max(6, (n_tot - win_n) // hop)
    n_hops = min(n_hops, 48)
    win = np.hanning(win_n)
    t_loc = np.arange(win_n) / SR
    osc = win * np.exp(-2j * np.pi * freq_hz * t_loc)
    e_sum = np.zeros(n_hops)
    for x in strokes:
        for h in range(n_hops):
            s0 = h * hop
            c = np.dot(x[s0:s0 + win_n], osc)
            e_sum[h] += float(c.real * c.real + c.imag * c.imag)
    e_mean = e_sum / max(len(strokes), 1)
    db = 10.0 * np.log10(e_mean + 1e-18)
    pk_idx = int(np.argmax(db[:max(3, n_hops // 4)]))
    pk_db = db[pk_idx]
    # Lundeby-style floor estimate from last quarter
    tail_floor = float(np.median(db[max(pk_idx + 2, 3 * n_hops // 4):])) + 6.0
    cutoff = max(pk_db - 32.0, tail_floor)
    times = (np.arange(n_hops) * hop + 0.5 * win_n) / SR
    valid = [h for h in range(pk_idx, n_hops) if db[h] > cutoff]
    if len(valid) < 3:
        valid = list(range(pk_idx, min(n_hops, pk_idx + 4)))
    if len(valid) < 2:
        return float(np.clip(0.12, min_t60, max_t60))
    slope = float(np.polyfit(times[valid], db[valid], 1)[0])
    if slope >= -1.5:
        return max_t60 * 0.8
    t60 = -60.0 / slope
    return float(np.clip(t60, min_t60, max_t60))


def harvest_initial_params(unit_strokes: list[np.ndarray], s_db: np.ndarray, cfg: dict) -> dict:
    """Stage 1: Dual-window spectral + ESPRIT mode harvest and residual noise init."""
    n_modes = cfg["n_modes"]
    fmin, fmax = cfg["fmin"], cfg["fmax"]
    n_samples = len(unit_strokes[0])

    # Build incoherent mean magnitude for robust peak harvesting across takes with varying phases
    n_long = min(n_samples, int(round(cfg["long_win_s"] * SR)))
    nfft_l = 1 << math.ceil(math.log2(max(n_long * 2, 8192)))
    mag_l = np.mean([np.abs(np.fft.rfft(x[:n_long] * np.hanning(n_long), n=nfft_l)) for x in unit_strokes], axis=0)

    # Direct peak harvest on incoherent mean spectrum (long + early short window)
    def harvest_from_mag(mag, nfft, lo_hz, hi_hz, k_want, min_cents):
        db = 20.0 * np.log10(mag + 1e-12)
        lo_b = max(2, int(math.floor(lo_hz / (SR / nfft))))
        hi_b = min(len(db) - 3, int(math.ceil(hi_hz / (SR / nfft))))
        cand = []
        for b in range(lo_b, hi_b):
            if db[b] >= db[b - 1] and db[b] >= db[b + 1]:
                nb = np.concatenate([db[max(1, b - 16):max(1, b - 2)], db[min(len(db) - 1, b + 3):min(len(db), b + 17)]])
                snr = db[b] - (float(np.median(nb)) if len(nb) else db[b] - 20.0)
                if snr > 4.0:
                    denom = db[b - 1] - 2.0 * db[b] + db[b + 1]
                    delta = float(np.clip(0.5 * (db[b - 1] - db[b + 1]) / denom, -0.5, 0.5)) if abs(denom) > 1e-9 else 0.0
                    cand.append((float((b + delta) * SR / nfft), float(db[b]), float(snr)))
        cand.sort(key=lambda r: -(r[1] + 0.3 * r[2]))
        out = []
        for fh, pk, _ in cand:
            if all(abs(1200.0 * math.log2(max(fh, 1.0) / max(cf, 1.0))) > min_cents for cf in out):
                out.append(fh)
            if len(out) >= k_want:
                break
        return out

    min_c = 12.0 if fmin >= 1000.0 else 38.0
    n_short = min(n_samples, int(round(cfg["short_win_s"] * SR)))
    nfft_s = 1 << math.ceil(math.log2(max(n_short * 2, 2048)))
    mag_s = np.mean([np.abs(np.fft.rfft(x[:n_short] * np.hanning(n_short), n=nfft_s)) for x in unit_strokes], axis=0)

    def add_unique(target_list: list[float], candidates: list[float], cap: int) -> None:
        for fh in candidates:
            if len(target_list) >= cap:
                break
            if all(abs(1200.0 * math.log2(max(fh, 1.0) / max(cf, 1.0))) > min_c for cf in target_list):
                target_list.append(fh)

    f_list: list[float] = []
    if fmin >= 1000.0:
        # Band-stratified brass harvest so high shimmer partials (5-16.5 kHz) are never starved by 2-3 kHz modes
        b1 = n_modes // 3
        b2 = n_modes // 3
        add_unique(f_list, harvest_from_mag(mag_l, nfft_l, fmin, 4500.0, b1, min_c), b1)
        add_unique(f_list, harvest_from_mag(mag_l, nfft_l, 4500.0, 10000.0, b2, min_c), len(f_list) + b2)
        add_unique(f_list, harvest_from_mag(mag_s, nfft_s, 4500.0, 10000.0, b2, min_c), b1 + b2)
        add_unique(f_list, harvest_from_mag(mag_l, nfft_l, 10000.0, fmax, n_modes, min_c), n_modes)
        add_unique(f_list, harvest_from_mag(mag_s, nfft_s, 10000.0, fmax, n_modes, min_c), n_modes)
        add_unique(f_list, harvest_from_mag(mag_l, nfft_l, fmin, fmax, n_modes, min_c), n_modes)
    else:
        # Reserve low-frequency body/cavity mode slots even on crisp rim/slap/pop strokes
        low_cap = 6 if fmax <= 3000.0 else 3
        low_hi = 320.0 if fmax <= 3000.0 else 280.0
        add_unique(f_list, harvest_from_mag(mag_l, nfft_l, fmin, low_hi, low_cap, min_c), low_cap)
        add_unique(f_list, harvest_from_mag(mag_l, nfft_l, low_hi * 0.85, fmax, int(n_modes * 0.75), min_c), int(n_modes * 0.85))
        add_unique(f_list, harvest_from_mag(mag_s, nfft_s, 500.0, fmax, n_modes, min_c * 1.2), n_modes)

    # Optional ESPRIT supplement for skins (catches damped low air/head modes cleanly)
    if cfg["esprit_sr"] > 0 and len(f_list) < n_modes:
        try:
            lsr = cfg["esprit_sr"]
            decim = SR // lsr
            low = [resample_poly(x, 1, decim)[:int(0.35 * lsr)] for x in unit_strokes]
            skip = int(0.004 * lsr)
            ef, _ = poles([lx[skip:] for lx in low], 2 * n_modes, lsr, cfg["esprit_top"], 120.0)
            for fh in ef:
                if len(f_list) >= n_modes:
                    break
                if fmin <= fh <= fmax and all(abs(1200.0 * math.log2(max(fh, 1.0) / max(cf, 1.0))) > min_c for cf in f_list):
                    f_list.append(float(fh))
        except Exception:
            pass

    # Pad any remaining slots with log-spaced frequencies inside [fmin, fmax]
    if len(f_list) < n_modes:
        grid = np.geomspace(fmin * 1.1, fmax * 0.9, n_modes * 3)
        for fh in grid:
            if len(f_list) >= n_modes:
                break
            if all(abs(1200.0 * math.log2(max(float(fh), 1.0) / max(cf, 1.0))) > min_c for cf in f_list):
                f_list.append(float(fh))

    modes_hz = np.sort(np.asarray(f_list[:n_modes], dtype=np.float64))
    modes_t60 = np.array([_estimate_mode_t60(unit_strokes, float(fh), cfg["min_t60"], cfg["max_t60"]) for fh in modes_hz])

    # Ridge least-squares initial amplitudes & phases on each training stroke
    n_fit = min(n_samples, int(round(max(cfg["long_win_s"], 0.35) * SR)))
    t_fit = np.arange(n_fit) / SR
    skip = min(int(round(cfg["init_attack_ms"] * 1e-3 * SR)), 120)
    rates = math.log(1000.0) / modes_t60
    phase = 2.0 * np.pi * np.outer(t_fit[skip:], modes_hz)
    decay = np.exp(-np.outer(t_fit[skip:], rates))
    B = np.concatenate([decay * np.cos(phase), decay * np.sin(phase)], axis=1)
    gram = B.T @ B
    reg = 0.04 * np.trace(gram) / len(gram) * np.eye(len(gram))
    amps_list, phases_list, resids = [], [], []
    for x in unit_strokes:
        coef = np.linalg.solve(gram + reg, B.T @ x[skip:n_fit])
        c, d = np.split(coef, 2)
        amps_list.append(np.hypot(c, d))
        phases_list.append(np.arctan2(-d, c))
        recon = np.zeros(n_fit)
        recon[skip:] = B @ coef
        resids.append(x[:n_fit] - recon)

    amps_arr = np.asarray(amps_list)
    modes_db_each = 20.0 * np.log10(amps_arr + 1e-6) + s_db[:, None]
    f_norm_init = np.log2(modes_hz / modes_hz[0]) / max(np.log2(modes_hz[-1] / modes_hz[0]), 0.5)
    if np.ptp(s_db) > 5.0 and len(s_db) >= 5:
        design = np.stack([np.ones_like(s_db), s_db], axis=1)
        sol = np.linalg.lstsq(design, modes_db_each, rcond=None)[0]
        modes_growth = np.clip(sol[1], 0.70, 1.55)
        modes_db = np.mean(modes_db_each - np.outer(s_db, modes_growth), axis=0)
    else:
        modes_growth = 0.92 + 0.30 * f_norm_init
        modes_db = np.mean(modes_db_each - np.outer(s_db, modes_growth), axis=0)
    modes_phase = np.angle(np.mean(np.exp(1j * np.asarray(phases_list)), axis=0))
    if len(unit_strokes) >= 3:
        strong = modes_db >= (modes_db.max() - 18.0)
        resid_db = modes_db_each[:, strong] - (modes_db[None, strong] + np.outer(s_db, modes_growth[strong]))
        init_scatter = float(np.clip(np.std(resid_db), 0.8, 2.8))
    else:
        init_scatter = 1.4

    # Taper bend weights from 1.0 at fundamental to 0.15 at top mode (0 for metal)
    if cfg["init_bend_cents"] > 0.0:
        f_ratio = np.log2(modes_hz / modes_hz[0]) / max(np.log2(modes_hz[-1] / modes_hz[0]), 0.5)
        modes_bend_w = np.clip(1.0 - 0.85 * f_ratio, 0.1, 1.0)
    else:
        modes_bend_w = np.zeros(n_modes)

    # Initial 16-band noise envelope from residual
    _, masks = band_masks(n_fit, SR)
    bands_db = np.full(16, -45.0)
    bands_fast_ms = np.full(16, 3.0)
    bands_slow_ms = np.full(16, 38.0)
    bands_slow_share = np.full(16, 0.08)
    for j in range(16):
        e_early, e_late = [], []
        for r in resids:
            bj = np.fft.irfft(np.fft.rfft(r) * masks[j], n_fit)
            e_early.append(float(np.mean(bj[:int(0.03 * SR)] ** 2)))
            e_late.append(float(np.mean(bj[int(0.03 * SR):int(0.15 * SR)] ** 2)))
        m_early = max(float(np.mean(e_early)), 1e-12)
        m_late = max(float(np.mean(e_late)), 1e-12)
        bands_db[j] = float(np.clip(10.0 * math.log10(m_early) + 6.0, -65.0, 12.0))
        ratio = m_late / (m_early + 1e-12)
        bands_slow_share[j] = float(np.clip(ratio * 0.5, 0.01, 0.6))
        bands_fast_ms[j] = 1.8 if j >= 8 else 4.0
        bands_slow_ms[j] = 80.0 if (cfg["fmin"] >= 1000.0 and j >= 9) else 35.0

    return dict(
        modes_hz=modes_hz,
        modes_t60=modes_t60,
        modes_db=np.clip(modes_db, -60.0, 20.0),
        modes_growth=modes_growth,
        modes_phase=modes_phase,
        modes_bend_w=modes_bend_w,
        bend_cents=float(cfg["init_bend_cents"]),
        bend_ms=float(cfg["init_bend_ms"]),
        attack_ms=float(cfg["init_attack_ms"]),
        bloom_depth=float(cfg["init_bloom"]),
        bloom_ms=14.0,
        scatter_db=init_scatter,
        bands_db=bands_db,
        bands_growth=np.ones(16),
        bands_fast_ms=bands_fast_ms,
        bands_slow_ms=bands_slow_ms,
        bands_slow_share=bands_slow_share,
    )


def _inv_sigmoid(y: np.ndarray, lo: float, hi: float) -> np.ndarray:
    u = np.clip((y - lo) / max(hi - lo, 1e-9), 1e-4, 1.0 - 1e-4)
    return np.log(u / (1.0 - u))


def _pack_raw(init: dict, cfg: dict) -> dict:
    return dict(
        d_log_f=jnp.zeros(len(init["modes_hz"]), dtype=jnp.float32),
        log_t60=jnp.asarray(np.log(np.clip(init["modes_t60"], cfg["min_t60"], cfg["max_t60"])), jnp.float32),
        modes_db=jnp.asarray(init["modes_db"], jnp.float32),
        modes_growth_u=jnp.asarray(_inv_sigmoid(init["modes_growth"], 0.65, 1.65), jnp.float32),
        phase_cos=jnp.asarray(np.cos(init["modes_phase"]), jnp.float32),
        phase_sin=jnp.asarray(np.sin(init["modes_phase"]), jnp.float32),
        bend_w_u=jnp.asarray(_inv_sigmoid(init["modes_bend_w"], 0.0, 1.25), jnp.float32),
        bend_cents_u=jnp.asarray(_inv_sigmoid(np.array(init["bend_cents"]), 0.0, 220.0), jnp.float32),
        log_bend_ms=jnp.asarray(math.log(max(init["bend_ms"], 4.0)), jnp.float32),
        log_attack_ms=jnp.asarray(math.log(np.clip(init["attack_ms"], 0.12, cfg["max_attack_ms"])), jnp.float32),
        bloom_depth_u=jnp.asarray(_inv_sigmoid(np.array(init["bloom_depth"]), 0.0, 0.25), jnp.float32),
        log_bloom_ms=jnp.asarray(math.log(np.clip(init["bloom_ms"], 3.0, 22.0)), jnp.float32),
        bands_db=jnp.asarray(init["bands_db"], jnp.float32),
        bands_growth_u=jnp.asarray(_inv_sigmoid(init["bands_growth"], 0.65, 1.65), jnp.float32),
        log_fast_ms=jnp.asarray(np.log(np.clip(init["bands_fast_ms"], 0.4, 25.0)), jnp.float32),
        log_slow_ms=jnp.asarray(np.log(np.clip(init["bands_slow_ms"], 8.0, 100.0)), jnp.float32),
        slow_share_u=jnp.asarray(_inv_sigmoid(init["bands_slow_share"], 0.001, 0.999), jnp.float32),
    )


def _unpack_jax(raw: dict, f0_anchor: jnp.ndarray, cfg: dict) -> dict:
    # Keep each mode within +-4.5% of its harvested spectral peak so it locks onto real resonances
    modes_hz = jnp.clip(f0_anchor * jnp.exp(0.045 * jnp.tanh(raw["d_log_f"])), cfg["fmin"] * 0.9, min(cfg["fmax"] * 1.05, 0.46 * SR))
    modes_t60 = jnp.clip(jnp.exp(raw["log_t60"]), cfg["min_t60"], cfg["max_t60"])
    modes_db = jnp.clip(raw["modes_db"], -80.0, 28.0)
    modes_growth = 0.65 + 1.00 * jax.nn.sigmoid(raw["modes_growth_u"])
    modes_phase = jnp.arctan2(raw["phase_sin"], raw["phase_cos"])
    modes_bend_w = 1.25 * jax.nn.sigmoid(raw["bend_w_u"]) if cfg["init_bend_cents"] > 0 else jnp.zeros_like(modes_hz)
    bend_cents = (220.0 * jax.nn.sigmoid(raw["bend_cents_u"])) if cfg["init_bend_cents"] > 0 else jnp.asarray(0.0, jnp.float32)
    bend_ms = jnp.clip(jnp.exp(raw["log_bend_ms"]), 4.0, 220.0)
    attack_ms = jnp.clip(jnp.exp(raw["log_attack_ms"]), 0.12, float(cfg["max_attack_ms"]))
    bloom_depth = (0.25 * jax.nn.sigmoid(raw["bloom_depth_u"])) if cfg["allow_bloom"] else jnp.asarray(0.0, jnp.float32)
    bloom_ms = jnp.clip(jnp.exp(raw["log_bloom_ms"]), 3.0, 22.0)
    bands_db = jnp.clip(raw["bands_db"], -80.0, 20.0)
    bands_growth = 0.65 + 1.00 * jax.nn.sigmoid(raw["bands_growth_u"])
    bands_fast_ms = jnp.clip(jnp.exp(raw["log_fast_ms"]), 0.4, 25.0)
    bands_slow_ms = jnp.maximum(bands_fast_ms + 2.0, jnp.clip(jnp.exp(raw["log_slow_ms"]), 8.0, 100.0))
    bands_slow_share = jax.nn.sigmoid(raw["slow_share_u"])
    return dict(
        modes_hz=modes_hz, modes_t60=modes_t60, modes_db=modes_db, modes_growth=modes_growth,
        modes_phase=modes_phase, modes_bend_w=modes_bend_w, bend_cents=bend_cents,
        bend_ms=bend_ms, attack_ms=attack_ms, bloom_depth=bloom_depth, bloom_ms=bloom_ms,
        bands_db=bands_db, bands_growth=bands_growth, bands_fast_ms=bands_fast_ms,
        bands_slow_ms=bands_slow_ms, bands_slow_share=bands_slow_share,
    )


def synth_batch_jax(p: dict, s_db: jnp.ndarray, t: jnp.ndarray, U_noise: jnp.ndarray) -> jnp.ndarray:
    """Exact differentiable JAX twin of `drums.measured_stroke` over batch `s_db` (B,) and noise draws (R, 16, N_noise)."""
    K = p["modes_hz"].shape[0]
    N = t.shape[0]
    N_noise = U_noise.shape[-1]
    t_n = t[:N_noise]

    strength = jnp.power(10.0, s_db / 20.0)
    fall = 1e3 / p["bend_ms"]
    bend = (jnp.power(2.0, p["bend_cents"] / 1200.0) - 1.0) * jnp.minimum(strength, 1.5) ** 2
    warp_delta = bend[:, None] * (1.0 - jnp.exp(-fall * t[None, :])) / fall
    phase_t = t[None, None, :] + p["modes_bend_w"][None, :, None] * warp_delta[:, None, :]

    amp = jnp.power(10.0, (p["modes_db"][None, :] + p["modes_growth"][None, :] * s_db[:, None]) / 20.0)
    decay = jnp.exp(-jnp.log(1000.0) * t[None, :] / p["modes_t60"][:, None])
    bloom_mask = (jnp.arange(K) > 0).astype(jnp.float32)[:, None]
    bloom = 1.0 - bloom_mask * p["bloom_depth"] * jnp.exp(-1e3 * t[None, :] / p["bloom_ms"])

    y_modes = jnp.sum(
        amp[:, :, None]
        * (decay * bloom)[None, :, :]
        * jnp.cos(2.0 * jnp.pi * p["modes_hz"][None, :, None] * phase_t + p["modes_phase"][None, :, None]),
        axis=1,
    )
    ramp = jnp.clip(t / (p["attack_ms"] * 1e-3), 0.0, 1.0)
    y_modes = y_modes * ramp[None, :]

    shape = (
        (1.0 - p["bands_slow_share"][:, None]) * jnp.exp(-1e3 * t_n[None, :] / p["bands_fast_ms"][:, None])
        + p["bands_slow_share"][:, None] * jnp.exp(-1e3 * t_n[None, :] / p["bands_slow_ms"][:, None])
    )
    b_gain = jnp.power(10.0, (p["bands_db"][None, :] + p["bands_growth"][None, :] * s_db[:, None]) / 20.0)
    b_env = b_gain[:, :, None] * jnp.sqrt(jnp.maximum(shape[None, :, :], 1e-12))
    y_noise = jnp.einsum("bjn,rjn->brn", b_env, U_noise)
    if N > N_noise:
        y_noise = jnp.pad(y_noise, ((0, 0), (0, 0), (0, N - N_noise)))
    return y_modes[:, None, :] + y_noise


def _precompute_band_noise(n_draws: int, n_noise: int, seed: int = 2027) -> np.ndarray:
    """Precompute `(R, 16, N_noise)` unit-variance half-octave filtered noise arrays."""
    rng = np.random.default_rng(seed)
    _, masks = band_masks(n_noise, SR)
    norms = np.sqrt((masks ** 2).sum(axis=1) / masks.shape[1])
    out = np.empty((n_draws, 16, n_noise), dtype=np.float32)
    for r in range(n_draws):
        spec = np.fft.rfft(rng.normal(size=n_noise))
        for j in range(16):
            out[r, j] = np.fft.irfft(spec * masks[j], n_noise) / max(float(norms[j]), 1e-12)
    return out


def _progressive_band_specs(n_samples: int):
    """Progressive time windows matching `drum_fit` + `blood-sound` drum_metrics."""
    raw_wins = [(0.0, 0.015), (0.015, 0.055), (0.055, 0.16), (0.16, 0.40), (0.40, 0.90), (0.90, 1.80)]
    wins = []
    for a, b in raw_wins:
        ia, ib = int(round(a * SR)), min(n_samples, int(round(b * SR)))
        if ib - ia >= 256:
            nfft = 1 << math.ceil(math.log2((ib - ia) * 2))
            _, masks = band_masks(nfft, SR)
            # Prepend a sub-bass band 35-88 Hz so 60-85 Hz tar/duff/dohola fundamentals are tracked explicitly
            f = np.fft.rfftfreq(nfft, 1.0 / SR)
            sub = np.where((f >= 32.0) & (f <= 92.0), np.sin(np.pi * np.clip((f - 32.0) / 60.0, 0.0, 1.0)), 0.0)
            all_m = np.vstack([sub[None, :], masks]).astype(np.float32)
            wins.append((ia, ib, nfft, jnp.asarray(np.hanning(ib - ia), jnp.float32), jnp.asarray(all_m ** 2, jnp.float32)))
    return wins


def fit_stroke_jax(
    strokes: list[np.ndarray],
    profile: str = "skin_low",
    *,
    steps: int | None = None,
    n_noise_draws: int = 2,
    seed: int = 2027,
    label: str = "stroke",
) -> dict:
    """Fit one stroke class to a list of mono 48 kHz recordings via JAX autodiff."""
    t0 = time.perf_counter()
    cfg = dict(PROFILES[profile])
    if steps is not None:
        cfg["steps"] = steps
    n_samples = cfg["n_samples"]

    # Trim/pad all strokes to n_samples
    clipped = [x[:n_samples] if len(x) >= n_samples else np.pad(x, (0, n_samples - len(x))) for x in strokes]
    lvls = np.array([level(x) for x in clipped], dtype=np.float64)
    top_db = float(lvls.max())
    s_db = lvls - top_db
    # Reference scale: loudest training stroke has 100ms RMS == 1.0 (0 dB), matching drum_fit.py
    targets = np.stack([x / (10.0 ** (top_db / 20.0)) for x in clipped], axis=0).astype(np.float32)
    unit_strokes = [x / (10.0 ** (l / 20.0)) for x, l in zip(clipped, lvls)]

    init = harvest_initial_params(unit_strokes, s_db, cfg)
    raw0 = _pack_raw(init, cfg)
    f0_anchor = jnp.asarray(init["modes_hz"], jnp.float32)
    s_db_j = jnp.asarray(s_db, jnp.float32)
    targets_j = jnp.asarray(targets, jnp.float32)  # (B, N)
    t_j = jnp.arange(n_samples, dtype=jnp.float32) / float(SR)
    n_noise = min(n_samples, SR)
    U_noise_j = jnp.asarray(_precompute_band_noise(n_noise_draws, n_noise, seed=seed), jnp.float32)
    prog_wins = _progressive_band_specs(n_samples)

    fft_sizes = (128, 256, 512, 1024, 2048, 4096) if n_samples >= 48000 else (128, 256, 512, 1024, 2048)
    fmin_loss = 35.0 if cfg["fmin"] < 100 else 250.0
    fmax_loss = 16500.0
    flat_w = float(cfg["flat_weight"])
    has_vel_span = bool(np.ptp(s_db) > 6.0 and len(s_db) >= 6)

    # Precompute target STFTs (with per-take -48 dB floor to exclude room-noise tails) and progressive band energies
    tgt_stfts = []
    for n_fft in fft_sizes:
        hop = n_fft // 4
        mt = stft_mag_jax(targets_j, n_fft, hop)  # (B, T, F)
        mt_floor = jnp.maximum(0.004 * jnp.max(mt, axis=(-2, -1), keepdims=True), 1e-5)
        freqs = jnp.fft.rfftfreq(n_fft, 1.0 / SR).astype(jnp.float32)
        mask = ((freqs >= fmin_loss) & (freqs <= fmax_loss)).astype(jnp.float32)
        w_a = a_weight_linear(freqs).astype(jnp.float32) * mask
        tgt_stfts.append((n_fft, hop, mt, mt_floor, mask, w_a))

    tgt_prog = []
    for ia, ib, nfft, win, m2 in prog_wins:
        seg = targets_j[:, ia:ib] * win[None, :]
        pw = jnp.abs(jnp.fft.rfft(seg, n=nfft, axis=-1)) ** 2
        bd = 10.0 * jnp.log10(jnp.einsum("bf,jf->bj", pw, m2) / float((ib - ia) ** 2) + 1e-13)
        tgt_prog.append((ia, ib, nfft, win, m2, bd))

    # Onset (1ms hop, first 80ms) & active decay (5ms hop, floored at -36.5 dB below peak so room hiss stays out)
    n_on = min(n_samples, int(0.08 * SR))
    hop_on = 48
    n_on_f = n_on // hop_on
    et_on = jnp.sqrt(jnp.mean(targets_j[:, :n_on_f * hop_on].reshape(targets_j.shape[0], n_on_f, hop_on) ** 2, axis=-1) + 1e-10)
    hop_dec = 240
    n_dec_f = n_samples // hop_dec
    et_dec = jnp.sqrt(jnp.mean(targets_j[:, :n_dec_f * hop_dec].reshape(targets_j.shape[0], n_dec_f, hop_dec) ** 2, axis=-1) + 1e-10)
    dec_floor = jnp.maximum(0.015 * jnp.max(et_dec, axis=-1, keepdims=True), 1e-4)

    def loss_fn(raw):
        p = _unpack_jax(raw, f0_anchor, cfg)
        pred = synth_batch_jax(p, s_db_j, t_j, U_noise_j)  # (B, R, N)

        # 1. Multi-resolution STFT loss (blend of unweighted/C-flat + A-weighted, floored at -48 dB)
        stft_loss = jnp.asarray(0.0, jnp.float32)
        for n_fft, hop, mt, mt_floor, mask, w_a in tgt_stfts:
            mp = stft_mag_jax(pred, n_fft, hop)  # (B, R, T, F)
            mt_b = mt[:, None, :, :]
            fl_b = mt_floor[:, None, :, :]
            sc_flat = jnp.linalg.norm((mt_b - mp) * mask, axis=(-2, -1)) / (jnp.linalg.norm(mt_b * mask, axis=(-2, -1)) + 1e-6)
            sc_a = jnp.linalg.norm((mt_b - mp) * w_a, axis=(-2, -1)) / (jnp.linalg.norm(mt_b * w_a, axis=(-2, -1)) + 1e-6)
            log_l1 = jnp.mean(
                jnp.abs(jnp.log(jnp.maximum(mp, fl_b)) - jnp.log(jnp.maximum(mt_b, fl_b))) * mask,
                axis=(-2, -1),
            ) / (jnp.mean(mask) + 1e-6)
            stft_loss = stft_loss + jnp.mean(flat_w * sc_flat + (1.0 - flat_w) * sc_a + 0.85 * log_l1)
        stft_loss = stft_loss / len(tgt_stfts)

        # 2. Progressive time-windowed band-energy dB loss (perceptual floor-masked)
        band_loss = jnp.asarray(0.0, jnp.float32)
        for ia, ib, nfft, win, m2, bd_t in tgt_prog:
            seg = pred[:, :, ia:ib] * win[None, None, :]
            pw = jnp.abs(jnp.fft.rfft(seg, n=nfft, axis=-1)) ** 2
            bd_p = 10.0 * jnp.log10(jnp.einsum("brf,jf->brj", pw, m2) / float((ib - ia) ** 2) + 1e-13)
            top = jnp.max(bd_t, axis=-1, keepdims=True)[:, None, :]
            w = jax.lax.stop_gradient(jnp.clip((jnp.maximum(bd_t[:, None, :], bd_p) - top + 45.0) / 30.0, 0.0, 1.0))
            diff = jnp.maximum(bd_p, top - 60.0) - jnp.maximum(bd_t[:, None, :], top - 60.0)
            band_loss = band_loss + jnp.sqrt(jnp.sum(w * diff * diff) / (jnp.sum(w) + 1e-6) + 1e-6)
        band_loss = band_loss / max(len(tgt_prog), 1)

        # 3. Fast onset (1ms) + active decay (5ms, -36.5 dB floor) log-RMS envelope loss
        ep_on = jnp.sqrt(jnp.mean(pred[:, :, :n_on_f * hop_on].reshape(pred.shape[0], pred.shape[1], n_on_f, hop_on) ** 2, axis=-1) + 1e-10)
        on_loss = jnp.mean(jnp.abs(jnp.log(ep_on + 2e-3) - jnp.log(et_on[:, None, :] + 2e-3)))
        ep_dec = jnp.sqrt(jnp.mean(pred[:, :, :n_dec_f * hop_dec].reshape(pred.shape[0], pred.shape[1], n_dec_f, hop_dec) ** 2, axis=-1) + 1e-10)
        df_b = dec_floor[:, None, :]
        dec_loss = jnp.mean(jnp.abs(jnp.log(jnp.maximum(ep_dec, df_b)) - jnp.log(jnp.maximum(et_dec[:, None, :], df_b))))

        # 4. Physical regularization (prevent velocity-growth overfitting on small take counts)
        phase_reg = 0.02 * jnp.mean((raw["phase_cos"] ** 2 + raw["phase_sin"] ** 2 - 1.0) ** 2)
        g_w = 0.15 if has_vel_span else 1.2
        f_norm = jnp.log2(p["modes_hz"] / jnp.min(p["modes_hz"]))
        f_norm = f_norm / (jnp.max(f_norm) + 1e-5)
        g_prior_m = 0.92 + 0.30 * f_norm
        g_prior_b = 0.90 + 0.35 * jnp.linspace(0.0, 1.0, 16)
        growth_reg = g_w * (jnp.mean((p["modes_growth"] - g_prior_m) ** 2) + jnp.mean((p["bands_growth"] - g_prior_b) ** 2))

        return stft_loss + 0.15 * band_loss + 0.65 * on_loss + 0.70 * dec_loss + phase_reg + growth_reg

    schedule = optax.cosine_decay_schedule(cfg["lr"], decay_steps=cfg["steps"], alpha=0.05)
    tx = optax.chain(optax.clip_by_global_norm(4.0), optax.adam(schedule))
    params = raw0
    opt_state = tx.init(params)
    val_and_grad = jax.jit(jax.value_and_grad(loss_fn))

    best_params = params
    best_val = float("inf")
    for step in range(1, cfg["steps"] + 1):
        val, grads = val_and_grad(params)
        vf = float(val)
        if math.isfinite(vf) and vf < best_val:
            best_val = vf
            best_params = params
        updates, opt_state = tx.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        if step == 1 or step % 150 == 0 or step == cfg["steps"]:
            print(f"[{label}] step {step:4d}/{cfg['steps']}: loss={vf:.4f} (best={best_val:.4f})", flush=True)

    p_best = _unpack_jax(best_params, f0_anchor, cfg)
    order = np.argsort(np.asarray(p_best["modes_hz"]))
    m_hz = np.asarray(p_best["modes_hz"], float)[order]
    m_t60 = np.asarray(p_best["modes_t60"], float)[order]
    m_db = np.asarray(p_best["modes_db"], float)[order]
    m_gr = np.asarray(p_best["modes_growth"], float)[order]
    m_ph = np.asarray(p_best["modes_phase"], float)[order]
    m_bw = np.asarray(p_best["modes_bend_w"], float)[order]

    # Take-to-take modal amplitude scatter estimated across training takes in Stage 1
    scatter = float(init["scatter_db"])

    d = dict(
        tune=1.0,
        modes_hz=m_hz,
        modes_t60=m_t60,
        modes_db=m_db,
        modes_growth=m_gr,
        modes_phase=m_ph,
        modes_bend_w=m_bw,
        bend_cents=float(p_best["bend_cents"]),
        bend_ms=float(p_best["bend_ms"]),
        attack_ms=float(p_best["attack_ms"]),
        bloom_depth=float(p_best["bloom_depth"]),
        bloom_ms=float(p_best["bloom_ms"]),
        scatter_db=round(scatter, 2),
        bands_db=np.asarray(p_best["bands_db"], float),
        bands_growth=np.asarray(p_best["bands_growth"], float),
        bands_fast_ms=np.asarray(p_best["bands_fast_ms"], float),
        bands_slow_ms=np.asarray(p_best["bands_slow_ms"], float),
        bands_slow_share=np.asarray(p_best["bands_slow_share"], float),
    )

    # Restore exact mean level (0 dB at strength = 1.0) under scatter_db, matching drum_fit.py
    excess = float(np.mean([level(measured_stroke(d, 1.0, SR, SR, np.random.default_rng(i))) for i in range(24)]))
    d["modes_db"] = d["modes_db"] - excess
    d["bands_db"] = d["bands_db"] - excess
    d["_fit_meta"] = dict(profile=profile, best_loss=round(best_val, 4), wall_s=round(time.perf_counter() - t0, 2), top_db=round(top_db, 2))
    return d


def stroke_to_toml(name: str, d: dict) -> str:
    """Format one fitted stroke as a `[strokes.<name>]` TOML table."""
    lines = [f"[strokes.{name}]"]
    digits = dict(
        modes_hz=1, modes_t60=3, modes_db=1, modes_growth=2, modes_phase=2, modes_bend_w=2,
        bands_db=1, bands_growth=2, bands_fast_ms=2, bands_slow_ms=1, bands_slow_share=4,
    )
    scalar_digits = dict(tune=2, bend_cents=1, bend_ms=1, attack_ms=2, bloom_depth=3, bloom_ms=1, scatter_db=1)
    order = [
        "tune", "modes_hz", "modes_t60", "modes_db", "modes_growth", "modes_phase", "modes_bend_w",
        "bend_cents", "bend_ms", "attack_ms", "bloom_depth", "bloom_ms", "scatter_db",
        "bands_db", "bands_growth", "bands_fast_ms", "bands_slow_ms", "bands_slow_share",
    ]
    for k in order:
        if k not in d:
            continue
        v = d[k]
        if np.isscalar(v):
            lines.append(f"{k} = {float(v):.{scalar_digits[k]}f}")
        else:
            lines.append(f"{k} = [" + ", ".join(f"{float(x):.{digits[k]}f}" for x in v) + "]")
    return "\n".join(lines)


def fit_dataset_manifest(
    manifest_path: Path,
    out_dir: Path,
    steps: int | None = None,
    only: set[str] | None = None,
) -> dict:
    """Fit every stroke entry in a JSON manifest (or only `only`, reusing cached JSONs) and write TOML + metrics."""
    manifest = json.loads(manifest_path.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    toml_parts = []
    prev_summary = json.loads((out_dir / "fit_summary.json").read_text()) if (out_dir / "fit_summary.json").exists() else {}
    summary = {}
    base_dir = manifest_path.parent

    if only is not None:
        unknown = only - set(manifest["strokes"])
        if unknown:
            raise ValueError(f"--only contains unknown strokes: {sorted(unknown)}")

    for stroke_name, spec in manifest["strokes"].items():
        profile = spec["profile"]
        n_samples = PROFILES[profile]["n_samples"]
        train_paths = [base_dir / p for p in spec["train"]]
        held_paths = [base_dir / p for p in spec.get("held_out", [])]
        cached_json = out_dir / f"{stroke_name}.json"

        if only is not None and stroke_name not in only and cached_json.exists():
            raw_cached = json.loads(cached_json.read_text())
            d = {k: (np.asarray(v, float) if isinstance(v, list) else float(v)) for k, v in raw_cached.items()}
            toml_parts.append(stroke_to_toml(stroke_name, d))
            meta = dict(prev_summary.get(stroke_name, {"profile": profile, "cached": True}))
            meta["n_train"] = len(train_paths)
            meta["n_held"] = len(held_paths)
            summary[stroke_name] = meta
            print(f"[skip-cached] {stroke_name} ({profile})", flush=True)
            continue

        train_wavs = [load_stroke_wav(p, n_samples) for p in train_paths]
        print(f"\n=== Fitting {stroke_name} ({profile}): {len(train_wavs)} train, {len(held_paths)} held-out ===", flush=True)
        d = fit_stroke_jax(train_wavs, profile=profile, steps=steps, label=stroke_name)
        meta = d.pop("_fit_meta")

        ser = {k: (float(v) if np.isscalar(v) else [float(x) for x in v]) for k, v in d.items()}
        cached_json.write_text(json.dumps(ser, indent=2))
        toml_parts.append(stroke_to_toml(stroke_name, d))
        summary[stroke_name] = dict(meta, n_train=len(train_wavs), n_held=len(held_paths))

    (out_dir / "fitted_strokes.toml").write_text("\n\n".join(toml_parts) + "\n")
    (out_dir / "fit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path, help="JSON manifest mapping strokes to profile, train, and held_out WAVs")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for fitted TOML and JSONs")
    ap.add_argument("--steps", type=int, default=None, help="Override optimization steps per stroke")
    ap.add_argument("--only", type=str, default=None, help="Comma-separated stroke names to fit (reuses cached JSONs for others)")
    args = ap.parse_args()
    only = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None
    print("JAX devices:", jax.devices(), flush=True)
    summary = fit_dataset_manifest(args.manifest, args.out, steps=args.steps, only=only)
    print("\n=== FIT COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
