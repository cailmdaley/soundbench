"""Unified GPU acoustic loss functions and stability metrics for Soundbench.

Shared across nonlinear oscillators (`chamber_winds`, `fiddle`) and linear
waveguide/modal instruments (`banjo`, `electric_guitar`, `bars`, `shaken`):
- A-weighted multi-resolution STFT loss (spectral convergence + log-mag L1)
- Slow modulation / per-partial beating spectrum loss (quantifies 0.5–10 Hz
  organic shimmer vs rigid phase-locked sawtooth buzz)
- Multi-scale log-RMS envelope + modulation-spectrum loss (phrase arcs & vibrato)
- Vectorized GPU Helmholtz slip/stuck stability metrics
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


def a_weight_linear(freqs):
    """IEC 61672 A-weighting amplitude gain (linear, normalized to 1 kHz)."""
    f2 = freqs * freqs
    num = (12194.0 ** 2) * (f2 * f2)
    den = (f2 + 20.6 ** 2) * jnp.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194.0 ** 2)
    ra = jnp.maximum(num / jnp.maximum(den, 1e-30), 1e-6)
    return ra * 1.2589254


def stft_mag_jax(x, n_fft, hop_length):
    """Differentiable batched or 1D STFT magnitude in pure JAX."""
    n = x.shape[-1]
    pad = (n_fft - (n % hop_length)) % hop_length + n_fft // 2
    x_pad = jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(n_fft // 2, pad)])
    n_frames = 1 + (x_pad.shape[-1] - n_fft) // hop_length
    starts = jnp.arange(n_frames) * hop_length
    idx = starts[:, None] + jnp.arange(n_fft)[None, :]
    frames = x_pad[..., idx]
    win = jnp.hanning(n_fft).astype(x.dtype)
    spec = jnp.fft.rfft(frames * win, axis=-1)
    return jnp.sqrt(spec.real * spec.real + spec.imag * spec.imag + jnp.asarray(1e-12, x.dtype))


def multi_scale_stft_loss(
    pred,
    target,
    fft_sizes=(256, 512, 1024, 2048, 4096),
    sr=48000.0,
    a_weighted=True,
    log_weight=1.0,
    sc_weight=1.0,
    fmin=60.0,
    fmax=14000.0,
):
    """Multi-resolution STFT loss (spectral convergence + log-magnitude L1)."""
    total = jnp.asarray(0.0, dtype=pred.dtype)
    for n_fft in fft_sizes:
        hop = n_fft // 4
        mp = stft_mag_jax(pred, n_fft, hop)
        mt = stft_mag_jax(target, n_fft, hop)
        freqs = jnp.fft.rfftfreq(n_fft, 1.0 / sr).astype(pred.dtype)
        mask = ((freqs >= fmin) & (freqs <= fmax)).astype(pred.dtype)
        w = (a_weight_linear(freqs).astype(pred.dtype) * mask) if a_weighted else mask
        mp_w = mp * w
        mt_w = mt * w
        sc = jnp.linalg.norm(mt_w - mp_w, axis=(-2, -1)) / (jnp.linalg.norm(mt_w, axis=(-2, -1)) + 1e-7)
        log_l1 = jnp.mean(
            jnp.abs(jnp.log(mp + 1e-5) - jnp.log(mt + 1e-5)) * mask,
            axis=(-2, -1),
        ) / (jnp.mean(mask) + 1e-7)
        total = total + sc_weight * sc + log_weight * log_l1
    return total / len(fft_sizes)


def envelope_and_mod_loss(pred, target, sr=48000.0, hop=480):
    """Time-domain log-RMS envelope + modulation-spectrum loss (phrase arcs, bow turns, vibrato AM)."""
    n = min(pred.shape[-1], target.shape[-1])
    n_frames = n // hop
    p_f = pred[..., :n_frames * hop].reshape(pred.shape[:-1] + (n_frames, hop))
    t_f = target[..., :n_frames * hop].reshape(target.shape[:-1] + (n_frames, hop))
    ep = jnp.sqrt(jnp.mean(p_f * p_f, axis=-1) + 1e-10)
    et = jnp.sqrt(jnp.mean(t_f * t_f, axis=-1) + 1e-10)
    ep_n = ep / (jnp.max(ep, axis=-1, keepdims=True) + 1e-7)
    et_n = et / (jnp.max(et, axis=-1, keepdims=True) + 1e-7)
    log_env = jnp.mean(jnp.abs(jnp.log(ep_n + 1e-3) - jnp.log(et_n + 1e-3)), axis=-1)

    mod_p = jnp.abs(jnp.fft.rfft(ep_n - jnp.mean(ep_n, axis=-1, keepdims=True), axis=-1))
    mod_t = jnp.abs(jnp.fft.rfft(et_n - jnp.mean(et_n, axis=-1, keepdims=True), axis=-1))
    mod_freqs = jnp.fft.rfftfreq(n_frames, hop / sr)
    mod_mask = ((mod_freqs >= 0.4) & (mod_freqs <= 15.0)).astype(pred.dtype)
    mod_loss = jnp.mean(
        jnp.abs(jnp.log(mod_p + 1e-4) - jnp.log(mod_t + 1e-4)) * mod_mask, axis=-1
    ) / (jnp.mean(mod_mask) + 1e-7)
    return log_env + 0.35 * mod_loss


def partial_beating_metrics(signal, f0, sr=48000.0, n_partials=8, hop=480, n_fft=4096):
    """Measure slow 0.5–10 Hz per-partial AM beating depth & inter-partial decorrelation.

    A frozen sawtooth ("bee") has near-zero per-partial slow AM or identically
    locked partials (correlation ~1.0); a real bowed string vibrating across
    steep wood-plate modes has rich 1.5–6 dB per-partial AM modulation with low
    inter-partial correlation as harmonics sweep across distinct modal slopes.
    """
    sig = np.asarray(signal, dtype=np.float64)
    if len(sig) < n_fft + 8 * hop:
        return dict(mean_mod_db=0.0, mean_low_band_depth=0.0, inter_partial_corr=1.0)
    n_frames = 1 + (len(sig) - n_fft) // hop
    frames = np.lib.stride_tricks.sliding_window_view(sig, n_fft)[::hop][:n_frames] * np.hanning(n_fft)
    mag = np.abs(np.fft.rfft(frames, axis=-1))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    bin_hz = freqs[1]

    tracks = []
    mod_depths_db = []
    slow_energies = []
    frame_rate = sr / float(hop)
    mod_f = np.fft.rfftfreq(n_frames, 1.0 / frame_rate)
    slow_band = (mod_f >= 0.8) & (mod_f <= 10.0)

    for h in range(1, n_partials + 1):
        fh = h * f0
        if fh > min(8000.0, sr * 0.4):
            break
        w = max(2, int(round(0.03 * fh / bin_hz)))
        c = int(round(fh / bin_hz))
        lo, hi = max(0, c - w), min(mag.shape[1], c + w + 1)
        amp = np.sqrt(np.sum(mag[:, lo:hi] ** 2, axis=-1) + 1e-24)
        db = 20.0 * np.log10(amp + 1e-12)
        # Detrend linear slope (fade/crescendo) to isolate oscillatory slow beating
        t_idx = np.arange(len(db), dtype=np.float64)
        slope, intercept = np.polyfit(t_idx, db, 1)
        detr = db - (slope * t_idx + intercept)
        mod_depths_db.append(float(np.std(detr)))
        # Slow modulation spectrum energy (0.8–10 Hz) normalized by frame count
        mspec = np.abs(np.fft.rfft(detr * np.hanning(len(detr)))) / max(len(detr), 1)
        slow_energies.append(float(np.sqrt(np.mean(mspec[slow_band] ** 2))) if slow_band.any() else 0.0)
        tracks.append(detr / (np.std(detr) + 1e-9))

    if len(tracks) >= 2:
        mat = np.stack(tracks)
        corr = np.corrcoef(mat)
        off_diag = corr[~np.eye(len(tracks), dtype=bool)]
        mean_corr = float(np.mean(np.abs(off_diag)))
    else:
        mean_corr = 1.0

    return dict(
        mean_mod_db=round(float(np.mean(mod_depths_db)) if mod_depths_db else 0.0, 3),
        mean_slow_band_db=round(float(np.mean(slow_energies)) if slow_energies else 0.0, 3),
        inter_partial_abs_corr=round(mean_corr, 3),
    )


def slow_modulation_loss_jax(pred, target, f0, sr=48000.0, n_partials=6, hop=480, n_fft=2048):
    """Differentiable GPU loss matching per-partial 0.8–10 Hz slow AM modulation spectra."""
    mp = stft_mag_jax(pred, n_fft, hop)  # (..., T, F)
    mt = stft_mag_jax(target, n_fft, hop)
    n_frames = mp.shape[-2]
    bin_hz = sr / float(n_fft)
    frame_rate = sr / float(hop)
    mod_f = jnp.fft.rfftfreq(n_frames, 1.0 / frame_rate)
    slow_mask = ((mod_f >= 0.8) & (mod_f <= 10.0)).astype(pred.dtype)

    h_idx = jnp.arange(1, n_partials + 1, dtype=pred.dtype)
    h_freqs = h_idx * f0
    offsets = jnp.arange(-4, 5, dtype=jnp.int32)
    centers = jnp.clip(jnp.round(h_freqs / bin_hz).astype(jnp.int32), 4, n_fft // 2 - 4)
    bins = centers[:, None] + offsets[None, :]  # (H, 9)

    # Extract per-partial log-amplitude envelope (..., T, H)
    ep = jnp.log(jnp.sqrt(jnp.sum(mp[..., bins] ** 2, axis=-1) + 1e-12) + 1e-6)
    et = jnp.log(jnp.sqrt(jnp.sum(mt[..., bins] ** 2, axis=-1) + 1e-12) + 1e-6)
    # Remove DC mean per partial
    ep = ep - jnp.mean(ep, axis=-2, keepdims=True)
    et = et - jnp.mean(et, axis=-2, keepdims=True)

    # Slow modulation spectrum per partial along time axis (-2)
    sp = jnp.abs(jnp.fft.rfft(ep, axis=-2)) / max(n_frames, 1)
    st = jnp.abs(jnp.fft.rfft(et, axis=-2)) / max(n_frames, 1)
    diff = jnp.abs(jnp.log(sp + 1e-4) - jnp.log(st + 1e-4)) * slow_mask[:, None]
    return jnp.mean(diff, axis=(-2, -1)) / (jnp.mean(slow_mask) + 1e-7)


def helmholtz_metrics_jax(stick_window, f0, rate=48000.0):
    """Vectorized GPU Helmholtz check matching `fiddle_player.helmholtz`."""
    slip = ~stick_window.astype(jnp.bool_)
    s_prev1 = jnp.concatenate([jnp.zeros_like(slip[..., :1]), slip[..., :-1]], axis=-1)
    s_next1 = jnp.concatenate([slip[..., 1:], jnp.zeros_like(slip[..., :1])], axis=-1)
    s_prev2 = jnp.concatenate([jnp.zeros_like(slip[..., :2]), slip[..., :-2]], axis=-1)
    s_next2 = jnp.concatenate([slip[..., 2:], jnp.zeros_like(slip[..., :2])], axis=-1)
    stick1 = (~slip) & s_prev1 & s_next1
    stick2_left = (~slip) & s_prev1 & (~s_next1) & s_next2
    stick2_right = (~slip) & s_prev2 & (~s_prev1) & s_next1
    slip_clean = slip | stick1 | stick2_left | stick2_right

    prev_c = jnp.concatenate([jnp.zeros_like(slip_clean[..., :1]), slip_clean[..., :-1]], axis=-1)
    next_c = jnp.concatenate([slip_clean[..., 1:], jnp.zeros_like(slip_clean[..., :1])], axis=-1)
    starts_ge2 = slip_clean & (~prev_c) & next_c
    episodes = jnp.sum(starts_ge2.astype(jnp.float32), axis=-1)
    duration_s = slip.shape[-1] / float(rate)
    slips_per_period = episodes / (duration_s * f0)
    stuck_frac = 1.0 - jnp.mean(slip_clean.astype(jnp.float32), axis=-1)
    return slips_per_period, stuck_frac
