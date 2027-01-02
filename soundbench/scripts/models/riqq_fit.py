"""Differentiable JAX GPU fitter and held-out evaluator for `tambourine/riqq`.

Fits `soundbench/presets/tambourine/riqq.toml` (MIDI 60–66: shake, dum, roll,
tak, ka, slap, jingle_hit) to staged recordings in `takes/takes.json`:

1. Measures initial Egyptian skin-head modes (150–2200 Hz) and hammered brass
   jingle modes (2.2–18.5 kHz) strictly from training takes.
2. Verifies JAX-vs-Numba runtime parity across all 7 keys (60–66).
3. Runs GPU-batched global exploration (Sobol + Differential Evolution) over
   PhISEM collision dynamics and stroke energy balances.
4. Runs end-to-end JAX autodiff (Optax Adam + cosine decay) jointly refining
   head/jingle modal frequencies, ring times, per-stroke weight vectors,
   tension pitch bend, flexural doublet splitting, dynamic brightness coupling,
   slap noise/choking, and collision parameters (straight-through Poisson).
5. Calibrates `engine.output_gain` for clipping-free velocity-127 headroom,
   writes `riqq.toml`, re-verifies parity, and exports held-out `-23 LUFS`
   real/model WAV pairs, an Egyptian maqsum/baladi `etude.wav`, a 4-panel
   `diagnostic.png`, and `metrics.json`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import soundfile as sf
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt, stft, welch

from soundbench.scripts.models import shaken
from soundbench.scripts.models.jax_fit.losses import multi_scale_stft_loss
from soundbench.scripts.models.jax_fit.optimize import run_gpu_global_fit, run_gradient_fit
from soundbench.scripts.models.jax_fit.report import match_lufs, _pad_for_lufs
from soundbench.scripts.models.note_random import note_rng

SR = 48000
ONSET_S = 0.025
ONSET_IDX = round(ONSET_S * SR)
N_SHORT = int(0.32 * SR)
N_LONG = int(1.05 * SR)
NFFT_SHORT = 1 << math.ceil(math.log2(N_SHORT + int(0.45 * SR)))
NFFT_LONG = 1 << math.ceil(math.log2(N_LONG + int(0.45 * SR)))
N_HEAD_MODES = 8
N_JINGLE_MODES = 20

HIGH_SOS = butter(4, 2000, "highpass", fs=SR, output="sos")
LOW_SOS = butter(4, [150, 2000], "bandpass", fs=SR, output="sos")
BROAD_SOS = butter(4, 120, "highpass", fs=SR, output="sos")

HI_BAND_EDGES = 2000.0 * (2.0 ** (np.arange(20) / 6.0))   # 19 sixth-octave bands 2–18 kHz
LO_BAND_EDGES = 150.0 * (2.0 ** (np.arange(23) / 6.0))    # 22 sixth-octave bands 150–1900 Hz

KEY_LABELS = {
    60: "shake", 61: "dum", 62: "roll", 63: "tak",
    64: "ka", 65: "slap", 66: "jingle_hit",
}
CLASS_WEIGHTS = {60: 1.0, 61: 1.4, 62: 1.0, 63: 1.3, 64: 1.0, 65: 1.2, 66: 1.3}


# ---------------------------------------------------------------------------
# Audio loading, alignment, and spectral/envelope measurements
# ---------------------------------------------------------------------------

def resolve_take_path(raw_path: str, takes_dir: Path) -> Path:
    p = Path(raw_path)
    if p.exists():
        return p
    alt = takes_dir / p.name
    if alt.exists():
        return alt
    raise FileNotFoundError(f"missing take WAV: {raw_path} (also checked {alt})")


def populate_take_weights(take: dict) -> dict:
    """Apply portable colour/low weights matching `fetch_refs.py` if absent."""
    t = dict(take)
    pitch = int(t["pitch"])
    group = t.get("group", "default")
    if "colour_weight" not in t:
        if pitch in (60, 62) or "shake" in group or "roll" in group:
            t["colour_weight"] = 0.0
        elif group.startswith("zill"):
            t["colour_weight"] = 0.6
        else:
            t["colour_weight"] = 1.0
    if "low_weight" not in t:
        if pitch in (60, 62) or group.startswith("zill"):
            t["low_weight"] = 0.05
        elif group == "wm_riq_jingle":
            t["low_weight"] = 0.25
        else:
            t["low_weight"] = 1.0
    return t


def align_riqq(y: np.ndarray, seconds: float, *, backtrack: bool = True, lead_s: float = ONSET_S) -> np.ndarray:
    """Align stroke onset (10% of 6-ms RMS envelope >120 Hz) to `lead_s` seconds."""
    y = np.asarray(y, dtype=np.float64)
    filt = sosfiltfilt(BROAD_SOS, y) if len(y) > 32 else y
    frames = np.sqrt(np.maximum(uniform_filter1d(filt ** 2, int(0.006 * SR)), 0.0))
    peak = float(frames.max()) if len(frames) else 0.0
    if peak <= 0.0:
        onset = 0
    elif backtrack:
        pk = int(frames.argmax())
        pre = np.flatnonzero(frames[:pk + 1] < peak * 0.1)
        onset = int(pre[-1] + 1) if len(pre) else 0
    else:
        onset = int(np.argmax(frames >= peak * 0.1))
    lead = round(lead_s * SR)
    y_al = np.r_[np.zeros(max(0, lead - onset)), y[max(0, onset - lead):]]
    n_out = round(seconds * SR)
    return np.r_[y_al, np.zeros(max(0, n_out - len(y_al)))][:n_out]


def load_take_audio(path: Path, *, pitch: int, seconds: float) -> np.ndarray:
    y, sr = sf.read(path, always_2d=True)
    y = y.mean(1).astype(np.float64)
    if sr != SR:
        y = resample_poly(y, SR, sr)
    return align_riqq(y, seconds, backtrack=(pitch != 62))


def _smoothed_spectrum(y: np.ndarray, start_s: float, end_s: float) -> tuple[np.ndarray, np.ndarray]:
    a, b = int(start_s * SR), min(len(y), int(end_s * SR))
    seg = y[a:b] if b > a + 64 else y
    n = 1 << 16
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n)) ** 2
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    cum = np.r_[0.0, np.cumsum(spec)]
    width = np.maximum(1, (freqs * (2.0 ** (1.0 / 24.0) - 2.0 ** (-1.0 / 24.0)) / freqs[1]).astype(int))
    lo = np.clip(np.arange(len(spec)) - width // 2, 0, len(spec) - 1)
    hi = np.clip(np.arange(len(spec)) + width // 2 + 1, 1, len(spec))
    smooth = (cum[hi] - cum[lo]) / (hi - lo)
    return freqs, 10.0 * np.log10(smooth + 1e-24)


def _band_decay_db_per_s(y: np.ndarray, hz: float, start_s: float, end_s: float) -> float:
    lo = max(25.0, hz * (2.0 ** (-1.0 / 18.0)))
    hi = min(0.48 * SR, hz * (2.0 ** (1.0 / 18.0)))
    if hi <= lo + 5.0:
        return 300.0
    sos = butter(2, [lo, hi], "bandpass", fs=SR, output="sos")
    band = sosfiltfilt(sos, y)
    w = int(0.008 * SR)
    e = 10.0 * np.log10(np.mean(band[:len(band) // w * w].reshape(-1, w) ** 2, axis=1) + 1e-16)
    t = (np.arange(len(e)) + 0.5) * 0.008
    use = (t >= start_s) & (t <= min(end_s, t[-1])) & (e > e.max() - 35.0)
    if np.sum(use) < 4:
        return 300.0
    return float(-np.polyfit(t[use], e[use], 1)[0])


def measure_initial_modes(
    takes: list[dict],
    audio_list: list[np.ndarray],
    train_idx: list[int],
    n_head: int = N_HEAD_MODES,
    n_jingle: int = N_JINGLE_MODES,
) -> tuple[tuple[list[float], list[float], list[float]], tuple[list[float], list[float], list[float]]]:
    """Measure initial head (150–2200 Hz) and hammered-brass jingle (2.2–18.5 kHz) modes from train takes."""
    dum_ys = [audio_list[i] for i in train_idx if takes[i]["pitch"] == 61]
    rim_ys = [audio_list[i] for i in train_idx if takes[i]["pitch"] in (63, 64)]
    head_ys = dum_ys + rim_ys

    specs_dum = [_smoothed_spectrum(y, ONSET_S, min(0.24, len(y) / SR)) for y in dum_ys]
    specs_rim = [_smoothed_spectrum(y, ONSET_S, min(0.22, len(y) / SR)) for y in (rim_ys or dum_ys)]
    freqs = specs_dum[0][0]
    mean_dum = 10.0 * np.log10(np.mean([10.0 ** (s / 10.0) for _, s in specs_dum], axis=0))
    mean_rim = 10.0 * np.log10(np.mean([10.0 ** (s / 10.0) for _, s in specs_rim], axis=0))
    mean_head = 10.0 * np.log10(0.5 * (10.0 ** (mean_dum / 10.0) + 10.0 ** (mean_rim / 10.0)))

    min_dist_lo = max(1, int(90.0 / freqs[1]))
    min_dist_hi = max(1, int(140.0 / freqs[1]))
    p_lo, _ = find_peaks(np.where((freqs >= 160) & (freqs < 950), mean_head, -300.0), prominence=1.5, distance=min_dist_lo)
    p_hi, _ = find_peaks(np.where((freqs >= 950) & (freqs <= 2180), mean_rim, -300.0), prominence=1.5, distance=min_dist_hi)
    sel_lo = sorted(p_lo, key=lambda idx: -mean_head[idx])[:max(4, n_head // 2)]
    sel_hi = sorted(p_hi, key=lambda idx: -mean_rim[idx])[:(n_head - len(sel_lo))]
    head_idx = sorted(set(sel_lo) | set(sel_hi))
    anchors = np.linspace(260.0, 2100.0, n_head)
    for a in anchors:
        if len(head_idx) >= n_head:
            break
        if not any(abs(freqs[k] - a) < 120.0 for k in head_idx):
            head_idx.append(int(round(a / freqs[1])))
    head_idx = sorted(head_idx)[:n_head]
    hf = freqs[head_idx]
    h_dec = np.array([np.median([_band_decay_db_per_s(y, f, ONSET_S + 0.01, 0.22) for y in head_ys]) for f in hf])
    ht60 = np.clip(60.0 / np.maximum(h_dec, 80.0), 0.035, 0.45)
    h_pow = 10.0 ** (mean_dum[head_idx] / 10.0)
    hw = np.sqrt(np.maximum(h_pow, 1e-18) / ht60)
    hw = np.clip(hw / max(float(hw.max()), 1e-12), 0.04, 1.0)

    jig_ys = [audio_list[i] for i in train_idx if takes[i]["colour_weight"] > 0.0 and takes[i]["pitch"] in (63, 64, 66)]
    if not jig_ys:
        jig_ys = [audio_list[i] for i in train_idx]
    specs_j = [_smoothed_spectrum(y, ONSET_S, min(0.24, len(y) / SR)) for y in jig_ys]
    j_mask = (freqs >= 2200.0) & (freqs <= 18500.0)
    norm_lin = []
    for _, s_db in specs_j:
        lin = 10.0 ** (s_db / 10.0)
        norm_lin.append(lin / max(float(np.mean(lin[j_mask])), 1e-24))
    mean_j = 10.0 * np.log10(np.mean(norm_lin, axis=0) + 1e-24)

    pj, _ = find_peaks(np.where(j_mask, mean_j, -300.0), prominence=1.2, distance=max(1, int(220.0 / freqs[1])))
    grid_edges = np.geomspace(2250.0, 18200.0, n_jingle + 1)
    j_idx = []
    for lo_e, hi_e in zip(grid_edges[:-1], grid_edges[1:]):
        in_bin = [k for k in pj if lo_e <= freqs[k] < hi_e]
        best = max(in_bin, key=lambda k: mean_j[k]) if in_bin else int(round(math.sqrt(lo_e * hi_e) / freqs[1]))
        j_idx.append(best)
    j_idx = sorted(set(j_idx))
    while len(j_idx) < n_jingle:
        extra = [k for k in sorted(pj, key=lambda k: -mean_j[k]) if k not in j_idx]
        j_idx.append(extra[0] if extra else int(round(np.random.default_rng(len(j_idx)).uniform(2400, 17800) / freqs[1])))
        j_idx = sorted(j_idx)
    j_idx = j_idx[:n_jingle]
    jf = freqs[j_idx]
    j_dec = np.array([np.median([_band_decay_db_per_s(y, f, ONSET_S + 0.008, 0.22) for y in jig_ys]) for f in jf])
    jt60 = np.clip(60.0 / np.maximum(j_dec, 120.0), 0.018, 0.14)
    j_pow = 10.0 ** (mean_j[j_idx] / 10.0)
    jw = np.sqrt(np.maximum(j_pow, 1e-18) / jt60)
    jw = np.clip(jw / max(float(jw.max()), 1e-12), 0.06, 1.0)

    return (hf.tolist(), ht60.tolist(), hw.tolist()), (jf.tolist(), jt60.tolist(), jw.tolist())


# ---------------------------------------------------------------------------
# Pure-JAX Exact Twin of `shaken.riqq_render`
# ---------------------------------------------------------------------------

def _combine_affine(left, right):
    a_l, b_l = left
    a_r, b_r = right
    return a_r * a_l, a_r * b_l + b_r


def _first_order_scan(a, b):
    """Exact parallel prefix scan solving z[t] = a[t] * z[t-1] + b[t] with z[-1] = 0."""
    _, z = jax.lax.associative_scan(_combine_affine, (a, b), axis=-1)
    return z


def dc_block_jax(x, sr=SR):
    """Exact twin of `lfilter([1, -1], [1, -exp(-2*pi*10/SR)], x)` via associative_scan."""
    dtype = x.dtype
    p = jnp.asarray(math.exp(-2.0 * math.pi * 10.0 / float(sr)), dtype)
    dx = jnp.concatenate([x[..., :1], x[..., 1:] - x[..., :-1]], axis=-1)
    a = jnp.broadcast_to(p, x.shape)
    return _first_order_scan(a, dx)


def contact_jax(n: int, sr: int, width_ms, dtype=jnp.float32):
    """Differentiable exact twin of `mallorca_percussion.contact`."""
    width = jnp.maximum(jnp.asarray(2.0, dtype), jnp.asarray(width_ms, dtype) * jnp.asarray(sr / 1000.0, dtype))
    idx = jnp.arange(n, dtype=dtype)
    phase = jnp.minimum(jnp.asarray(1.0, dtype), (idx + jnp.asarray(0.5, dtype)) / width)
    pulse = jnp.where(phase < jnp.asarray(1.0, dtype), jnp.sin(jnp.asarray(math.pi, dtype) * phase), jnp.asarray(0.0, dtype))
    return pulse / jnp.maximum(jnp.sum(pulse), jnp.asarray(1e-12, dtype))


def stroke_jax(n: int, sr: int, at_s, width_ms, energy, *, exact: bool = False, dtype=jnp.float32):
    """Raised-cosine PhISEM energy injection matching `shaken.stroke`."""
    idx = jnp.arange(n, dtype=dtype)
    if exact:
        w = jnp.maximum(jnp.asarray(2.0, dtype), jnp.round(jnp.asarray(width_ms, dtype) * jnp.asarray(sr / 1000.0, dtype)))
        start = jnp.maximum(jnp.asarray(0.0, dtype), jnp.round(jnp.asarray(at_s, dtype) * jnp.asarray(sr, dtype)) - jnp.floor(w / jnp.asarray(2.0, dtype)))
        u = (idx - start + jnp.asarray(0.5, dtype)) / w
        inside = (idx >= start) & (idx < start + w)
    else:
        w = jnp.maximum(jnp.asarray(2.0, dtype), jnp.asarray(width_ms, dtype) * jnp.asarray(sr / 1000.0, dtype))
        start = jnp.maximum(jnp.asarray(0.0, dtype), jnp.asarray(at_s, dtype) * jnp.asarray(sr, dtype) - jnp.asarray(0.5, dtype) * w)
        u = (idx - start + jnp.asarray(0.5, dtype)) / w
        inside = (u > jnp.asarray(0.0, dtype)) & (u < jnp.asarray(1.0, dtype))
    pulse = jnp.where(inside, jnp.sin(jnp.asarray(math.pi, dtype) * jnp.clip(u, 0.0, 1.0)) ** 2, jnp.asarray(0.0, dtype))
    return pulse * (jnp.asarray(energy, dtype) / jnp.maximum(jnp.sum(pulse), jnp.asarray(1e-12, dtype)))


def modal_head_stroke_jax(force, frequencies, t60, weights, bend_cents, bend_ms, sr=SR):
    """Exact differentiable twin of `shaken._modal_head_stroke` (no choke)."""
    dtype = force.dtype
    n = force.shape[-1]
    m_count = frequencies.shape[0]
    dt = jnp.asarray(1.0 / float(sr), dtype)
    valid = (frequencies < jnp.asarray(0.45 * sr, dtype)) & (weights > 0.0)
    r0 = jnp.exp(-jnp.asarray(math.log(1000.0), dtype) / (jnp.maximum(t60, jnp.asarray(1e-4, dtype)) * jnp.asarray(sr, dtype)))
    bend_w = jnp.asarray(1.0, dtype) - jnp.asarray(0.6, dtype) * (
        jnp.arange(m_count, dtype=dtype) / jnp.asarray(max(1.0, float(m_count - 1)), dtype)
    )
    b_st = jnp.asarray(bend_cents, dtype) * bend_w / jnp.asarray(1200.0, dtype)
    tau_b = jnp.maximum(jnp.asarray(1e-4, dtype), jnp.asarray(bend_ms, dtype) / jnp.asarray(1000.0, dtype))
    b_dec = jnp.exp(-dt / tau_b)
    t_idx = jnp.arange(n, dtype=dtype)
    b_env = jnp.power(b_dec, t_idx)
    b_env = jnp.where(b_env > jnp.asarray(1e-5, dtype), b_env, jnp.asarray(0.0, dtype))
    w_const = jnp.asarray(2.0 * math.pi, dtype) * frequencies * dt
    wi = w_const[:, None] * jnp.exp2(b_st[:, None] * b_env[None, :])
    a = jax.lax.complex(r0[:, None] * jnp.cos(wi), r0[:, None] * jnp.sin(wi))
    b = jax.lax.complex(jnp.broadcast_to(force[None, :], (m_count, n)), jnp.zeros((m_count, n), dtype))
    z = _first_order_scan(a, b)
    w_eff = jnp.where(valid, weights, jnp.asarray(0.0, dtype))
    return jnp.sum(w_eff[:, None] * z.real, axis=0)


def bandpass_direct_zill_jax(
    force, tuning_j, signs_j, frequencies, t60, weights,
    doublet_cents, loud_bright_db, bright_pivot_hz, vel_frac, sr=SR,
):
    """Exact differentiable twin of `shaken._bandpass_direct_zill` (no choke)."""
    dtype = force.dtype
    n = force.shape[-1]
    dt = jnp.asarray(1.0 / float(sr), dtype)
    use_doublet = jnp.asarray(doublet_cents, dtype) > jnp.asarray(1e-4, dtype)
    d_hi = jnp.where(use_doublet, jnp.exp2(jnp.asarray(doublet_cents, dtype) / jnp.asarray(2400.0, dtype)), jnp.asarray(1.0, dtype))
    d_lo = jnp.asarray(1.0, dtype) / d_hi
    d_scale = jnp.where(use_doublet, jnp.asarray(0.7071067811865476, dtype), jnp.asarray(1.0, dtype))

    bf = jnp.power(jnp.clip(jnp.asarray(vel_frac, dtype), 0.0, 1.0), jnp.asarray(1.2, dtype))
    lin_delta = jnp.where(
        jnp.asarray(loud_bright_db, dtype) > jnp.asarray(1e-4, dtype),
        jnp.power(jnp.asarray(10.0, dtype), jnp.asarray(loud_bright_db, dtype) / jnp.asarray(20.0, dtype)) - jnp.asarray(1.0, dtype),
        jnp.asarray(0.0, dtype),
    )
    u_f = jax.nn.sigmoid(jnp.asarray(4.0, dtype) * jnp.log(jnp.maximum(frequencies, 20.0) / jnp.maximum(jnp.asarray(bright_pivot_hz, dtype), 200.0)))
    scale_m = jnp.asarray(1.0, dtype) + lin_delta * u_f * bf

    f_base = frequencies * jnp.asarray(tuning_j, dtype)
    base_ok = f_base < jnp.asarray(0.45 * sr, dtype)

    def _run_sub(f_mul, t_mul, sgn_mul):
        f = f_base * f_mul
        ok = base_ok & (f < jnp.asarray(0.45 * sr, dtype))
        tm = jnp.maximum(t60 * jnp.asarray(t_mul, dtype), jnp.asarray(1e-4, dtype))
        r0 = jnp.exp(-jnp.asarray(math.log(1000.0), dtype) / (tm * jnp.asarray(sr, dtype)))
        w = jnp.asarray(2.0 * math.pi, dtype) * f * dt
        gain = jnp.where(ok, weights * d_scale * (signs_j * jnp.asarray(sgn_mul, dtype)) * scale_m, jnp.asarray(0.0, dtype))
        a = jax.lax.complex(
            jnp.broadcast_to((r0 * jnp.cos(w))[:, None], (frequencies.shape[0], n)),
            jnp.broadcast_to((r0 * jnp.sin(w))[:, None], (frequencies.shape[0], n)),
        )
        b = jax.lax.complex(gain[:, None] * force[None, :], jnp.zeros((frequencies.shape[0], n), dtype))
        z = _first_order_scan(a, b)
        return jnp.sum(z.imag, axis=0)

    out0 = _run_sub(jnp.where(use_doublet, d_lo, 1.0), 1.0, 1.0)
    out1 = jnp.where(use_doublet, _run_sub(d_hi, 0.92, -1.0), jnp.asarray(0.0, dtype))
    return out0 + out1


def collide_speed_scan_jax(injection, brake, gamma0, friction, sr=SR):
    """Exact differentiable rattle-speed scan v[t] matching `shaken._collide_friction_vel`."""
    dtype = injection.dtype
    dt = jnp.asarray(1.0 / float(sr), dtype)
    g0 = jnp.asarray(gamma0, dtype)
    fr = jnp.asarray(friction, dtype)
    zero = jnp.asarray(0.0, dtype)
    eps = jnp.asarray(1e-30, dtype)

    def step(v, inp):
        inj, brk = inp
        v_in = jnp.where(inj > zero, jnp.sqrt(jnp.maximum(v * v + inj, eps)), v)
        v_dec = v_in * jnp.exp(-(g0 + brk) * dt) - fr * dt
        v_next = jnp.where(v_in > zero, jnp.maximum(zero, v_dec), zero)
        return v_next, v_next

    _, v_arr = jax.lax.scan(step, zero, (injection, brake), unroll=8)
    return v_arr


def poisson_hits_jax(expected, uniform):
    """Exact bit-for-bit twin of Numba Poisson inverse-CDF draw in `_collide_friction_vel`."""
    dtype = expected.dtype
    zero = jnp.asarray(0.0, dtype)
    e_safe = jnp.where((expected > zero) & (expected <= jnp.asarray(50.0, dtype)), expected, zero)
    prob0 = jnp.exp(-e_safe)

    def body(k, carry):
        prob, cum, hits = carry
        active = (uniform > cum) & (prob > zero)
        prob_n = jnp.where(active, prob * (e_safe / jnp.asarray(k, dtype)), prob)
        cum_n = jnp.where(active, cum + prob_n, cum)
        hits_n = hits + active.astype(jnp.int32)
        return prob_n, cum_n, hits_n

    _, _, hits_small = jax.lax.fori_loop(
        1, 96, body, (prob0, prob0, jnp.zeros(expected.shape, dtype=jnp.int32))
    )
    hits_big = jnp.rint(expected).astype(jnp.int32)
    return jnp.where(expected > jnp.asarray(50.0, dtype), hits_big, jnp.where(expected > zero, hits_small, jnp.int32(0)))


def collide_impulses_jax(injection, brake, gamma0, friction, rate, uniform, size, *, straight_through: bool = True, sr=SR):
    """Return `(imp_base, imp_hi)` per sample, with exact forward pass and optional straight-through gradient."""
    dtype = injection.dtype
    dt = jnp.asarray(1.0 / float(sr), dtype)
    v = collide_speed_scan_jax(injection, brake, gamma0, friction, sr=sr)
    expected = jnp.asarray(rate, dtype) * v * dt
    hits = jax.lax.stop_gradient(poisson_hits_jax(expected, uniform))
    has_hit = hits > 0
    root_hits = jnp.sqrt(hits.astype(dtype))
    if straight_through:
        e_safe = jnp.maximum(expected, jnp.asarray(1e-12, dtype))
        st_factor = jnp.sqrt(e_safe / jax.lax.stop_gradient(e_safe))
        imp = jnp.where(has_hit, v * size * root_hits * st_factor, jnp.asarray(0.0, dtype))
    else:
        imp = jnp.where(has_hit, v * size * root_hits, jnp.asarray(0.0, dtype))
    bf = jnp.power(jnp.minimum(jnp.asarray(1.0, dtype), v / jnp.asarray(0.85, dtype)), jnp.asarray(1.2, dtype))
    return imp, imp * bf


def build_jingle_bank_tf(
    nfft: int, tuning, signs, frequencies, t60, weights,
    doublet_cents, loud_bright_db, bright_pivot_hz, sr=SR,
):
    """Precompute `(H_base, H_hi)` of shape `(objects, nfft//2+1)` shared across all takes."""
    dtype = frequencies.dtype
    freqs_grid = jnp.fft.rfftfreq(nfft, 1.0 / float(sr)).astype(dtype)
    om = jnp.asarray(2.0 * math.pi, dtype) * freqs_grid / jnp.asarray(sr, dtype)
    z1 = jax.lax.complex(jnp.cos(om), -jnp.sin(om))
    z2 = z1 * z1
    one_minus_z2 = jnp.asarray(1.0, dtype) - z2

    use_doublet = jnp.asarray(doublet_cents, dtype) > jnp.asarray(1e-4, dtype)
    d_hi = jnp.where(use_doublet, jnp.exp2(jnp.asarray(doublet_cents, dtype) / jnp.asarray(2400.0, dtype)), jnp.asarray(1.0, dtype))
    d_lo = jnp.asarray(1.0, dtype) / d_hi
    d_scale = jnp.where(use_doublet, jnp.asarray(0.7071067811865476, dtype), jnp.asarray(1.0, dtype))

    lin_delta = jnp.where(
        jnp.asarray(loud_bright_db, dtype) > jnp.asarray(1e-4, dtype),
        jnp.power(jnp.asarray(10.0, dtype), jnp.asarray(loud_bright_db, dtype) / jnp.asarray(20.0, dtype)) - jnp.asarray(1.0, dtype),
        jnp.asarray(0.0, dtype),
    )
    u_f = jax.nn.sigmoid(jnp.asarray(4.0, dtype) * jnp.log(jnp.maximum(frequencies, 20.0) / jnp.maximum(jnp.asarray(bright_pivot_hz, dtype), 200.0)))
    hi_boost = lin_delta * u_f

    n_obj = tuning.shape[0]
    n_freq = freqs_grid.shape[0]
    ctype = z1.dtype

    def add_mode(carry, mode_inp):
        h_base_acc, h_hi_acc = carry
        fm, tm, wm, hbm, sgn_col = mode_inp
        f_base = fm * tuning
        ok_base = f_base < jnp.asarray(0.45 * sr, dtype)

        def _sub(f_mul, t_mul, sgn_mul):
            f = f_base * f_mul
            ok = ok_base & (f < jnp.asarray(0.45 * sr, dtype))
            r = jnp.exp(-jnp.asarray(math.log(1000.0), dtype) / (jnp.maximum(tm * jnp.asarray(t_mul, dtype), 1e-4) * jnp.asarray(sr, dtype)))
            w = jnp.asarray(2.0 * math.pi, dtype) * f / jnp.asarray(sr, dtype)
            g = jnp.where(ok, jnp.asarray(0.5, dtype) * wm * d_scale * (sgn_col * jnp.asarray(sgn_mul, dtype)), jnp.asarray(0.0, dtype))
            den = jnp.asarray(1.0, dtype) - (jnp.asarray(2.0, dtype) * r * jnp.cos(w))[:, None] * z1[None, :] + (r * r) * z2[None, :]
            return (g[:, None] * one_minus_z2[None, :]) / den

        h0 = _sub(jnp.where(use_doublet, d_lo, 1.0), 1.0, 1.0)
        h1 = jnp.where(use_doublet, _sub(d_hi, 0.92, -1.0), jnp.zeros_like(h0))
        hm = h0 + h1
        return (h_base_acc + hm, h_hi_acc + hbm * hm), None

    init = (jnp.zeros((n_obj, n_freq), ctype), jnp.zeros((n_obj, n_freq), ctype))
    (h_base, h_hi), _ = jax.lax.scan(add_mode, init, (frequencies, t60, weights, hi_boost, signs.T))
    return h_base, h_hi


def build_bandpass_modal_tf(nfft: int, frequencies, t60, weights, sr=SR):
    """Frequency response of `shaken.bandpass_modal`."""
    dtype = frequencies.dtype
    freqs_grid = jnp.fft.rfftfreq(nfft, 1.0 / float(sr)).astype(dtype)
    om = jnp.asarray(2.0 * math.pi, dtype) * freqs_grid / jnp.asarray(sr, dtype)
    z1 = jax.lax.complex(jnp.cos(om), -jnp.sin(om))
    z2 = z1 * z1
    one_minus_z2 = jnp.asarray(1.0, dtype) - z2
    r = jnp.exp(-jnp.asarray(math.log(1000.0), dtype) / (jnp.maximum(t60, 1e-4) * jnp.asarray(sr, dtype)))
    w = jnp.asarray(2.0 * math.pi, dtype) * frequencies / jnp.asarray(sr, dtype)
    den = jnp.asarray(1.0, dtype) - (jnp.asarray(2.0, dtype) * r * jnp.cos(w))[:, None] * z1[None, :] + (r * r)[:, None] * z2[None, :]
    return jnp.sum((jnp.asarray(0.5, dtype) * weights[:, None] * one_minus_z2[None, :]) / den, axis=0)


def apply_jingle_and_shell(imp_base, imp_hi, which_i, h_base, h_hi, h_shell, shell_gain, nfft: int):
    """Filter per-sample impulses through the precomputed `(objects, F)` jingle bank and shell."""
    n = imp_base.shape[-1]
    n_obj = h_base.shape[0]
    obj_ids = jnp.arange(n_obj, dtype=jnp.int32)[:, None]
    mask = (which_i[None, :] == obj_ids).astype(imp_base.dtype)
    f_base = jnp.fft.rfft(mask * imp_base[None, :], n=nfft, axis=-1)
    f_hi = jnp.fft.rfft(mask * imp_hi[None, :], n=nfft, axis=-1)
    y_jig = jnp.fft.irfft(jnp.sum(f_base * h_base + f_hi * h_hi, axis=0), n=nfft)[:n]
    y_shell = jnp.asarray(shell_gain, imp_base.dtype) * jnp.fft.irfft(jnp.fft.rfft(imp_base, n=nfft) * h_shell, n=nfft)[:n]
    return y_jig + y_shell


def slap_noise_jax(raw_noise, noise_gain, noise_hz, noise_q, noise_ms, level, sr=SR):
    """Exact differentiable twin of `riqq_render`'s pitch-65 slap crack noise."""
    dtype = raw_noise.dtype
    n_len = raw_noise.shape[-1]
    tt = jnp.arange(n_len, dtype=dtype) / jnp.asarray(sr, dtype)
    env = jnp.exp(-tt / (jnp.maximum(jnp.asarray(noise_ms, dtype), 0.1) / jnp.asarray(1000.0, dtype))) * (
        jnp.asarray(1.0, dtype) - jnp.exp(-tt / jnp.asarray(0.00025, dtype))
    )
    x = raw_noise * env
    nfft = 1 << math.ceil(math.log2(n_len * 2 + 2048))
    freqs_grid = jnp.fft.rfftfreq(nfft, 1.0 / float(sr)).astype(dtype)
    om = jnp.asarray(2.0 * math.pi, dtype) * freqs_grid / jnp.asarray(sr, dtype)
    z1 = jax.lax.complex(jnp.cos(om), -jnp.sin(om))
    z2 = z1 * z1
    r_bp = jnp.exp(-jnp.asarray(math.pi, dtype) * jnp.asarray(noise_hz, dtype) / (jnp.maximum(jnp.asarray(noise_q, dtype), 0.1) * jnp.asarray(sr, dtype)))
    w_bp = jnp.asarray(2.0 * math.pi, dtype) * jnp.asarray(noise_hz, dtype) / jnp.asarray(sr, dtype)
    num = (jnp.asarray(1.0, dtype) - r_bp) * (jnp.asarray(1.0, dtype) - z2)
    den = jnp.asarray(1.0, dtype) - jnp.asarray(2.0, dtype) * r_bp * jnp.cos(w_bp) * z1 + (r_bp * r_bp) * z2
    y = jnp.fft.irfft(jnp.fft.rfft(x, n=nfft) * (num / den), n=nfft)[:n_len]
    return jnp.asarray(noise_gain, dtype) * jnp.asarray(level, dtype) * y


# ---------------------------------------------------------------------------
# Single-take deterministic RNG precomputation & exact parity verification
# ---------------------------------------------------------------------------

def precompute_take_rng(
    pitch: int, velocity: int, seconds: float, seed: int, objects: int,
    *, at_s: float = ONSET_S, hold_s: float = 0.1, roll_hz: float = 14.5,
    pull_level: float = 0.78, level_db: float = 0.0, timing_ms: float = 0.0,
    track_id: int = 0,
) -> dict:
    """Precompute exact NumPy RNG draws matching `shaken.riqq_render` for one isolated note."""
    n = round(seconds * SR)
    start = round(at_s * SR)
    rem = max(0, n - start)
    uniform, choice, size = shaken.draws(seed, track_id, n)
    which_i = (choice * objects).astype(np.int32)
    rng = note_rng(seed, track_id, at_s, SR, pitch)

    out = dict(
        pitch=pitch, velocity=velocity, v_frac=velocity / 127.0,
        at_s=at_s, hold_s=hold_s, n=n, start=start, rem=rem,
        uniform=uniform, which_i=which_i, size=size,
    )
    if pitch == 60:
        out["t_jit"] = float(rng.normal(0.0, timing_ms / 1000.0))
        out["l_jit_db"] = float(rng.normal(0.0, level_db))
    elif pitch == 62:
        t, flip = at_s, False
        off = at_s + hold_s
        r_times, r_gains = [], []
        while t < off:
            g = (pull_level if flip else 1.0) * (10.0 ** (rng.normal(0.0, level_db) / 10.0))
            r_times.append(t)
            r_gains.append(g)
            t += (1.0 / roll_hz) * (1.0 + rng.normal(0.0, 0.06))
            flip = not flip
        out["roll_times"] = np.asarray(r_times, dtype=np.float64)
        out["roll_gains"] = np.asarray(r_gains, dtype=np.float64)
        out["roll_off"] = off
    elif pitch == 61:
        h_len = min(rem, round(0.9 * SR))
        out["h_len"] = h_len
        out["b_noise"] = rng.normal(size=h_len)
    elif pitch in (63, 64):
        out["j_idx"] = int(rng.integers(0, objects))
    elif pitch == 65:
        n_len = min(rem, round(0.12 * SR))
        out["n_len"] = n_len
        out["slap_noise"] = rng.normal(size=n_len)
    elif pitch == 66:
        j1 = int(rng.integers(0, objects))
        out["j1"] = j1
        out["j2"] = (j1 + 1) % objects
    return out


def render_single_parity_jax(config: dict, pitch: int, velocity: int, seconds: float, *, hold_s: float = 0.1, dtype=jnp.float64) -> np.ndarray:
    """Render one isolated stroke with the JAX twin for exact parity verification against `shaken.render`."""
    e, h, p, head, s = config["engine"], config["hand"], config["particles"], config["head"], config["strokes"]
    n = round(seconds * SR)
    nfft = 1 << math.ceil(math.log2(n + int(0.6 * SR)))
    dr = precompute_take_rng(
        pitch, velocity, seconds, e["seed"], p["objects"],
        at_s=ONSET_S, hold_s=hold_s, roll_hz=h["roll_hz"],
        pull_level=h["pull_level"], level_db=h["level_db"], timing_ms=h["timing_ms"],
    )
    obj_rng = np.random.default_rng(e["seed"])
    tuning = jnp.asarray(2.0 ** (obj_rng.normal(0.0, p["spread_cents"], p["objects"]) / 1200.0), dtype)
    jf = jnp.asarray(p["frequencies"], dtype)
    jt60 = jnp.asarray(p["t60"], dtype)
    jw = jnp.asarray(p["weights"], dtype)
    signs = jnp.asarray(np.where(obj_rng.random((p["objects"], len(p["frequencies"]))) < 0.5, -1.0, 1.0), dtype)
    hf = jnp.asarray(head["frequencies"], dtype)
    ht60 = jnp.asarray(head["t60"], dtype)
    hw = jnp.asarray(head["weights"], dtype)

    h_base, h_hi = build_jingle_bank_tf(
        nfft, tuning, signs, jf, jt60, jw,
        s["doublet_cents"], s["loud_bright_db"], s["bright_pivot_hz"], SR,
    )
    h_shell = build_bandpass_modal_tf(
        nfft, jnp.asarray(p["shell_frequencies"], dtype), jnp.asarray(p["shell_t60"], dtype),
        jnp.asarray(p["shell_weights"], dtype), SR,
    )

    idx = jnp.arange(n, dtype=dtype)
    start = dr["start"]
    rem = dr["rem"]
    v_frac = dr["v_frac"]
    lvl_head = v_frac ** head["velocity_exponent"]
    out = jnp.zeros(n, dtype)
    injection = jnp.zeros(n, dtype)

    if pitch == 60:
        at = max(0.0, ONSET_S + dr["t_jit"])
        gain = 10.0 ** (dr["l_jit_db"] / 10.0)
        energy = (v_frac ** h["velocity_exponent"]) * gain
        injection = stroke_jax(n, SR, at, h["stroke_ms"], energy, exact=True, dtype=dtype)
        width = max(2, round(h["stroke_ms"] * SR / 1000.0))
        sa = max(0, round(at * SR) - width // 2)
        sb = min(n, sa + width)
        brake = jnp.where(idx >= sb, jnp.asarray(h["arrest"], dtype), jnp.asarray(0.0, dtype))
    elif pitch == 62:
        w_ms = h["stroke_ms"] * 0.6
        width = max(2, round(w_ms * SR / 1000.0))
        lvl_h = v_frac ** h["velocity_exponent"]
        end_s = dr["roll_off"]
        for rt, rg in zip(dr["roll_times"], dr["roll_gains"]):
            injection = injection + stroke_jax(n, SR, rt, w_ms, lvl_h * rg * h["roll_level"], exact=True, dtype=dtype)
            sa = max(0, round(rt * SR) - width // 2)
            end_s = max(end_s, (sa + width) / SR)
        sb = min(n, round(end_s * SR))
        brake = jnp.where(idx >= sb, jnp.asarray(h["arrest"], dtype), jnp.asarray(0.0, dtype))
    elif pitch == 61:
        injection = stroke_jax(n, SR, ONSET_S, 2.0, lvl_head * head["jingle_energy"], exact=True, dtype=dtype)
        brake = jnp.zeros(n, dtype)
        h_len = dr["h_len"]
        force = contact_jax(h_len, SR, head["palm_ms"], dtype=dtype) * jnp.asarray(lvl_head, dtype)
        h_sig = jnp.asarray(head["gain"], dtype) * modal_head_stroke_jax(
            force, hf, ht60, hw, s["head_bend_cents"] * (v_frac ** 2), s["head_bend_ms"], SR
        )
        out = out.at[start:start + h_len].add(h_sig)
        if s["head_buzz_gain"] > 0.0:
            pk = jnp.maximum(jnp.max(jnp.abs(h_sig)), jnp.asarray(1e-9, dtype))
            ov = jnp.maximum(jnp.asarray(0.0, dtype), jnp.abs(h_sig) / pk - jnp.asarray(0.12, dtype))
            buzz = (ov * ov / (ov + jnp.asarray(0.18, dtype))) * jnp.asarray(dr["b_noise"], dtype) * pk * jnp.asarray(s["head_buzz_gain"], dtype)
            buzz_src = jnp.zeros(n, dtype).at[start:start + h_len].add(buzz)
            nb = min(6, len(p["frequencies"]))
            h_buzz = build_bandpass_modal_tf(nfft, jf[:nb], jt60[:nb] * 0.35, jw[:nb] * 0.15, SR)
            out = out + jnp.fft.irfft(jnp.fft.rfft(buzz_src, n=nfft) * h_buzz, n=nfft)[:n]
    elif pitch == 63:
        injection = stroke_jax(n, SR, ONSET_S, 1.5, lvl_head * s["tak_jingle_energy"], exact=True, dtype=dtype)
        sb = min(n, round((ONSET_S + 0.018) * SR))
        brake = jnp.where(idx >= sb, jnp.asarray(s["tak_arrest"], dtype), jnp.asarray(0.0, dtype))
        h_len = min(rem, round(0.7 * SR))
        force = contact_jax(h_len, SR, s["tak_contact_ms"], dtype=dtype) * jnp.asarray(lvl_head, dtype)
        out = out.at[start:start + h_len].add(
            jnp.asarray(s["tak_head_gain"], dtype) * modal_head_stroke_jax(
                force, hf, ht60, jnp.asarray(s["tak_head_weights"], dtype),
                0.2 * s["head_bend_cents"] * (v_frac ** 2), s["head_bend_ms"], SR
            )
        )
        if s["tak_zill_ping"] > 0.0:
            z_len = min(rem, round(0.55 * SR))
            zf = contact_jax(z_len, SR, s["zill_contact_ms"], dtype=dtype) * jnp.asarray(lvl_head * s["tak_zill_ping"], dtype)
            j_idx = dr["j_idx"]
            out = out.at[start:start + z_len].add(
                bandpass_direct_zill_jax(
                    zf, tuning[j_idx], signs[j_idx], jf, jt60, jw,
                    s["doublet_cents"], s["loud_bright_db"], s["bright_pivot_hz"], v_frac, SR
                )
            )
    elif pitch == 64:
        injection = stroke_jax(n, SR, ONSET_S, 1.2, lvl_head * s["ka_jingle_energy"], exact=True, dtype=dtype)
        sb = min(n, round((ONSET_S + 0.014) * SR))
        brake = jnp.where(idx >= sb, jnp.asarray(s["ka_arrest"], dtype), jnp.asarray(0.0, dtype))
        h_len = min(rem, round(0.6 * SR))
        force = contact_jax(h_len, SR, s["ka_contact_ms"], dtype=dtype) * jnp.asarray(lvl_head, dtype)
        out = out.at[start:start + h_len].add(
            jnp.asarray(s["ka_head_gain"], dtype) * modal_head_stroke_jax(
                force, hf, ht60 * 0.85, jnp.asarray(s["ka_head_weights"], dtype), 0.0, s["head_bend_ms"], SR
            )
        )
        if s["ka_zill_ping"] > 0.0:
            z_len = min(rem, round(0.45 * SR))
            zf = contact_jax(z_len, SR, s["zill_contact_ms"], dtype=dtype) * jnp.asarray(lvl_head * s["ka_zill_ping"], dtype)
            j_idx = dr["j_idx"]
            out = out.at[start:start + z_len].add(
                bandpass_direct_zill_jax(
                    zf, tuning[j_idx], signs[j_idx], jf, jt60 * 0.85, jw,
                    s["doublet_cents"], s["loud_bright_db"], s["bright_pivot_hz"], v_frac * 0.8, SR
                )
            )
    elif pitch == 65:
        injection = stroke_jax(n, SR, ONSET_S, s["slap_jingle_ms"], lvl_head * s["slap_jingle_energy"], exact=True, dtype=dtype)
        sb = min(n, round((ONSET_S + s["slap_jingle_ms"] / 1000.0) * SR))
        brake = jnp.where(idx >= sb, jnp.asarray(s["slap_arrest"], dtype), jnp.asarray(0.0, dtype))
        h_len = min(rem, round(0.45 * SR))
        force = contact_jax(h_len, SR, s["slap_contact_ms"], dtype=dtype) * jnp.asarray(lvl_head, dtype)
        out = out.at[start:start + h_len].add(
            jnp.asarray(s["slap_head_gain"], dtype) * modal_head_stroke_jax(
                force, hf, ht60 * s["slap_head_t60_scale"], jnp.asarray(s["slap_head_weights"], dtype), 0.0, s["head_bend_ms"], SR
            )
        )
        if s["slap_noise_gain"] > 0.0:
            n_len = dr["n_len"]
            out = out.at[start:start + n_len].add(
                slap_noise_jax(
                    jnp.asarray(dr["slap_noise"], dtype), s["slap_noise_gain"],
                    s["slap_noise_hz"], s["slap_noise_q"], s["slap_noise_ms"], lvl_head, SR
                )
            )
    elif pitch == 66:
        injection = stroke_jax(n, SR, ONSET_S, 1.5, lvl_head * s["zill_jingle_energy"], exact=True, dtype=dtype)
        brake = jnp.zeros(n, dtype)
        z_len = min(rem, round(1.5 * SR))
        zf = contact_jax(z_len, SR, s["zill_contact_ms"], dtype=dtype) * jnp.asarray(lvl_head * s["zill_direct_gain"], dtype)
        zt60 = jt60 * s["zill_ring_scale"]
        j1, j2 = dr["j1"], dr["j2"]
        out = out.at[start:start + z_len].add(
            bandpass_direct_zill_jax(
                zf, tuning[j1], signs[j1], jf, zt60, jw,
                s["doublet_cents"], s["loud_bright_db"], s["bright_pivot_hz"], v_frac, SR
            )
        )
        if p["objects"] > 1:
            out = out.at[start:start + z_len].add(
                jnp.asarray(0.35, dtype) * bandpass_direct_zill_jax(
                    zf, tuning[j2], signs[j2], jf, zt60 * 0.85, jw,
                    s["doublet_cents"], s["loud_bright_db"], s["bright_pivot_hz"], v_frac, SR
                )
            )
        if s["zill_head_gain"] > 0.0:
            h_len = min(rem, round(0.4 * SR))
            hf_in = contact_jax(h_len, SR, s["tak_contact_ms"], dtype=dtype) * jnp.asarray(lvl_head, dtype)
            out = out.at[start:start + h_len].add(
                jnp.asarray(s["zill_head_gain"], dtype) * modal_head_stroke_jax(
                    hf_in, hf, ht60 * 0.5, jnp.asarray(s["zill_head_weights"], dtype), 0.0, s["head_bend_ms"], SR
                )
            )

    gamma0 = 1.0 / (2.0 * p["decay_ms"] / 1000.0)
    imp_base, imp_hi = collide_impulses_jax(
        injection, brake, gamma0, p["friction"], p["rate"],
        jnp.asarray(dr["uniform"], dtype), jnp.asarray(dr["size"], dtype),
        straight_through=False, sr=SR,
    )
    out = out + apply_jingle_and_shell(
        imp_base, imp_hi, jnp.asarray(dr["which_i"], jnp.int32),
        h_base, h_hi, h_shell, p["shell_gain"], nfft,
    )
    out = dc_block_jax(out, SR) * jnp.asarray(e["output_gain"], dtype)
    return np.asarray(out, dtype=np.float64)


def verify_parity(config: dict) -> dict:
    """Verify JAX twin matches Numba `shaken.render` across all 7 riqq keys (60–66)."""
    results = {}
    for pitch in shaken.RIQQ_KEYS:
        hold = 0.45 if pitch == 62 else 0.1
        seconds = 0.75 if pitch in (60, 62, 66) else 0.35
        rows = [dict(time=ONSET_S, off=ONSET_S + hold, pitch=pitch, velocity=96)]
        ref = shaken.render(rows, seconds, config)
        jax64 = render_single_parity_jax(config, pitch, 96, seconds, hold_s=hold, dtype=jnp.float64)
        jax32 = render_single_parity_jax(config, pitch, 96, seconds, hold_s=hold, dtype=jnp.float32)
        rms = max(float(np.sqrt(np.mean(ref ** 2))), 1e-12)
        rel64 = float(np.sqrt(np.mean((ref - jax64) ** 2)) / rms)
        rel32 = float(np.sqrt(np.mean((ref - jax32) ** 2)) / rms)
        max64 = float(np.max(np.abs(ref - jax64)))
        results[str(pitch)] = dict(
            label=KEY_LABELS[pitch],
            rel_rms_f64=float(f"{rel64:.3e}"),
            max_abs_f64=float(f"{max64:.3e}"),
            rel_rms_f32=float(f"{rel32:.3e}"),
        )
    max_rel64 = max(v["rel_rms_f64"] for v in results.values())
    max_rel32 = max(v["rel_rms_f32"] for v in results.values())
    return dict(per_key=results, max_rel_rms_f64=max_rel64, max_rel_rms_f32=max_rel32, passed=(max_rel64 < 1e-5))


# ---------------------------------------------------------------------------
# Differentiable GPU Feature & Loss Machinery (Vectorized per Pitch Bucket)
# ---------------------------------------------------------------------------

def _fft_band_mask(nfft: int, lo_hz: float, hi_hz: float, dtype=jnp.float32) -> jnp.ndarray:
    f = jnp.fft.rfftfreq(nfft, 1.0 / float(SR)).astype(dtype)
    hi_cut = jnp.asarray(1.0, dtype) / jnp.sqrt(jnp.asarray(1.0, dtype) + (f / jnp.asarray(hi_hz, dtype)) ** 8)
    lo_cut = jnp.where(
        f > 0.0,
        jnp.asarray(1.0, dtype) / jnp.sqrt(jnp.asarray(1.0, dtype) + (jnp.asarray(lo_hz, dtype) / jnp.maximum(f, 1.0)) ** 8),
        jnp.asarray(0.0, dtype),
    )
    return (lo_cut * hi_cut).astype(dtype)


def _band_filter_fft(y, mask, nfft: int):
    n = y.shape[-1]
    return jnp.fft.irfft(jnp.fft.rfft(y, n=nfft, axis=-1) * mask, n=nfft, axis=-1)[..., :n]


def _envelope_5ms_jax(band):
    w = int(0.005 * SR)  # 240 samples
    nf = band.shape[-1] // w
    frames = band[..., :nf * w].reshape(band.shape[:-1] + (nf, w))
    return jnp.asarray(10.0, band.dtype) * jnp.log10(jnp.mean(frames * frames, axis=-1) + jnp.asarray(1e-12, band.dtype))


def _graininess_masked_jax(hi_band, ms_mask):
    """Differentiable 1-ms high-band graininess over active frames within `ms_mask`."""
    w = int(0.001 * SR)  # 48 samples
    nf = hi_band.shape[-1] // w
    frames = hi_band[..., :nf * w].reshape(hi_band.shape[:-1] + (nf, w))
    fine = jnp.asarray(10.0, hi_band.dtype) * jnp.log10(jnp.mean(frames * frames, axis=-1) + jnp.asarray(1e-12, hi_band.dtype))
    k = 20
    pad_l = k // 2
    pad_r = k - 1 - pad_l
    padded = jnp.pad(fine, [(0, 0)] * (fine.ndim - 1) + [(pad_l, pad_r)], mode="edge")
    csum = jnp.concatenate([jnp.zeros(padded.shape[:-1] + (1,), fine.dtype), jnp.cumsum(padded, axis=-1)], axis=-1)
    smooth = (csum[..., k:] - csum[..., :-k]) / jnp.asarray(float(k), fine.dtype)
    masked_smooth = jnp.where(ms_mask > 0.5, smooth, jnp.asarray(-120.0, fine.dtype))
    peak = jnp.max(masked_smooth, axis=-1, keepdims=True)
    wt = jax.nn.sigmoid((smooth - (peak - jnp.asarray(25.0, fine.dtype))) * jnp.asarray(0.5, fine.dtype)) * ms_mask
    diff = fine - smooth
    wsum = jnp.sum(wt, axis=-1, keepdims=True) + jnp.asarray(1e-6, fine.dtype)
    mean_d = jnp.sum(diff * wt, axis=-1, keepdims=True) / wsum
    var = jnp.sum(((diff - mean_d) ** 2) * wt, axis=-1) / (jnp.sum(wt, axis=-1) + jnp.asarray(1e-6, fine.dtype))
    return jnp.sqrt(jnp.maximum(var, jnp.asarray(1e-8, fine.dtype)))


def _make_band_matrix(nfft: int, edges: np.ndarray) -> np.ndarray:
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    mat = np.zeros((len(edges) - 1, len(f)), dtype=np.float32)
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (f >= lo) & (f < hi)
        if m.any():
            mat[k, m] = 1.0 / float(np.sum(m))
    return mat


def _sixth_oct_shape_masked_jax(y, win_taper, nfft: int, band_mat):
    spec_p = jnp.abs(jnp.fft.rfft(y * win_taper, n=nfft, axis=-1)) ** 2
    band_p = jnp.matmul(spec_p, band_mat.T)
    db = jnp.asarray(10.0, y.dtype) * jnp.log10(band_p + jnp.asarray(1e-18, y.dtype))
    return db - jnp.mean(db, axis=-1, keepdims=True)


# ---------------------------------------------------------------------------
# Parameter Packing / Unpacking (Stage 1 Global & Stage 2 Full Autodiff)
# ---------------------------------------------------------------------------

STAGE1_SPECS = [
    ("rate", True, 2.0e4, 4.0e5),
    ("decay_ms", True, 12.0, 220.0),
    ("friction", True, 5e-3, 1.5),
    ("arrest", True, 1.0, 45.0),
    ("jingle_t60_scale", True, 0.25, 2.5),
    ("spread_cents", False, 5.0, 120.0),
    ("stroke_ms", True, 8.0, 60.0),
    ("hand_vel_exp", False, 0.8, 3.8),
    ("roll_level", True, 0.06, 2.5),
    ("shell_gain", True, 0.01, 4.0),
    ("head_gain", True, 0.5, 120.0),
    ("head_jingle_energy", True, 0.05, 15.0),
    ("head_vel_exp", False, 0.6, 3.8),
    ("head_t60_scale", True, 0.35, 2.2),
    ("palm_ms", True, 0.4, 5.0),
    ("tak_head_gain", True, 0.5, 120.0),
    ("tak_jingle_energy", True, 0.05, 12.0),
    ("tak_zill_ping", True, 0.05, 25.0),
    ("tak_arrest", True, 0.1, 35.0),
    ("ka_head_gain", True, 0.3, 80.0),
    ("ka_jingle_energy", True, 0.03, 10.0),
    ("ka_zill_ping", True, 0.03, 18.0),
    ("ka_arrest", True, 0.1, 40.0),
    ("slap_head_gain", True, 0.3, 100.0),
    ("slap_head_t60_scale", True, 0.12, 0.85),
    ("slap_noise_gain", True, 0.2, 80.0),
    ("slap_jingle_energy", True, 0.02, 8.0),
    ("slap_arrest", True, 3.0, 80.0),
    ("zill_direct_gain", True, 0.3, 80.0),
    ("zill_jingle_energy", True, 0.05, 15.0),
    ("zill_ring_scale", True, 0.7, 6.0),
    ("doublet_cents", False, 1.0, 45.0),
    ("loud_bright_db", False, 0.5, 14.0),
]


def _sigmoid_inv(val: float, lo: float, hi: float) -> float:
    u = float(np.clip((val - lo) / max(hi - lo, 1e-12), 1e-4, 1.0 - 1e-4))
    return math.log(u / (1.0 - u))


def _bound(raw, lo: float, hi: float, log_scale: bool = False):
    u = jax.nn.sigmoid(raw)
    if log_scale:
        return jnp.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
    return lo + u * (hi - lo)


def config_to_param_dict(c: dict, dtype=jnp.float32) -> dict:
    h, p, head, s = c["hand"], c["particles"], c["head"], c["strokes"]
    return {
        "rate": jnp.asarray(p["rate"], dtype),
        "decay_ms": jnp.asarray(p["decay_ms"], dtype),
        "friction": jnp.asarray(p["friction"], dtype),
        "arrest": jnp.asarray(h["arrest"], dtype),
        "spread_cents": jnp.asarray(p["spread_cents"], dtype),
        "stroke_ms": jnp.asarray(h["stroke_ms"], dtype),
        "hand_vel_exp": jnp.asarray(h["velocity_exponent"], dtype),
        "roll_level": jnp.asarray(h["roll_level"], dtype),
        "shell_gain": jnp.asarray(p["shell_gain"], dtype),
        "shell_f": jnp.asarray(p["shell_frequencies"], dtype),
        "shell_t60": jnp.asarray(p["shell_t60"], dtype),
        "shell_w": jnp.asarray(p["shell_weights"], dtype),
        "jf": jnp.asarray(p["frequencies"], dtype),
        "jt60": jnp.asarray(p["t60"], dtype),
        "jw": jnp.asarray(p["weights"], dtype),
        "hf": jnp.asarray(head["frequencies"], dtype),
        "ht60": jnp.asarray(head["t60"], dtype),
        "hw": jnp.asarray(head["weights"], dtype),
        "palm_ms": jnp.asarray(head["palm_ms"], dtype),
        "head_gain": jnp.asarray(head["gain"], dtype),
        "head_jingle_energy": jnp.asarray(head["jingle_energy"], dtype),
        "head_vel_exp": jnp.asarray(head["velocity_exponent"], dtype),
        "doublet_cents": jnp.asarray(s["doublet_cents"], dtype),
        "loud_bright_db": jnp.asarray(s["loud_bright_db"], dtype),
        "bright_pivot_hz": jnp.asarray(s["bright_pivot_hz"], dtype),
        "zill_ring_scale": jnp.asarray(s["zill_ring_scale"], dtype),
        "head_bend_cents": jnp.asarray(s["head_bend_cents"], dtype),
        "head_bend_ms": jnp.asarray(s["head_bend_ms"], dtype),
        "head_buzz_gain": jnp.asarray(s["head_buzz_gain"], dtype),
        "tak_head_gain": jnp.asarray(s["tak_head_gain"], dtype),
        "tak_hw": jnp.asarray(s["tak_head_weights"], dtype),
        "tak_contact_ms": jnp.asarray(s["tak_contact_ms"], dtype),
        "tak_jingle_energy": jnp.asarray(s["tak_jingle_energy"], dtype),
        "tak_zill_ping": jnp.asarray(s["tak_zill_ping"], dtype),
        "tak_arrest": jnp.asarray(s["tak_arrest"], dtype),
        "ka_head_gain": jnp.asarray(s["ka_head_gain"], dtype),
        "ka_hw": jnp.asarray(s["ka_head_weights"], dtype),
        "ka_contact_ms": jnp.asarray(s["ka_contact_ms"], dtype),
        "ka_jingle_energy": jnp.asarray(s["ka_jingle_energy"], dtype),
        "ka_zill_ping": jnp.asarray(s["ka_zill_ping"], dtype),
        "ka_arrest": jnp.asarray(s["ka_arrest"], dtype),
        "slap_head_gain": jnp.asarray(s["slap_head_gain"], dtype),
        "slap_hw": jnp.asarray(s["slap_head_weights"], dtype),
        "slap_head_t60_scale": jnp.asarray(s["slap_head_t60_scale"], dtype),
        "slap_contact_ms": jnp.asarray(s["slap_contact_ms"], dtype),
        "slap_noise_gain": jnp.asarray(s["slap_noise_gain"], dtype),
        "slap_noise_hz": jnp.asarray(s["slap_noise_hz"], dtype),
        "slap_noise_q": jnp.asarray(s["slap_noise_q"], dtype),
        "slap_noise_ms": jnp.asarray(s["slap_noise_ms"], dtype),
        "slap_jingle_energy": jnp.asarray(s["slap_jingle_energy"], dtype),
        "slap_jingle_ms": jnp.asarray(s["slap_jingle_ms"], dtype),
        "slap_arrest": jnp.asarray(s["slap_arrest"], dtype),
        "zill_direct_gain": jnp.asarray(s["zill_direct_gain"], dtype),
        "zill_contact_ms": jnp.asarray(s["zill_contact_ms"], dtype),
        "zill_jingle_energy": jnp.asarray(s["zill_jingle_energy"], dtype),
        "zill_head_gain": jnp.asarray(s["zill_head_gain"], dtype),
        "zill_hw": jnp.asarray(s["zill_head_weights"], dtype),
    }


def param_dict_to_config(base_c: dict, pd: dict) -> dict:
    c = copy.deepcopy(base_c)
    f = lambda k: float(np.asarray(pd[k]))
    flist = lambda k: [float(v) for v in np.asarray(pd[k]).tolist()]

    c["hand"].update(
        stroke_ms=f("stroke_ms"),
        roll_level=f("roll_level"),
        velocity_exponent=f("hand_vel_exp"),
        arrest=f("arrest"),
    )
    c["particles"].update(
        rate=f("rate"),
        decay_ms=f("decay_ms"),
        friction=f("friction"),
        spread_cents=f("spread_cents"),
        frequencies=flist("jf"),
        t60=flist("jt60"),
        weights=flist("jw"),
        shell_weights=flist("shell_w"),
        shell_gain=f("shell_gain"),
    )
    c["head"].update(
        frequencies=flist("hf"),
        t60=flist("ht60"),
        weights=flist("hw"),
        palm_ms=f("palm_ms"),
        gain=f("head_gain"),
        jingle_energy=f("head_jingle_energy"),
        tap_energy=max(0.05, 0.4 * f("tak_jingle_energy")),
        velocity_exponent=f("head_vel_exp"),
    )
    c["strokes"].update(
        doublet_cents=f("doublet_cents"),
        loud_bright_db=f("loud_bright_db"),
        bright_pivot_hz=f("bright_pivot_hz"),
        zill_ring_scale=f("zill_ring_scale"),
        head_bend_cents=f("head_bend_cents"),
        head_bend_ms=f("head_bend_ms"),
        head_buzz_gain=f("head_buzz_gain"),
        tak_head_gain=f("tak_head_gain"),
        tak_head_weights=flist("tak_hw"),
        tak_contact_ms=f("tak_contact_ms"),
        tak_jingle_energy=f("tak_jingle_energy"),
        tak_zill_ping=f("tak_zill_ping"),
        tak_arrest=f("tak_arrest"),
        ka_head_gain=f("ka_head_gain"),
        ka_head_weights=flist("ka_hw"),
        ka_contact_ms=f("ka_contact_ms"),
        ka_jingle_energy=f("ka_jingle_energy"),
        ka_zill_ping=f("ka_zill_ping"),
        ka_arrest=f("ka_arrest"),
        slap_head_gain=f("slap_head_gain"),
        slap_head_weights=flist("slap_hw"),
        slap_head_t60_scale=f("slap_head_t60_scale"),
        slap_contact_ms=f("slap_contact_ms"),
        slap_noise_gain=f("slap_noise_gain"),
        slap_noise_hz=f("slap_noise_hz"),
        slap_noise_q=f("slap_noise_q"),
        slap_noise_ms=f("slap_noise_ms"),
        slap_jingle_energy=f("slap_jingle_energy"),
        slap_jingle_ms=f("slap_jingle_ms"),
        slap_arrest=f("slap_arrest"),
        zill_direct_gain=f("zill_direct_gain"),
        zill_contact_ms=f("zill_contact_ms"),
        zill_jingle_energy=f("zill_jingle_energy"),
        zill_head_gain=f("zill_head_gain"),
        zill_head_weights=flist("zill_hw"),
    )
    return c


# ---------------------------------------------------------------------------
# Batched GPU Training Pipeline (8 Homogeneous Pitch Buckets via jax.vmap)
# ---------------------------------------------------------------------------

def build_train_loss_fn(base_c: dict, takes: list[dict], audio_list: list[np.ndarray], train_idx: list[int]):
    """Build a compact, `jax.vmap`-vectorized GPU loss over homogeneous pitch/length buckets."""
    dtype = jnp.float32
    seed = base_c["engine"]["seed"]
    objects = base_c["particles"]["objects"]
    roll_hz = base_c["hand"]["roll_hz"]
    pull_level = base_c["hand"]["pull_level"]

    obj_rng = np.random.default_rng(seed)
    z_tuning = jnp.asarray(obj_rng.normal(0.0, 1.0, objects), dtype)
    signs = jnp.asarray(np.where(obj_rng.random((objects, len(base_c["particles"]["frequencies"]))) < 0.5, -1.0, 1.0), dtype)

    hi_mask_s = _fft_band_mask(NFFT_SHORT, 2000.0, 19500.0, dtype)
    lo_mask_s = _fft_band_mask(NFFT_SHORT, 150.0, 2000.0, dtype)
    hi_mask_l = _fft_band_mask(NFFT_LONG, 2000.0, 19500.0, dtype)
    lo_mask_l = _fft_band_mask(NFFT_LONG, 150.0, 2000.0, dtype)
    hi_mat_s = jnp.asarray(_make_band_matrix(NFFT_SHORT, HI_BAND_EDGES), dtype)
    lo_mat_s = jnp.asarray(_make_band_matrix(NFFT_SHORT, LO_BAND_EDGES), dtype)
    hi_mat_l = jnp.asarray(_make_band_matrix(NFFT_LONG, HI_BAND_EDGES), dtype)
    lo_mat_l = jnp.asarray(_make_band_matrix(NFFT_LONG, LO_BAND_EDGES), dtype)

    group_names = sorted({takes[i].get("group", "default") for i in train_idx})
    group_to_id = {g: k for k, g in enumerate(group_names)}
    n_groups = len(group_names)

    class_counts: dict[int, int] = {}
    for i in train_idx:
        p = int(takes[i]["pitch"])
        class_counts[p] = class_counts.get(p, 0) + 1
    total_cw = sum(CLASS_WEIGHTS[p] for p in class_counts)

    # Group train takes into homogeneous (pitch, is_long) buckets so each bucket compiles once via vmap
    raw_buckets: dict[tuple[int, bool], list[dict]] = {}
    for idx_t in train_idx:
        t = takes[idx_t]
        pitch = int(t["pitch"])
        is_long = (pitch in (60, 62)) or (t["eval_seconds"] > 0.28)
        n = N_LONG if is_long else N_SHORT
        nfft = NFFT_LONG if is_long else NFFT_SHORT
        hi_m = hi_mask_l if is_long else hi_mask_s
        lo_m = lo_mask_l if is_long else lo_mask_s
        hi_b = hi_mat_l if is_long else hi_mat_s
        lo_b = lo_mat_l if is_long else lo_mat_s

        y_raw = audio_list[idx_t]
        y_pad = np.zeros(n, dtype=np.float32)
        m_cp = min(n, len(y_raw))
        y_pad[:m_cp] = y_raw[:m_cp]

        ev_samp = min(n, round((ONSET_S + t["eval_seconds"]) * SR))
        nf_5ms = n // 240
        nf_1ms = n // 48
        ev_5ms = max(4, ev_samp // 240)
        ev_1ms = max(20, ev_samp // 48)

        frame_mask = np.zeros(nf_5ms, dtype=np.float32)
        frame_mask[:ev_5ms] = 1.0
        ms_mask = np.zeros(nf_1ms, dtype=np.float32)
        ms_mask[:ev_1ms] = 1.0

        # Smooth taper mask for STFT and 1/6-oct spectra inside [ONSET-5ms, ev_samp]
        t_idx = np.arange(n, dtype=np.float32)
        a_win = max(0, ONSET_IDX - 240)
        u_w = np.clip((t_idx - a_win) / max(float(ev_samp - a_win), 64.0), 0.0, 1.0)
        win_taper = np.where((t_idx >= a_win) & (t_idx < ev_samp), 0.5 - 0.5 * np.cos(2.0 * np.pi * u_w), 0.0).astype(np.float32)
        # Flat sample mask with 5-ms fade-out at ev_samp for STFT
        samp_mask = np.where(t_idx < ev_samp, 1.0, 0.0).astype(np.float32)
        fade = min(240, max(16, ev_samp // 8))
        samp_mask[ev_samp - fade:ev_samp] *= np.cos(np.linspace(0.0, np.pi / 2.0, fade)) ** 2

        y_j = jnp.asarray(y_pad, dtype)
        y_hi = _band_filter_fft(y_j, hi_m, nfft)
        y_lo = _band_filter_fft(y_j, lo_m, nfft)
        env_hi = np.asarray(_envelope_5ms_jax(y_hi), dtype=np.float32)
        env_lo = np.asarray(_envelope_5ms_jax(y_lo), dtype=np.float32)
        grain_t = float(_graininess_masked_jax(y_hi, jnp.asarray(ms_mask, dtype)))
        shape_hi = np.asarray(_sixth_oct_shape_masked_jax(y_j, jnp.asarray(win_taper, dtype), nfft, hi_b), dtype=np.float32)
        shape_lo = np.asarray(_sixth_oct_shape_masked_jax(y_j, jnp.asarray(win_taper, dtype), nfft, lo_b), dtype=np.float32)

        is_mb = (t.get("group") == "musicbrain_riq")
        env_ref = (10.0 * np.log10(10.0 ** (env_hi / 10.0) + 10.0 ** (env_lo / 10.0) + 1e-12)).astype(np.float32) if is_mb else env_hi
        peak_ref = float(np.max(env_ref[:ev_5ms]))
        act_ref = ((env_ref > peak_ref - 22.0) & (frame_mask > 0.5)).astype(np.float32)
        fl_hi = max(float(np.max(env_hi[:ev_5ms])) - 45.0, -85.0)
        fl_lo = max(float(np.max(env_lo[:ev_5ms])) - 45.0, -85.0)
        act_tilt = ((env_hi > float(np.max(env_hi[:ev_5ms])) - 25.0) & (frame_mask > 0.5)).astype(np.float32)

        dr = precompute_take_rng(
            pitch, int(t["velocity"]), n / SR, seed, objects,
            at_s=ONSET_S, hold_s=float(t.get("hold", 0.1)),
            roll_hz=roll_hz, pull_level=pull_level, level_db=0.0, timing_ms=0.0,
        )
        raw_buckets.setdefault((pitch, is_long), []).append(dict(
            v_frac=float(t["velocity"]) / 127.0,
            group_id=group_to_id[t.get("group", "default")],
            is_mb=1.0 if is_mb else 0.0,
            cw_take=float(CLASS_WEIGHTS[pitch] / (class_counts[pitch] * total_cw)),
            colour_w=float(t["colour_weight"]),
            low_w=float(t["low_weight"]),
            y_target=y_pad,
            samp_mask=samp_mask,
            win_taper=win_taper,
            frame_mask=frame_mask,
            ms_mask=ms_mask,
            env_hi_t=env_hi,
            env_lo_t=env_lo,
            env_ref_t=env_ref,
            act_ref_t=act_ref,
            act_tilt_t=act_tilt,
            fl_hi=fl_hi,
            fl_lo=fl_lo,
            grain_t=grain_t,
            shape_hi_t=shape_hi,
            shape_lo_t=shape_lo,
            uniform=dr["uniform"].astype(np.float32),
            which_i=dr["which_i"].astype(np.int32),
            size=dr["size"].astype(np.float32),
            b_noise=dr["b_noise"].astype(np.float32) if "b_noise" in dr else None,
            slap_noise=dr["slap_noise"].astype(np.float32) if "slap_noise" in dr else None,
            j_idx=int(dr.get("j_idx", 0)),
            j1=int(dr.get("j1", 0)),
            j2=int(dr.get("j2", 1)),
            roll_times=dr.get("roll_times"),
            roll_gains=dr.get("roll_gains"),
            roll_off=float(dr.get("roll_off", ONSET_S + 0.1)),
        ))

    # Stack each bucket into rectangular JAX tensors
    buckets = []
    for (pitch, is_long), rows in sorted(raw_buckets.items()):
        n = N_LONG if is_long else N_SHORT
        nfft = NFFT_LONG if is_long else NFFT_SHORT
        b = dict(
            pitch=pitch, is_long=is_long, n=n, nfft=nfft, count=len(rows),
            hi_m=hi_mask_l if is_long else hi_mask_s,
            lo_m=lo_mask_l if is_long else lo_mask_s,
            hi_b=hi_mat_l if is_long else hi_mat_s,
            lo_b=lo_mat_l if is_long else lo_mat_s,
            has_colour=any(r["colour_w"] > 0.0 for r in rows),
            v_frac=jnp.asarray([r["v_frac"] for r in rows], dtype),
            group_id=jnp.asarray([r["group_id"] for r in rows], jnp.int32),
            is_mb=jnp.asarray([r["is_mb"] for r in rows], dtype),
            cw_take=jnp.asarray([r["cw_take"] for r in rows], dtype),
            colour_w=jnp.asarray([r["colour_w"] for r in rows], dtype),
            low_w=jnp.asarray([r["low_w"] for r in rows], dtype),
            y_target=jnp.asarray(np.stack([r["y_target"] for r in rows]), dtype),
            samp_mask=jnp.asarray(np.stack([r["samp_mask"] for r in rows]), dtype),
            win_taper=jnp.asarray(np.stack([r["win_taper"] for r in rows]), dtype),
            frame_mask=jnp.asarray(np.stack([r["frame_mask"] for r in rows]), dtype),
            ms_mask=jnp.asarray(np.stack([r["ms_mask"] for r in rows]), dtype),
            env_hi_t=jnp.asarray(np.stack([r["env_hi_t"] for r in rows]), dtype),
            env_lo_t=jnp.asarray(np.stack([r["env_lo_t"] for r in rows]), dtype),
            env_ref_t=jnp.asarray(np.stack([r["env_ref_t"] for r in rows]), dtype),
            act_ref_t=jnp.asarray(np.stack([r["act_ref_t"] for r in rows]), dtype),
            act_tilt_t=jnp.asarray(np.stack([r["act_tilt_t"] for r in rows]), dtype),
            fl_hi=jnp.asarray([r["fl_hi"] for r in rows], dtype),
            fl_lo=jnp.asarray([r["fl_lo"] for r in rows], dtype),
            grain_t=jnp.asarray([r["grain_t"] for r in rows], dtype),
            shape_hi_t=jnp.asarray(np.stack([r["shape_hi_t"] for r in rows]), dtype),
            shape_lo_t=jnp.asarray(np.stack([r["shape_lo_t"] for r in rows]), dtype),
            uniform=jnp.asarray(np.stack([r["uniform"] for r in rows]), dtype),
            which_i=jnp.asarray(np.stack([r["which_i"] for r in rows]), jnp.int32),
            size=jnp.asarray(np.stack([r["size"] for r in rows]), dtype),
            j_idx=jnp.asarray([r["j_idx"] for r in rows], jnp.int32),
            j1=jnp.asarray([r["j1"] for r in rows], jnp.int32),
            j2=jnp.asarray([r["j2"] for r in rows], jnp.int32),
            roll_off=jnp.asarray([r["roll_off"] for r in rows], dtype),
        )
        if pitch == 61:
            b["b_noise"] = jnp.asarray(np.stack([r["b_noise"] for r in rows]), dtype)
        if pitch == 65:
            b["slap_noise"] = jnp.asarray(np.stack([r["slap_noise"] for r in rows]), dtype)
        if pitch == 62:
            max_r = max(len(r["roll_times"]) for r in rows)
            rt_pad = np.zeros((len(rows), max_r), dtype=np.float32)
            rg_pad = np.zeros((len(rows), max_r), dtype=np.float32)
            for k, r in enumerate(rows):
                m = len(r["roll_times"])
                rt_pad[k, :m] = r["roll_times"]
                rg_pad[k, :m] = r["roll_gains"]
            b["roll_times"] = jnp.asarray(rt_pad, dtype)
            b["roll_gains"] = jnp.asarray(rg_pad, dtype)
        buckets.append(b)

    def render_bucket(b: dict, pd: dict, tuning, h_base, h_hi, h_shell, h_buzz):
        pitch = b["pitch"]
        n = b["n"]
        nfft = b["nfft"]
        rem = n - ONSET_IDX
        idx = jnp.arange(n, dtype=dtype)
        gamma0 = jnp.asarray(1.0, dtype) / (jnp.asarray(2.0, dtype) * pd["decay_ms"] / jnp.asarray(1000.0, dtype))

        def _finish(out, injection, brake, uniform, which_i, size):
            imp_b, imp_h = collide_impulses_jax(
                injection, brake, gamma0, pd["friction"], pd["rate"], uniform, size, straight_through=True, sr=SR
            )
            y = out + apply_jingle_and_shell(imp_b, imp_h, which_i, h_base, h_hi, h_shell, pd["shell_gain"], nfft)
            return dc_block_jax(y, SR)

        if pitch == 60:
            def _one(v_frac, uniform, which_i, size):
                lvl_h = jnp.power(v_frac, pd["hand_vel_exp"])
                inj = stroke_jax(n, SR, ONSET_S, pd["stroke_ms"], lvl_h, exact=False, dtype=dtype)
                w_samp = jnp.maximum(jnp.asarray(2.0, dtype), pd["stroke_ms"] * jnp.asarray(SR / 1000.0, dtype))
                sb = jnp.minimum(jnp.asarray(float(n), dtype), jnp.maximum(0.0, ONSET_IDX - 0.5 * w_samp) + w_samp)
                brk = pd["arrest"] * jax.nn.sigmoid((idx - sb) / jnp.asarray(24.0, dtype))
                return _finish(jnp.zeros(n, dtype), inj, brk, uniform, which_i, size)
            return jax.vmap(_one)(b["v_frac"], b["uniform"], b["which_i"], b["size"])

        if pitch == 62:
            def _one(v_frac, rt_arr, rg_arr, roll_off, uniform, which_i, size):
                w_ms = pd["stroke_ms"] * jnp.asarray(0.6, dtype)
                lvl_h = jnp.power(v_frac, pd["hand_vel_exp"]) * pd["roll_level"]
                def _add(acc, pair):
                    rt, rg = pair
                    return acc + stroke_jax(n, SR, rt, w_ms, lvl_h * rg, exact=False, dtype=dtype), None
                inj, _ = jax.lax.scan(_add, jnp.zeros(n, dtype), (rt_arr, rg_arr))
                sb = jnp.minimum(jnp.asarray(float(n), dtype), roll_off * jnp.asarray(SR, dtype) + w_ms * jnp.asarray(SR / 2000.0, dtype))
                brk = pd["arrest"] * jax.nn.sigmoid((idx - sb) / jnp.asarray(24.0, dtype))
                return _finish(jnp.zeros(n, dtype), inj, brk, uniform, which_i, size)
            return jax.vmap(_one)(b["v_frac"], b["roll_times"], b["roll_gains"], b["roll_off"], b["uniform"], b["which_i"], b["size"])

        if pitch == 61:
            h_len = min(rem, round(0.9 * SR))
            c_palm = contact_jax(h_len, SR, pd["palm_ms"], dtype=dtype)
            def _one(v_frac, b_noise, uniform, which_i, size):
                lvl = jnp.power(v_frac, pd["head_vel_exp"])
                inj = stroke_jax(n, SR, ONSET_S, 2.0, lvl * pd["head_jingle_energy"], exact=False, dtype=dtype)
                brk = jnp.zeros(n, dtype)
                h_sig = pd["head_gain"] * modal_head_stroke_jax(
                    c_palm * lvl, pd["hf"], pd["ht60"], pd["hw"],
                    pd["head_bend_cents"] * (v_frac * v_frac), pd["head_bend_ms"], SR
                )
                out = jnp.zeros(n, dtype).at[ONSET_IDX:ONSET_IDX + h_len].add(h_sig)
                pk = jnp.maximum(jnp.max(jnp.abs(h_sig)), jnp.asarray(1e-9, dtype))
                ov = jnp.maximum(jnp.asarray(0.0, dtype), jnp.abs(h_sig) / pk - jnp.asarray(0.12, dtype))
                buzz = (ov * ov / (ov + jnp.asarray(0.18, dtype))) * b_noise * pk * pd["head_buzz_gain"]
                buzz_src = jnp.zeros(n, dtype).at[ONSET_IDX:ONSET_IDX + h_len].add(buzz)
                out = out + jnp.fft.irfft(jnp.fft.rfft(buzz_src, n=nfft) * h_buzz, n=nfft)[:n]
                return _finish(out, inj, brk, uniform, which_i, size)
            return jax.vmap(_one)(b["v_frac"], b["b_noise"], b["uniform"], b["which_i"], b["size"])

        if pitch == 63:
            h_len = min(rem, round(0.7 * SR))
            z_len = min(rem, round(0.55 * SR))
            c_h = contact_jax(h_len, SR, pd["tak_contact_ms"], dtype=dtype)
            c_z = contact_jax(z_len, SR, pd["zill_contact_ms"], dtype=dtype)
            sb = jnp.asarray(min(n, round((ONSET_S + 0.018) * SR)), dtype)
            brk = jnp.where(idx >= sb, pd["tak_arrest"], jnp.asarray(0.0, dtype))
            def _one(v_frac, j_idx, uniform, which_i, size):
                lvl = jnp.power(v_frac, pd["head_vel_exp"])
                inj = stroke_jax(n, SR, ONSET_S, 1.5, lvl * pd["tak_jingle_energy"], exact=False, dtype=dtype)
                h_sig = pd["tak_head_gain"] * modal_head_stroke_jax(
                    c_h * lvl, pd["hf"], pd["ht60"], pd["tak_hw"],
                    jnp.asarray(0.2, dtype) * pd["head_bend_cents"] * (v_frac * v_frac), pd["head_bend_ms"], SR
                )
                z_sig = bandpass_direct_zill_jax(
                    c_z * (lvl * pd["tak_zill_ping"]), tuning[j_idx], signs[j_idx], pd["jf"], pd["jt60"], pd["jw"],
                    pd["doublet_cents"], pd["loud_bright_db"], pd["bright_pivot_hz"], v_frac, SR
                )
                out = jnp.zeros(n, dtype).at[ONSET_IDX:ONSET_IDX + h_len].add(h_sig).at[ONSET_IDX:ONSET_IDX + z_len].add(z_sig)
                return _finish(out, inj, brk, uniform, which_i, size)
            return jax.vmap(_one)(b["v_frac"], b["j_idx"], b["uniform"], b["which_i"], b["size"])

        if pitch == 64:
            h_len = min(rem, round(0.6 * SR))
            z_len = min(rem, round(0.45 * SR))
            c_h = contact_jax(h_len, SR, pd["ka_contact_ms"], dtype=dtype)
            c_z = contact_jax(z_len, SR, pd["zill_contact_ms"], dtype=dtype)
            sb = jnp.asarray(min(n, round((ONSET_S + 0.014) * SR)), dtype)
            brk = jnp.where(idx >= sb, pd["ka_arrest"], jnp.asarray(0.0, dtype))
            def _one(v_frac, j_idx, uniform, which_i, size):
                lvl = jnp.power(v_frac, pd["head_vel_exp"])
                inj = stroke_jax(n, SR, ONSET_S, 1.2, lvl * pd["ka_jingle_energy"], exact=False, dtype=dtype)
                h_sig = pd["ka_head_gain"] * modal_head_stroke_jax(
                    c_h * lvl, pd["hf"], pd["ht60"] * jnp.asarray(0.85, dtype), pd["ka_hw"], 0.0, pd["head_bend_ms"], SR
                )
                z_sig = bandpass_direct_zill_jax(
                    c_z * (lvl * pd["ka_zill_ping"]), tuning[j_idx], signs[j_idx], pd["jf"],
                    pd["jt60"] * jnp.asarray(0.85, dtype), pd["jw"],
                    pd["doublet_cents"], pd["loud_bright_db"], pd["bright_pivot_hz"], v_frac * jnp.asarray(0.8, dtype), SR
                )
                out = jnp.zeros(n, dtype).at[ONSET_IDX:ONSET_IDX + h_len].add(h_sig).at[ONSET_IDX:ONSET_IDX + z_len].add(z_sig)
                return _finish(out, inj, brk, uniform, which_i, size)
            return jax.vmap(_one)(b["v_frac"], b["j_idx"], b["uniform"], b["which_i"], b["size"])

        if pitch == 65:
            h_len = min(rem, round(0.45 * SR))
            n_len = b["slap_noise"].shape[-1]
            c_h = contact_jax(h_len, SR, pd["slap_contact_ms"], dtype=dtype)
            sb = jnp.asarray(ONSET_IDX, dtype) + pd["slap_jingle_ms"] * jnp.asarray(SR / 1000.0, dtype)
            brk = pd["slap_arrest"] * jax.nn.sigmoid((idx - sb) / jnp.asarray(16.0, dtype))
            def _one(v_frac, s_noise, uniform, which_i, size):
                lvl = jnp.power(v_frac, pd["head_vel_exp"])
                inj = stroke_jax(n, SR, ONSET_S, pd["slap_jingle_ms"], lvl * pd["slap_jingle_energy"], exact=False, dtype=dtype)
                h_sig = pd["slap_head_gain"] * modal_head_stroke_jax(
                    c_h * lvl, pd["hf"], pd["ht60"] * pd["slap_head_t60_scale"], pd["slap_hw"], 0.0, pd["head_bend_ms"], SR
                )
                sn = slap_noise_jax(s_noise, pd["slap_noise_gain"], pd["slap_noise_hz"], pd["slap_noise_q"], pd["slap_noise_ms"], lvl, SR)
                out = jnp.zeros(n, dtype).at[ONSET_IDX:ONSET_IDX + h_len].add(h_sig).at[ONSET_IDX:ONSET_IDX + n_len].add(sn)
                return _finish(out, inj, brk, uniform, which_i, size)
            return jax.vmap(_one)(b["v_frac"], b["slap_noise"], b["uniform"], b["which_i"], b["size"])

        # 66: jingle_hit
        z_len = min(rem, round(1.5 * SR))
        h_len = min(rem, round(0.4 * SR))
        c_z = contact_jax(z_len, SR, pd["zill_contact_ms"], dtype=dtype)
        c_h = contact_jax(h_len, SR, pd["tak_contact_ms"], dtype=dtype)
        zt60 = pd["jt60"] * pd["zill_ring_scale"]
        brk = jnp.zeros(n, dtype)
        def _one(v_frac, j1, j2, uniform, which_i, size):
            lvl = jnp.power(v_frac, pd["head_vel_exp"])
            inj = stroke_jax(n, SR, ONSET_S, 1.5, lvl * pd["zill_jingle_energy"], exact=False, dtype=dtype)
            zf = c_z * (lvl * pd["zill_direct_gain"])
            z_sig = bandpass_direct_zill_jax(
                zf, tuning[j1], signs[j1], pd["jf"], zt60, pd["jw"],
                pd["doublet_cents"], pd["loud_bright_db"], pd["bright_pivot_hz"], v_frac, SR
            ) + jnp.asarray(0.35, dtype) * bandpass_direct_zill_jax(
                zf, tuning[j2], signs[j2], pd["jf"], zt60 * jnp.asarray(0.85, dtype), pd["jw"],
                pd["doublet_cents"], pd["loud_bright_db"], pd["bright_pivot_hz"], v_frac, SR
            )
            h_sig = pd["zill_head_gain"] * modal_head_stroke_jax(
                c_h * lvl, pd["hf"], pd["ht60"] * jnp.asarray(0.5, dtype), pd["zill_hw"], 0.0, pd["head_bend_ms"], SR
            )
            out = jnp.zeros(n, dtype).at[ONSET_IDX:ONSET_IDX + z_len].add(z_sig).at[ONSET_IDX:ONSET_IDX + h_len].add(h_sig)
            return _finish(out, inj, brk, uniform, which_i, size)
        return jax.vmap(_one)(b["v_frac"], b["j1"], b["j2"], b["uniform"], b["which_i"], b["size"])

    def loss_of_params(pd: dict, *, include_stft: bool = True) -> jnp.ndarray:
        tuning = jnp.exp2(z_tuning * pd["spread_cents"] / jnp.asarray(1200.0, dtype))
        nb = min(6, pd["jf"].shape[0])
        hb_s, hh_s = build_jingle_bank_tf(
            NFFT_SHORT, tuning, signs, pd["jf"], pd["jt60"], pd["jw"],
            pd["doublet_cents"], pd["loud_bright_db"], pd["bright_pivot_hz"], SR,
        )
        hs_s = build_bandpass_modal_tf(NFFT_SHORT, pd["shell_f"], pd["shell_t60"], pd["shell_w"], SR)
        hz_s = build_bandpass_modal_tf(NFFT_SHORT, pd["jf"][:nb], pd["jt60"][:nb] * jnp.asarray(0.35, dtype), pd["jw"][:nb] * jnp.asarray(0.15, dtype), SR)

        hb_l, hh_l = build_jingle_bank_tf(
            NFFT_LONG, tuning, signs, pd["jf"], pd["jt60"], pd["jw"],
            pd["doublet_cents"], pd["loud_bright_db"], pd["bright_pivot_hz"], SR,
        )
        hs_l = build_bandpass_modal_tf(NFFT_LONG, pd["shell_f"], pd["shell_t60"], pd["shell_w"], SR)
        hz_l = build_bandpass_modal_tf(NFFT_LONG, pd["jf"][:nb], pd["jt60"][:nb] * jnp.asarray(0.35, dtype), pd["jw"][:nb] * jnp.asarray(0.15, dtype), SR)

        grp_sum = jnp.zeros(n_groups, dtype)
        grp_cnt = jnp.zeros(n_groups, dtype)
        rendered = []

        for b in buckets:
            hb, hh, hs, hz = (hb_l, hh_l, hs_l, hz_l) if b["is_long"] else (hb_s, hh_s, hs_s, hz_s)
            ym = render_bucket(b, pd, tuning, hb, hh, hs, hz)  # (B, n)
            ym_hi = _band_filter_fft(ym, b["hi_m"], b["nfft"])
            ym_lo = _band_filter_fft(ym, b["lo_m"], b["nfft"])
            eh = _envelope_5ms_jax(ym_hi)  # (B, nf)
            el = _envelope_5ms_jax(ym_lo)
            er_broad = jnp.asarray(10.0, dtype) * jnp.log10(
                jnp.power(10.0, eh / 10.0) + jnp.power(10.0, el / 10.0) + 1e-12
            )
            er = jnp.where(b["is_mb"][:, None] > 0.5, er_broad, eh)
            w_act = b["act_ref_t"]
            num_b = jnp.sum((b["env_ref_t"] - er) * w_act, axis=-1)
            den_b = jnp.sum(w_act, axis=-1)
            grp_sum = grp_sum.at[b["group_id"]].add(num_b)
            grp_cnt = grp_cnt.at[b["group_id"]].add(den_b)
            rendered.append((ym, ym_hi, eh, el))

        offsets = grp_sum / jnp.maximum(grp_cnt, jnp.asarray(1.0, dtype))

        total = jnp.asarray(0.0, dtype)
        for b, (ym, ym_hi, eh, el) in zip(buckets, rendered):
            off = offsets[b["group_id"]]  # (B,)
            fm = b["frame_mask"]
            fm_den = jnp.maximum(jnp.sum(fm, axis=-1), jnp.asarray(1.0, dtype))

            eh_c = jnp.maximum(eh + off[:, None], b["fl_hi"][:, None])
            th_c = jnp.maximum(b["env_hi_t"], b["fl_hi"][:, None])
            dh = jnp.clip(eh_c - th_c, -30.0, 30.0)
            l_take = jnp.sum((dh * dh) * fm, axis=-1) / fm_den

            el_c = jnp.maximum(el + off[:, None], b["fl_lo"][:, None])
            tl_c = jnp.maximum(b["env_lo_t"], b["fl_lo"][:, None])
            dl = jnp.clip(el_c - tl_c, -30.0, 30.0)
            l_take = l_take + b["low_w"] * (jnp.sum((dl * dl) * fm, axis=-1) / fm_den)

            gm = _graininess_masked_jax(ym_hi, b["ms_mask"])
            l_take = l_take + jnp.asarray(3.0, dtype) * ((gm - b["grain_t"]) ** 2)

            if b["has_colour"]:
                sh_m = _sixth_oct_shape_masked_jax(ym, b["win_taper"], b["nfft"], b["hi_b"])
                d_sh = jnp.clip(sh_m - b["shape_hi_t"], -20.0, 20.0)
                l_take = l_take + jnp.asarray(1.2, dtype) * b["colour_w"] * jnp.mean(d_sh * d_sh, axis=-1)

                sl_m = _sixth_oct_shape_masked_jax(ym, b["win_taper"], b["nfft"], b["lo_b"])
                d_sl = jnp.clip(sl_m - b["shape_lo_t"], -20.0, 20.0)
                use_lo_col = (b["low_w"] >= 0.25).astype(dtype) * b["colour_w"] * b["low_w"]
                l_take = l_take + jnp.asarray(1.2, dtype) * use_lo_col * jnp.mean(d_sl * d_sl, axis=-1)

                at = b["act_tilt_t"]
                at_den = jnp.maximum(jnp.sum(at, axis=-1), jnp.asarray(1.0, dtype))
                tilt_m = jnp.sum((eh - el) * at, axis=-1) / at_den
                tilt_t = jnp.sum((b["env_hi_t"] - b["env_lo_t"]) * at, axis=-1) / at_den
                l_take = l_take + jnp.asarray(0.4, dtype) * use_lo_col * (jnp.clip(tilt_m - tilt_t, -25.0, 25.0) ** 2)

                if include_stft:
                    gain_lin = jnp.power(jnp.asarray(10.0, dtype), off / jnp.asarray(20.0, dtype))
                    stft_l = multi_scale_stft_loss(
                        ym * b["samp_mask"] * gain_lin[:, None],
                        b["y_target"] * b["samp_mask"],
                        fft_sizes=(256, 1024, 2048), sr=float(SR),
                        a_weighted=True, log_weight=1.0, sc_weight=1.0, fmin=150.0, fmax=16000.0,
                    )
                    l_take = l_take + jnp.asarray(18.0, dtype) * b["colour_w"] * stft_l

            total = total + jnp.sum(b["cw_take"] * l_take)

        return total

    return loss_of_params


def run_stage1_global(base_c: dict, loss_of_params, *, sobol_n: int = 192, de_pop: int = 48, de_gens: int = 24, seed: int = 7) -> dict:
    """GPU-batched global exploration over collision dynamics & stroke balances."""
    dtype = jnp.float32
    base_pd = config_to_param_dict(base_c, dtype=dtype)
    bounds = np.array([[math.log(lo), math.log(hi)] if is_log else [lo, hi] for _, is_log, lo, hi in STAGE1_SPECS], dtype=np.float64)

    def unpack_vec(x_vec):
        pd = dict(base_pd)
        vals = {}
        for k, (name, is_log, lo, hi) in enumerate(STAGE1_SPECS):
            v = jnp.exp(x_vec[k]) if is_log else x_vec[k]
            vals[name] = jnp.clip(v, jnp.asarray(lo, dtype), jnp.asarray(hi, dtype))
        pd["rate"] = vals["rate"]
        pd["decay_ms"] = vals["decay_ms"]
        pd["friction"] = vals["friction"]
        pd["arrest"] = vals["arrest"]
        pd["jt60"] = base_pd["jt60"] * vals["jingle_t60_scale"]
        pd["spread_cents"] = vals["spread_cents"]
        pd["stroke_ms"] = vals["stroke_ms"]
        pd["hand_vel_exp"] = vals["hand_vel_exp"]
        pd["roll_level"] = vals["roll_level"]
        pd["shell_gain"] = vals["shell_gain"]
        pd["head_gain"] = vals["head_gain"]
        pd["head_jingle_energy"] = vals["head_jingle_energy"]
        pd["head_vel_exp"] = vals["head_vel_exp"]
        pd["ht60"] = base_pd["ht60"] * vals["head_t60_scale"]
        pd["palm_ms"] = vals["palm_ms"]
        pd["tak_head_gain"] = vals["tak_head_gain"]
        pd["tak_jingle_energy"] = vals["tak_jingle_energy"]
        pd["tak_zill_ping"] = vals["tak_zill_ping"]
        pd["tak_arrest"] = vals["tak_arrest"]
        pd["ka_head_gain"] = vals["ka_head_gain"]
        pd["ka_jingle_energy"] = vals["ka_jingle_energy"]
        pd["ka_zill_ping"] = vals["ka_zill_ping"]
        pd["ka_arrest"] = vals["ka_arrest"]
        pd["slap_head_gain"] = vals["slap_head_gain"]
        pd["slap_head_t60_scale"] = vals["slap_head_t60_scale"]
        pd["slap_noise_gain"] = vals["slap_noise_gain"]
        pd["slap_jingle_energy"] = vals["slap_jingle_energy"]
        pd["slap_arrest"] = vals["slap_arrest"]
        pd["zill_direct_gain"] = vals["zill_direct_gain"]
        pd["zill_jingle_energy"] = vals["zill_jingle_energy"]
        pd["zill_ring_scale"] = vals["zill_ring_scale"]
        pd["doublet_cents"] = vals["doublet_cents"]
        pd["loud_bright_db"] = vals["loud_bright_db"]
        return pd

    @jax.jit
    def eval_batch(X):
        return jax.vmap(lambda xv: loss_of_params(unpack_vec(xv), include_stft=False))(X.astype(dtype))

    x0_list = []
    for name, is_log, lo, hi in STAGE1_SPECS:
        v = 1.0 if name in ("jingle_t60_scale", "head_t60_scale") else float(np.asarray(base_pd[name]))
        v = float(np.clip(v, lo, hi))
        x0_list.append(math.log(v) if is_log else v)
    x0 = np.asarray(x0_list, dtype=np.float64)

    res = run_gpu_global_fit(
        lambda X: np.asarray(eval_batch(X)),
        bounds,
        x0=x0,
        sobol_samples=sobol_n,
        de_popsize=de_pop,
        de_generations=de_gens,
        cma_generations=0,
        batch_size=8,
        seed=seed,
        verbose=True,
    )
    best_pd = unpack_vec(jnp.asarray(res.x, dtype))
    return dict(config=param_dict_to_config(base_c, best_pd), stats=dict(fun=res.fun, nfev=res.nfev, wall_s=res.wall_s))


def run_stage2_autodiff(init_c: dict, loss_of_params, *, steps: int = 240, lr: float = 0.03) -> dict:
    """End-to-end JAX autodiff refinement over all continuous modal, stroke, and collision parameters."""
    dtype = jnp.float32
    pd0 = config_to_param_dict(init_c, dtype=dtype)
    hf0 = np.asarray(pd0["hf"], dtype=np.float64)
    jf0 = np.asarray(pd0["jf"], dtype=np.float64)

    SCALAR_SPECS = [
        ("rate", True, 2.0e4, 4.0e5),
        ("decay_ms", True, 12.0, 220.0),
        ("friction", True, 5e-3, 1.5),
        ("arrest", True, 1.0, 45.0),
        ("spread_cents", False, 5.0, 120.0),
        ("stroke_ms", True, 8.0, 60.0),
        ("hand_vel_exp", False, 0.8, 3.8),
        ("roll_level", True, 0.06, 2.5),
        ("shell_gain", True, 0.01, 4.0),
        ("palm_ms", True, 0.35, 5.0),
        ("head_gain", True, 0.5, 140.0),
        ("head_jingle_energy", True, 0.05, 16.0),
        ("head_vel_exp", False, 0.6, 3.8),
        ("doublet_cents", False, 1.5, 45.0),
        ("loud_bright_db", False, 1.0, 14.0),
        ("bright_pivot_hz", True, 2800.0, 9500.0),
        ("zill_ring_scale", True, 0.7, 6.0),
        ("head_bend_cents", False, 0.0, 85.0),
        ("head_bend_ms", True, 8.0, 80.0),
        ("head_buzz_gain", True, 0.005, 0.6),
        ("tak_head_gain", True, 0.5, 140.0),
        ("tak_contact_ms", True, 0.25, 3.0),
        ("tak_jingle_energy", True, 0.05, 14.0),
        ("tak_zill_ping", True, 0.05, 30.0),
        ("tak_arrest", True, 0.1, 35.0),
        ("ka_head_gain", True, 0.3, 100.0),
        ("ka_contact_ms", True, 0.25, 3.0),
        ("ka_jingle_energy", True, 0.03, 12.0),
        ("ka_zill_ping", True, 0.03, 22.0),
        ("ka_arrest", True, 0.1, 40.0),
        ("slap_head_gain", True, 0.3, 120.0),
        ("slap_head_t60_scale", True, 0.12, 0.85),
        ("slap_contact_ms", True, 0.3, 3.5),
        ("slap_noise_gain", True, 0.2, 100.0),
        ("slap_noise_hz", True, 600.0, 5000.0),
        ("slap_noise_q", True, 0.5, 6.0),
        ("slap_noise_ms", True, 3.0, 40.0),
        ("slap_jingle_energy", True, 0.02, 10.0),
        ("slap_jingle_ms", True, 2.5, 25.0),
        ("slap_arrest", True, 3.0, 80.0),
        ("zill_direct_gain", True, 0.3, 100.0),
        ("zill_contact_ms", True, 0.15, 2.0),
        ("zill_jingle_energy", True, 0.05, 16.0),
        ("zill_head_gain", True, 0.05, 25.0),
    ]

    raw_init = {}
    for key, is_log, lo, hi in SCALAR_SPECS:
        v = float(np.asarray(pd0[key]))
        raw_init[key] = jnp.asarray(
            _sigmoid_inv(math.log(max(v, 1e-9)), math.log(lo), math.log(hi)) if is_log else _sigmoid_inv(v, lo, hi),
            dtype,
        )

    raw_init["hf_shift"] = jnp.zeros(len(hf0), dtype)
    raw_init["jf_shift"] = jnp.zeros(len(jf0), dtype)
    raw_init["ht60"] = jnp.asarray([_sigmoid_inv(math.log(float(v)), math.log(0.02), math.log(0.55)) for v in np.asarray(pd0["ht60"])], dtype)
    raw_init["jt60"] = jnp.asarray([_sigmoid_inv(math.log(float(v)), math.log(0.012), math.log(0.22)) for v in np.asarray(pd0["jt60"])], dtype)
    for wk in ("hw", "tak_hw", "ka_hw", "slap_hw", "zill_hw"):
        raw_init[wk] = jnp.asarray([_sigmoid_inv(math.log(max(float(v), 0.01)), math.log(0.01), math.log(2.0)) for v in np.asarray(pd0[wk])], dtype)
    raw_init["jw"] = jnp.asarray([_sigmoid_inv(math.log(max(float(v), 0.01)), math.log(0.01), math.log(3.0)) for v in np.asarray(pd0["jw"])], dtype)
    raw_init["shell_w"] = jnp.asarray([_sigmoid_inv(math.log(max(float(v), 0.005)), math.log(0.005), math.log(1.0)) for v in np.asarray(pd0["shell_w"])], dtype)

    hf0_j = jnp.asarray(hf0, dtype)
    jf0_j = jnp.asarray(jf0, dtype)

    def unpack(raw: dict) -> dict:
        pd = dict(pd0)
        for key, is_log, lo, hi in SCALAR_SPECS:
            pd[key] = _bound(raw[key], lo, hi, log_scale=is_log)
        pd["hf"] = jnp.clip(hf0_j * jnp.exp(jnp.asarray(0.12, dtype) * jnp.tanh(raw["hf_shift"])), 130.0, 2400.0)
        pd["jf"] = jnp.clip(jf0_j * jnp.exp(jnp.asarray(0.08, dtype) * jnp.tanh(raw["jf_shift"])), 2000.0, 19200.0)
        pd["ht60"] = _bound(raw["ht60"], 0.02, 0.55, log_scale=True)
        pd["jt60"] = _bound(raw["jt60"], 0.012, 0.22, log_scale=True)
        for wk in ("hw", "tak_hw", "ka_hw", "slap_hw", "zill_hw"):
            w = _bound(raw[wk], 0.01, 2.0, log_scale=True)
            pd[wk] = w / jnp.maximum(jnp.max(w), jnp.asarray(1e-6, dtype))
        jw = _bound(raw["jw"], 0.01, 3.0, log_scale=True)
        pd["jw"] = jw / jnp.maximum(jnp.max(jw), jnp.asarray(1e-6, dtype))
        pd["shell_w"] = _bound(raw["shell_w"], 0.005, 1.0, log_scale=True)
        return pd

    def obj(raw):
        pd = unpack(raw)
        data_loss = loss_of_params(pd, include_stft=True)
        reg = (
            jnp.asarray(0.25, dtype) * jnp.mean(raw["hf_shift"] ** 2)
            + jnp.asarray(0.25, dtype) * jnp.mean(raw["jf_shift"] ** 2)
        )
        return data_loss + reg

    res = run_gradient_fit(obj, raw_init, steps=steps, lr=lr, grad_clip=5.0, cosine_decay=True, log_every=40, label="riqq_autodiff")
    best_pd = unpack(res.params)
    return dict(config=param_dict_to_config(init_c, best_pd), stats=dict(fun=res.fun, steps=res.steps, wall_s=res.wall_s))


# ---------------------------------------------------------------------------
# Calibration, Preset Serialization, Held-out Evaluation, Etude, and Plots
# ---------------------------------------------------------------------------

def calibrate_output_gain(config: dict, target_peak: float = 0.62) -> dict:
    """Set `engine.output_gain` so worst-case velocity-127 strokes stay well below 1.0."""
    c = copy.deepcopy(config)
    c["engine"]["output_gain"] = 1.0
    peaks = {}
    for pitch in shaken.RIQQ_KEYS:
        hold = 0.45 if pitch == 62 else 0.1
        y = shaken.render([dict(time=0.05, off=0.05 + hold, pitch=pitch, velocity=127)], 1.2, c)
        peaks[pitch] = float(np.max(np.abs(y)))
    groove_rows = [
        dict(time=0.05 + 0.125 * i, off=0.11 + 0.125 * i, pitch=p, velocity=127)
        for i, p in enumerate((61, 63, 64, 63, 61, 65, 66, 63))
    ]
    groove_pk = float(np.max(np.abs(shaken.render(groove_rows, 1.8, c))))
    worst = max(max(peaks.values()), groove_pk * 0.85, 1e-6)
    c["engine"]["output_gain"] = round(target_peak / worst, 7)
    return c


def write_riqq_preset(path: Path, config: dict) -> None:
    lines = [f'instrument = "{config["instrument"]}"', ""]
    for section in ("engine", "hand", "particles", "head", "strokes"):
        lines.append(f"[{section}]")
        for key, value in config[section].items():
            if isinstance(value, list):
                rounded = [round(float(v), 6) for v in value]
                lines.append(f"{key} = {json.dumps(rounded)}")
            elif isinstance(value, float):
                lines.append(f"{key} = {round(value, 6)}")
            else:
                lines.append(f"{key} = {json.dumps(value)}")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    shaken.load_config("tambourine", path)


def _np_envelope(y: np.ndarray, sos, frame: float = 0.005) -> np.ndarray:
    band = sosfiltfilt(sos, y)
    w = int(frame * SR)
    p = np.mean(band[:len(band) // w * w].reshape(-1, w) ** 2, axis=1)
    return 10.0 * np.log10(p + 1e-14)


def _np_graininess(y: np.ndarray, ev_samp: int) -> float:
    band = sosfiltfilt(HIGH_SOS, y[:ev_samp])
    w = int(0.001 * SR)
    fine = 10.0 * np.log10(np.mean(band[:len(band) // w * w].reshape(-1, w) ** 2, axis=1) + 1e-14)
    smooth = uniform_filter1d(fine, 20)
    loud = smooth > smooth.max() - 25.0
    return float(np.std((fine - smooth)[loud])) if np.any(loud) else 0.0


def _np_sixth_oct(y: np.ndarray, ev_samp: int, edges: np.ndarray) -> np.ndarray:
    seg = y[max(0, ONSET_IDX - 240):ev_samp]
    f, p = welch(seg, SR, nperseg=min(4096, max(256, len(seg))))
    lvls = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = p[(f >= lo) & (f < hi)]
        lvls.append(10.0 * np.log10(float(b.mean()) + 1e-30) if len(b) else -120.0)
    arr = np.asarray(lvls, dtype=np.float64)
    return arr - arr.mean()


def _eval_render_take(take: dict, config: dict, seconds: float) -> np.ndarray:
    rows = [dict(time=0.08, off=0.08 + float(take.get("hold", 0.1)), pitch=int(take["pitch"]), velocity=int(take["velocity"]))]
    y = shaken.render(rows, seconds + 0.12, config)
    return align_riqq(y, seconds, backtrack=(int(take["pitch"]) != 62))


def evaluate_all_takes(config: dict, takes: list[dict], audio_list: list[np.ndarray]) -> tuple[dict, list[np.ndarray], dict[str, float]]:
    """Evaluate fitted preset with the Numba runtime engine on all train & held-out takes."""
    models = [_eval_render_take(t, config, len(real) / SR) for t, real in zip(takes, audio_list)]

    grp_diffs: dict[str, list[np.ndarray]] = {}
    for t, real, mod in zip(takes, audio_list, models):
        if t["held_out"]:
            continue
        g = t.get("group", "default")
        ev_frames = max(4, round((ONSET_S + t["eval_seconds"]) / 0.005))
        rh = _np_envelope(real, HIGH_SOS)[:ev_frames]
        mh = _np_envelope(mod, HIGH_SOS)[:ev_frames]
        if g == "musicbrain_riq":
            rl = _np_envelope(real, LOW_SOS)[:ev_frames]
            ml = _np_envelope(mod, LOW_SOS)[:ev_frames]
            r_ref = 10.0 * np.log10(10.0 ** (rh / 10.0) + 10.0 ** (rl / 10.0) + 1e-14)
            m_ref = 10.0 * np.log10(10.0 ** (mh / 10.0) + 10.0 ** (ml / 10.0) + 1e-14)
        else:
            r_ref, m_ref = rh, mh
        act = r_ref > r_ref.max() - 22.0
        if np.any(act):
            grp_diffs.setdefault(g, []).append(r_ref[act] - m_ref[act])
    offsets = {g: float(np.median(np.concatenate(v))) for g, v in grp_diffs.items()}
    for t in takes:
        g = t.get("group", "default")
        if g not in offsets:
            offsets[g] = offsets["zill_0"] if (g.startswith("zill") and "zill_0" in offsets) else (float(np.median(list(offsets.values()))) if offsets else 0.0)

    per_take = []
    for t, real, mod in zip(takes, audio_list, models):
        g = t.get("group", "default")
        off = offsets[g]
        ev_samp = min(len(real), round((ONSET_S + t["eval_seconds"]) * SR))
        ev_frames = max(4, ev_samp // 240)
        rh = _np_envelope(real, HIGH_SOS)[:ev_frames]
        mh = _np_envelope(mod, HIGH_SOS)[:ev_frames] + off
        rl = _np_envelope(real, LOW_SOS)[:ev_frames]
        ml = _np_envelope(mod, LOW_SOS)[:ev_frames] + off
        fl_h = max(float(rh.max()) - 45.0, -85.0)
        fl_l = max(float(rl.max()) - 45.0, -85.0)
        hi_rmse = float(np.sqrt(np.mean((np.maximum(mh, fl_h) - np.maximum(rh, fl_h)) ** 2)))
        lo_rmse = float(np.sqrt(np.mean((np.maximum(ml, fl_l) - np.maximum(rl, fl_l)) ** 2)))
        gr_r = _np_graininess(real, ev_samp)
        gr_m = _np_graininess(mod, ev_samp)
        sh_r = _np_sixth_oct(real, ev_samp, HI_BAND_EDGES)
        sh_m = _np_sixth_oct(mod, ev_samp, HI_BAND_EDGES)
        sl_r = _np_sixth_oct(real, ev_samp, LO_BAND_EDGES)
        sl_m = _np_sixth_oct(mod, ev_samp, LO_BAND_EDGES)
        hi_col_rmse = float(np.sqrt(np.mean((sh_m - sh_r) ** 2)))
        lo_col_rmse = float(np.sqrt(np.mean((sl_m - sl_r) ** 2)))
        gain_lin = 10.0 ** (off / 20.0)
        stft_dist = float(multi_scale_stft_loss(
            jnp.asarray(mod[:ev_samp] * gain_lin, jnp.float32),
            jnp.asarray(real[:ev_samp], jnp.float32),
            fft_sizes=(256, 1024, 2048), sr=float(SR), a_weighted=True, fmin=150.0, fmax=16000.0,
        ))
        per_take.append(dict(
            take=Path(t["path"]).name,
            pitch=int(t["pitch"]),
            label=KEY_LABELS[int(t["pitch"])],
            velocity=int(t["velocity"]),
            group=g,
            held_out=bool(t["held_out"]),
            colour_weight=float(t["colour_weight"]),
            low_weight=float(t["low_weight"]),
            high_env_rmse_db=round(hi_rmse, 2),
            low_env_rmse_db=round(lo_rmse, 2),
            high_colour_rmse_db=round(hi_col_rmse, 2),
            low_colour_rmse_db=round(lo_col_rmse, 2),
            grain_real_db=round(gr_r, 2),
            grain_model_db=round(gr_m, 2),
            stft_loss=round(stft_dist, 3),
        ))

    def _agg(rows: list[dict]) -> dict:
        col_rows = [r for r in rows if r["colour_weight"] > 0.0] or rows
        lo_rows = [r for r in rows if r["low_weight"] >= 0.5] or rows
        return dict(
            count=len(rows),
            high_env_rmse_db=round(float(np.mean([r["high_env_rmse_db"] for r in rows])), 2),
            low_env_rmse_db=round(float(np.mean([r["low_env_rmse_db"] for r in lo_rows])), 2),
            high_colour_rmse_db=round(float(np.mean([r["high_colour_rmse_db"] for r in col_rows])), 2),
            low_colour_rmse_db=round(float(np.mean([r["low_colour_rmse_db"] for r in lo_rows])), 2),
            grain_mae_db=round(float(np.mean([abs(r["grain_model_db"] - r["grain_real_db"]) for r in rows])), 2),
            stft_loss=round(float(np.mean([r["stft_loss"] for r in col_rows])), 3),
        )

    train_rows = [r for r in per_take if not r["held_out"]]
    held_rows = [r for r in per_take if r["held_out"]]
    per_stroke_held = {
        KEY_LABELS[p]: _agg([r for r in held_rows if r["pitch"] == p])
        for p in shaken.RIQQ_KEYS
        if any(r["pitch"] == p for r in held_rows)
    }

    summary = dict(
        train=_agg(train_rows),
        held_out=_agg(held_rows),
        per_stroke_held_out=per_stroke_held,
        group_offsets_db={k: round(v, 2) for k, v in offsets.items()},
        takes=per_take,
    )
    return summary, models, offsets


def write_lufs_wav(audio: np.ndarray, path: Path, target_lufs: float = -23.0) -> float:
    import pyloudnorm
    y = match_lufs(audio, target_lufs, SR)
    pk = float(np.max(np.abs(y)))
    if pk > 0.92:
        y = y * (0.92 / pk)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, y.astype(np.float32), SR, subtype="FLOAT")
    meter = pyloudnorm.Meter(SR)
    return round(float(meter.integrated_loudness(_pad_for_lufs(y, SR))), 2)


def export_heldout_pairs(
    takes: list[dict],
    audio_list: list[np.ndarray],
    models: list[np.ndarray],
    out_dir: Path,
    target_lufs: float = -23.0,
) -> list[dict]:
    """Export loudness-matched (-23 LUFS) real-vs-model WAV pairs across all held-out strokes."""
    import pyloudnorm
    meter = pyloudnorm.Meter(SR)
    pair_dir = out_dir / "pairs"
    pair_dir.mkdir(parents=True, exist_ok=True)

    selected = []
    seen_buckets = set()
    for i, t in enumerate(takes):
        if not t["held_out"]:
            continue
        bucket = (int(t["pitch"]), t.get("group", "default"))
        if bucket not in seen_buckets:
            selected.append(i)
            seen_buckets.add(bucket)

    manifest = []
    gap = np.zeros(round(0.35 * SR), dtype=np.float64)
    all_real, all_model, all_interleaved = [], [], []
    for idx in selected:
        t = takes[idx]
        ev_samp = min(len(audio_list[idx]), round((ONSET_S + t["eval_seconds"] + 0.08) * SR))
        real = audio_list[idx][:ev_samp]
        mod = models[idx][:ev_samp]

        r_n = match_lufs(real, target_lufs, SR)
        m_n = match_lufs(mod, target_lufs, SR)
        pk = max(float(np.max(np.abs(r_n))), float(np.max(np.abs(m_n))))
        if pk > 0.92:
            eff = target_lufs + 20.0 * math.log10(0.92 / max(pk, 1e-9)) - 0.5
            r_n = match_lufs(real, eff, SR)
            m_n = match_lufs(mod, eff, SR)
            pk2 = max(float(np.max(np.abs(r_n))), float(np.max(np.abs(m_n))))
            if pk2 > 0.95:
                r_n *= 0.95 / pk2
                m_n *= 0.95 / pk2

        stem = Path(t["path"]).stem
        lbl = KEY_LABELS[int(t["pitch"])]
        out_wav = pair_dir / f"heldout_{int(t['pitch'])}_{lbl}_{stem}_real_vs_model.wav"
        joined = np.concatenate([r_n, gap, m_n]).astype(np.float32)
        sf.write(out_wav, joined, SR, subtype="FLOAT")
        all_real.extend([r_n, gap])
        all_model.extend([m_n, gap])
        all_interleaved.extend([r_n, gap * 0.7, m_n, gap])
        manifest.append(dict(
            file=str(out_wav.relative_to(out_dir)),
            pitch=int(t["pitch"]),
            label=lbl,
            take=stem,
            real_lufs=round(float(meter.integrated_loudness(_pad_for_lufs(r_n, SR))), 2),
            model_lufs=round(float(meter.integrated_loudness(_pad_for_lufs(m_n, SR))), 2),
        ))

    if all_real:
        write_lufs_wav(np.concatenate(all_real), out_dir / "real.wav", target_lufs=target_lufs)
        write_lufs_wav(np.concatenate(all_model), out_dir / "model.wav", target_lufs=target_lufs)
        sf.write(out_dir / "real-vs-model-heldout.wav", np.concatenate(all_interleaved).astype(np.float32), SR, subtype="FLOAT")
    return manifest


def render_egyptian_etude(config: dict, out_wav: Path, target_lufs: float = -23.0) -> dict:
    """Render a ~14 s Egyptian maqsum / baladi / cabaret riqq etude exercising all 7 strokes (60–66)."""
    bpm = 116.0
    s16 = 60.0 / bpm / 4.0
    rows = []

    def add(bar: int, step: float, pitch: int, vel: int, dur_steps: float = 0.7):
        t = 0.1 + (bar * 16.0 + step) * s16
        rows.append(dict(time=t, off=t + dur_steps * s16, pitch=pitch, velocity=vel))

    # Bars 0–1: Cairo Maqsum (D - T - - T D - T - + soft ka fills)
    for b in (0, 1):
        add(b, 0, 61, 108)
        add(b, 2, 64, 58)
        add(b, 4, 63, 98)
        add(b, 6, 64, 64)
        add(b, 8, 61, 102)
        add(b, 10, 64, 62)
        add(b, 12, 63, 104)
        add(b, 14, 64, 70)
        if b == 1:
            add(b, 15, 64, 76)

    # Bars 2–3: Baladi (Masmoudi Saghir with slap choke)
    for b in (2, 3):
        add(b, 0, 61, 112)
        add(b, 2, 61, 104)
        add(b, 4, 64, 62)
        add(b, 6, 63, 102)
        add(b, 8, 61, 108)
        add(b, 10, 65, 106)
        add(b, 12, 63, 100)
        add(b, 14, 64, 68)
        if b == 3:
            add(b, 15, 60, 88)

    # Bar 4: Soft-to-loud cabaret brass shakes + zill accents
    for step, vel in ((0, 74), (2, 66), (4, 96), (6, 70), (8, 84), (10, 72), (12, 108), (14, 78)):
        add(4, step, 60, vel)
    add(4, 4, 66, 94)
    add(4, 12, 66, 112)

    # Bar 5–6: Drive into held brass roll -> final dum + zill shimmer
    add(5, 0, 61, 114)
    add(5, 2, 63, 94)
    add(5, 4, 65, 108)
    add(5, 6, 66, 104)
    add(5, 8, 62, 98, dur_steps=6.2)
    add(6, 0, 61, 118)
    add(6, 0.05, 66, 110)

    total_s = max(r["off"] for r in rows) + config["engine"]["tail_seconds"]
    audio = shaken.render(rows, total_s, config)
    raw_peak = float(np.max(np.abs(audio)))
    lufs = write_lufs_wav(audio, out_wav, target_lufs=target_lufs)
    return dict(file=out_wav.name, duration_s=round(total_s, 2), raw_peak=round(raw_peak, 4), lufs=lufs, notes=len(rows))


def plot_diagnostic_4panel(
    config: dict,
    takes: list[dict],
    audio_list: list[np.ndarray],
    models: list[np.ndarray],
    offsets: dict[str, float],
    eval_summary: dict,
    parity: dict,
    out_png: Path,
) -> None:
    """Export 4-panel diagnostic PNG summarizing held-out spectrograms, spectra, envelopes, and metrics."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    def pick_held(pitch: int, group_hint: str | None = None) -> int:
        cands = [i for i, t in enumerate(takes) if t["held_out"] and int(t["pitch"]) == pitch]
        if group_hint:
            sub = [i for i in cands if group_hint in takes[i].get("group", "")]
            if sub:
                return sub[0]
        return cands[0] if cands else next(i for i, t in enumerate(takes) if int(t["pitch"]) == pitch)

    # Panel 1: Held-out Real (top) vs Model (bottom) spectrograms across 5 iconic strokes
    ax1 = axes[0, 0]
    strip_pitches = [(61, None, "dum"), (63, None, "tak"), (65, None, "slap"), (66, "wm", "jingle"), (60, None, "shake")]
    real_chunks, mod_chunks, boundaries = [], [], [0.0]
    pad_g = np.zeros(int(0.03 * SR))
    for p_id, gh, _ in strip_pitches:
        i = pick_held(p_id, gh)
        ev = min(len(audio_list[i]), round((ONSET_S + min(0.24, takes[i]["eval_seconds"])) * SR))
        g_lin = 10.0 ** (offsets[takes[i].get("group", "default")] / 20.0)
        r_seg = audio_list[i][:ev]
        m_seg = models[i][:ev] * g_lin
        sc = max(float(np.max(np.abs(r_seg))), float(np.max(np.abs(m_seg))), 1e-6)
        real_chunks.extend([r_seg / sc, pad_g])
        mod_chunks.extend([m_seg / sc, pad_g])
        boundaries.append(boundaries[-1] + (ev + len(pad_g)) / SR)
    y_r_cat = np.concatenate(real_chunks)
    y_m_cat = np.concatenate(mod_chunks)
    f_st, t_st, zr = stft(y_r_cat, SR, nperseg=512, noverlap=384)
    _, _, zm = stft(y_m_cat, SR, nperseg=512, noverlap=384)
    pr = 20.0 * np.log10(np.abs(zr) + 1e-6)
    pm = 20.0 * np.log10(np.abs(zm) + 1e-6)
    mask_f = (f_st >= 120) & (f_st <= 18000)
    pr_m = pr[mask_f] - np.max(pr[mask_f])
    pm_m = pm[mask_f] - np.max(pm[mask_f])
    sep_row = np.full((3, pr_m.shape[1]), -80.0)
    img = np.vstack([pm_m, sep_row, pr_m])
    ax1.imshow(img, origin="lower", aspect="auto", cmap="magma", vmin=-68, vmax=0, extent=[0, t_st[-1], 0, 2])
    ax1.axhline(1.0, color="cyan", lw=1.2)
    for b, (_, _, lbl) in zip(boundaries[:-1], strip_pitches):
        ax1.axvline(b, color="white", ls=":", lw=0.7, alpha=0.6)
        ax1.text(b + 0.02, 1.88, lbl, color="white", fontsize=8, fontweight="bold")
    ax1.set_yticks([0.5, 1.5])
    ax1.set_yticklabels(["Model (0.12–18 kHz)", "Real (0.12–18 kHz)"])
    ax1.set_xlabel("Concatenated held-out strokes (s)")
    ax1.set_title("1. Held-out Spectrograms: Real (top) vs Fitted Riqq (bottom)")

    # Panel 2: Held-out mean spectra (150 Hz – 18 kHz), vertically offset
    ax2 = axes[0, 1]
    colors = {61: "#1f77b4", 63: "#ff7f0e", 64: "#2ca02c", 65: "#d62728", 66: "#9467bd"}
    for rank, p_id in enumerate((61, 63, 64, 65, 66)):
        idxs = [i for i, t in enumerate(takes) if t["held_out"] and int(t["pitch"]) == p_id and t["colour_weight"] > 0.0]
        if not idxs:
            continue
        r_specs, m_specs = [], []
        for i in idxs:
            ev = min(len(audio_list[i]), round((ONSET_S + takes[i]["eval_seconds"]) * SR))
            fr, pr_w = welch(audio_list[i][max(0, ONSET_IDX - 240):ev], SR, nperseg=min(4096, max(256, ev)))
            _, pm_w = welch(models[i][max(0, ONSET_IDX - 240):ev], SR, nperseg=min(4096, max(256, ev)))
            r_specs.append(pr_w / max(float(np.mean(pr_w[(fr >= 150) & (fr <= 16000)])), 1e-24))
            m_specs.append(pm_w / max(float(np.mean(pm_w[(fr >= 150) & (fr <= 16000)])), 1e-24))
        rd = 10.0 * np.log10(np.mean(r_specs, axis=0) + 1e-24)
        md = 10.0 * np.log10(np.mean(m_specs, axis=0) + 1e-24)
        shift = -rank * 28.0
        keep = (fr >= 150) & (fr <= 18000)
        ax2.semilogx(fr[keep], rd[keep] - np.max(rd[keep]) + shift, color=colors[p_id], lw=1.2, alpha=0.85, label=f"{KEY_LABELS[p_id]} real")
        ax2.semilogx(fr[keep], md[keep] - np.max(md[keep]) + shift, color=colors[p_id], lw=1.2, ls="--", alpha=0.95)
    ax2.set_xlim(150, 18000)
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Relative dB (offset 28 dB / stroke; solid=real, dashed=model)")
    ax2.set_title("2. Held-out Spectra: Skin-Head Modes + Hammered Brass Shimmer")
    ax2.legend(fontsize=8, ncol=2, loc="lower left")
    ax2.grid(alpha=0.25)

    # Panel 3: Held-out 5-ms band envelopes
    ax3 = axes[1, 0]
    env_cases = [
        (61, None, "dum (low 0.15–2k)", LOW_SOS, "#1f77b4", 0.0),
        (63, None, "tak (hi >2k)", HIGH_SOS, "#ff7f0e", -22.0),
        (65, None, "slap (hi >2k)", HIGH_SOS, "#d62728", -44.0),
        (60, None, "shake (hi >2k)", HIGH_SOS, "#2ca02c", -66.0),
        (62, None, "roll (hi >2k)", HIGH_SOS, "#9467bd", -88.0),
    ]
    for p_id, gh, lbl, sos, col, yoff in env_cases:
        i = pick_held(p_id, gh)
        ev_f = max(4, round((ONSET_S + takes[i]["eval_seconds"]) / 0.005))
        er = _np_envelope(audio_list[i], sos)[:ev_f]
        em = _np_envelope(models[i], sos)[:ev_f] + offsets[takes[i].get("group", "default")]
        m_f = min(len(er), len(em))
        er, em = er[:m_f], em[:m_f]
        ref_pk = float(er.max())
        tt = np.arange(m_f) * 0.005
        ax3.plot(tt, np.maximum(er - ref_pk, -45.0) + yoff, color=col, lw=1.3, label=lbl)
        ax3.plot(tt, np.maximum(em - ref_pk, -45.0) + yoff, color=col, lw=1.3, ls="--")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("dB re peak (offset 22 dB / stroke; solid=real, dashed=model)")
    ax3.set_title("3. Held-out Envelopes: Dum Ring, Arrest, Slap Choke & Roll Tremolo")
    ax3.legend(fontsize=8, loc="upper right")
    ax3.grid(alpha=0.25)

    # Panel 4: Per-stroke held-out RMSE summary + metrics callout
    ax4 = axes[1, 1]
    strokes_present = [KEY_LABELS[p] for p in shaken.RIQQ_KEYS if KEY_LABELS[p] in eval_summary["per_stroke_held_out"]]
    x = np.arange(len(strokes_present))
    w = 0.26
    hi_e = [eval_summary["per_stroke_held_out"][s]["high_env_rmse_db"] for s in strokes_present]
    lo_e = [eval_summary["per_stroke_held_out"][s]["low_env_rmse_db"] for s in strokes_present]
    hi_c = [eval_summary["per_stroke_held_out"][s]["high_colour_rmse_db"] for s in strokes_present]
    ax4.bar(x - w, hi_e, width=w, label="High env RMSE (dB)", color="#ff7f0e")
    ax4.bar(x, lo_e, width=w, label="Low env RMSE (dB)", color="#1f77b4")
    ax4.bar(x + w, hi_c, width=w, label="Brass colour RMSE (dB)", color="#2ca02c")
    ax4.set_xticks(x)
    ax4.set_xticklabels(strokes_present, rotation=20)
    ax4.set_ylabel("RMSE (dB)")
    ax4.set_title("4. Held-out Error Breakdown (16 held-out takes / 7 stroke types)")
    ax4.legend(fontsize=8)
    ax4.grid(axis="y", alpha=0.25)

    tr, ho = eval_summary["train"], eval_summary["held_out"]
    info = (
        f"Train ({tr['count']}): hi_env={tr['high_env_rmse_db']} dB, lo_env={tr['low_env_rmse_db']} dB, "
        f"brass_col={tr['high_colour_rmse_db']} dB, STFT={tr['stft_loss']}\n"
        f"Held-out ({ho['count']}): hi_env={ho['high_env_rmse_db']} dB, lo_env={ho['low_env_rmse_db']} dB, "
        f"brass_col={ho['high_colour_rmse_db']} dB, STFT={ho['stft_loss']}\n"
        f"JAX-vs-Numba parity (7 keys): max rel RMS f64={parity['max_rel_rms_f64']:.2e}, f32={parity['max_rel_rms_f32']:.2e}"
    )
    ax4.text(0.02, 0.97, info, transform=ax4.transAxes, va="top", fontsize=7.8,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7f7f7", alpha=0.9))

    fig.suptitle("Egyptian Riqq (tambourine/riqq.toml) — GPU Physics Fit & Held-Out Audit", fontsize=13)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=115, bbox_inches="tight")
    plt.close(fig)


def behavioral_checks(config: dict) -> dict:
    """Measure velocity scaling, brightness shift, slap choking, and v127 headroom."""
    checks = {"peaks_v127": {}, "vel_db_span": {}, "bright_shift_db": {}}
    for pitch in shaken.RIQQ_KEYS:
        hold = 0.45 if pitch == 62 else 0.1
        ys = {
            vel: shaken.render([dict(time=0.05, off=0.05 + hold, pitch=pitch, velocity=vel)], 1.2, config)
            for vel in (45, 85, 127)
        }
        checks["peaks_v127"][KEY_LABELS[pitch]] = round(float(np.max(np.abs(ys[127]))), 4)
        l45 = 10.0 * math.log10(float(np.mean(ys[45] ** 2)) + 1e-30)
        l127 = 10.0 * math.log10(float(np.mean(ys[127] ** 2)) + 1e-30)
        checks["vel_db_span"][KEY_LABELS[pitch]] = round(l127 - l45, 2)

        def _tilt(sig):
            f, p = welch(sig, SR, nperseg=4096)
            hi = float(np.mean(p[(f >= 6000) & (f <= 16000)]))
            mid = float(np.mean(p[(f >= 2000) & (f < 5000)]))
            return 10.0 * math.log10((hi + 1e-30) / (mid + 1e-30))

        checks["bright_shift_db"][KEY_LABELS[pitch]] = round(_tilt(ys[127]) - _tilt(ys[45]), 2)

    dum_free = shaken.render([dict(time=0.05, off=0.15, pitch=61, velocity=110)], 1.0, config)
    slap_only = shaken.render([dict(time=0.12, off=0.20, pitch=65, velocity=100)], 1.0, config)
    dum_choked = shaken.render(
        [dict(time=0.05, off=0.15, pitch=61, velocity=110), dict(time=0.12, off=0.20, pitch=65, velocity=100)],
        1.0, config,
    )
    head_sos = butter(4, [150, 1000], "bandpass", fs=SR, output="sos")
    lo_free = sosfiltfilt(head_sos, dum_free)[int(0.20 * SR):int(0.35 * SR)]
    lo_chok = sosfiltfilt(head_sos, dum_choked - slap_only)[int(0.20 * SR):int(0.35 * SR)]
    checks["slap_choke_reduction_db"] = round(
        10.0 * math.log10((float(np.mean(lo_free ** 2)) + 1e-30) / (float(np.mean(lo_chok ** 2)) + 1e-30)), 2
    )
    return checks


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--takes", type=Path, required=True, help="Path to takes/takes.json")
    ap.add_argument("--seed-preset", type=Path, default=None, help="Initial seed riqq.toml")
    ap.add_argument("--out-preset", type=Path, required=True, help="Output fitted riqq.toml")
    ap.add_argument("--aud-dir", type=Path, required=True, help="Output directory for WAV pairs, etude, PNG, metrics")
    ap.add_argument("--sobol", type=int, default=192, help="Stage-1 Sobol samples")
    ap.add_argument("--de-pop", type=int, default=48, help="Stage-1 DE population size")
    ap.add_argument("--de-gens", type=int, default=24, help="Stage-1 DE generations")
    ap.add_argument("--grad-steps", type=int, default=240, help="Stage-2 Optax Adam steps")
    ap.add_argument("--lr", type=float, default=0.03, help="Stage-2 initial learning rate")
    ap.add_argument("--seed", type=int, default=7, help="Optimizer random seed")
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    print(f"[riqq_fit] JAX backend={jax.default_backend()}, devices={jax.devices()}", flush=True)
    args.aud_dir.mkdir(parents=True, exist_ok=True)

    raw_takes = json.loads(args.takes.read_text())
    takes_dir = args.takes.parent
    takes = []
    audio_list = []
    for raw_t in raw_takes:
        t = populate_take_weights(raw_t)
        p = resolve_take_path(t["path"], takes_dir)
        t["path"] = str(p)
        sec = (N_LONG if (int(t["pitch"]) in (60, 62) or t["eval_seconds"] > 0.28) else N_SHORT) / SR
        audio_list.append(load_take_audio(p, pitch=int(t["pitch"]), seconds=sec))
        takes.append(t)

    train_idx = [i for i, t in enumerate(takes) if not t["held_out"]]
    held_idx = [i for i, t in enumerate(takes) if t["held_out"]]
    print(f"[riqq_fit] Loaded {len(takes)} takes ({len(train_idx)} train, {len(held_idx)} held-out, {100.0*len(held_idx)/len(takes):.1f}%)", flush=True)

    seed_path = args.seed_preset or shaken.preset_path("tambourine", "riqq")
    base_c = shaken.load_config("tambourine", seed_path)
    saved_jitter = (base_c["hand"]["level_db"], base_c["hand"]["timing_ms"])

    (hf, ht60, hw), (jf, jt60, jw) = measure_initial_modes(takes, audio_list, train_idx)
    base_c["head"].update(frequencies=hf, t60=ht60, weights=hw)
    base_c["particles"].update(frequencies=jf, t60=jt60, weights=jw)
    n_h = len(hf)
    base_c["strokes"]["tak_head_weights"] = [float(np.clip(0.3 + 0.7 * (k / max(1, n_h - 1)) ** 0.5, 0.2, 1.0)) for k in range(n_h)]
    base_c["strokes"]["ka_head_weights"] = [float(np.clip(0.25 + 0.7 * (k / max(1, n_h - 1)) ** 0.5, 0.2, 1.0)) for k in range(n_h)]
    base_c["strokes"]["slap_head_weights"] = [float(np.clip(0.45 + 0.5 * (k / max(1, n_h - 1)) ** 0.4, 0.3, 1.0)) for k in range(n_h)]
    base_c["strokes"]["zill_head_weights"] = [float(np.clip(0.15 + 0.75 * (k / max(1, n_h - 1)) ** 0.6, 0.15, 1.0)) for k in range(n_h)]

    parity_pre = verify_parity(base_c)
    print(f"[riqq_fit] Pre-fit parity (7 keys): max_rel_f64={parity_pre['max_rel_rms_f64']:.2e}, max_rel_f32={parity_pre['max_rel_rms_f32']:.2e}", flush=True)
    if not parity_pre["passed"]:
        raise RuntimeError(f"JAX-vs-Numba parity check failed: {parity_pre}")

    base_c["hand"]["level_db"] = 0.0
    base_c["hand"]["timing_ms"] = 0.0

    loss_fn = build_train_loss_fn(base_c, takes, audio_list, train_idx)

    print("[riqq_fit] Stage 1: GPU-batched Sobol + DE global search...", flush=True)
    s1 = run_stage1_global(base_c, loss_fn, sobol_n=args.sobol, de_pop=args.de_pop, de_gens=args.de_gens, seed=args.seed)

    print("[riqq_fit] Stage 2: JAX autodiff (Optax Adam + cosine decay)...", flush=True)
    s2 = run_stage2_autodiff(s1["config"], loss_fn, steps=args.grad_steps, lr=args.lr)

    fitted_c = s2["config"]
    fitted_c["hand"]["level_db"], fitted_c["hand"]["timing_ms"] = saved_jitter
    fitted_c = calibrate_output_gain(fitted_c, target_peak=0.62)

    write_riqq_preset(args.out_preset, fitted_c)
    for copy_path in (args.aud_dir / "riqq.toml", args.aud_dir / "presets" / "riqq.toml"):
        if copy_path.resolve() != args.out_preset.resolve():
            write_riqq_preset(copy_path, fitted_c)
    print(f"[riqq_fit] Wrote fitted preset -> {args.out_preset}", flush=True)

    parity_post = verify_parity(fitted_c)
    print(f"[riqq_fit] Post-fit parity (7 keys): max_rel_f64={parity_post['max_rel_rms_f64']:.2e}, max_rel_f32={parity_post['max_rel_rms_f32']:.2e}", flush=True)

    eval_summary, models, offsets = evaluate_all_takes(fitted_c, takes, audio_list)
    behav = behavioral_checks(fitted_c)
    pairs = export_heldout_pairs(takes, audio_list, models, args.aud_dir, target_lufs=-23.0)
    etude = render_egyptian_etude(fitted_c, args.aud_dir / "etude.wav", target_lufs=-23.0)
    plot_diagnostic_4panel(fitted_c, takes, audio_list, models, offsets, eval_summary, parity_post, args.aud_dir / "diagnostic.png")

    metrics = dict(
        instrument="tambourine",
        preset="riqq",
        jax_backend=str(jax.default_backend()),
        wall_seconds=round(time.perf_counter() - t_start, 2),
        split=dict(total=len(takes), train=len(train_idx), held_out=len(held_idx), held_out_fraction=round(len(held_idx) / len(takes), 4)),
        stage1_global=s1["stats"],
        stage2_autodiff=s2["stats"],
        parity_pre=parity_pre,
        parity_post=parity_post,
        evaluation=eval_summary,
        behavioral=behav,
        heldout_pairs=pairs,
        etude=etude,
        output_gain=fitted_c["engine"]["output_gain"],
    )
    (args.aud_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(dict(
        wall_seconds=metrics["wall_seconds"],
        train=eval_summary["train"],
        held_out=eval_summary["held_out"],
        parity_f64=parity_post["max_rel_rms_f64"],
        etude=etude,
    ), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
