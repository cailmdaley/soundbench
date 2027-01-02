"""Differentiable JAX GPU fitter, held-out evaluator, and audition builder for `oud`.

Fits shared six-course fretless oud physics (contractive 65-tap FIR string loss,
3-stage stiff-string dispersion, paired double-course detuning and risha crossing
delay, fretless fingerboard stop damping, flexible risha excitation + dual-band
snap/tap transient, and 18-mode pear-bowl/spruce-rosette wooden corpus) to
isolated notes extracted from openly licensed acoustic oud recordings, holding
out >=30% of notes across registers.

Verifies exact 48 kHz Numba runtime parity against the JAX twin and exports
loudness-matched (-23 LUFS) held-out audition WAVs, a Bayati/Rast taqsim etude,
a 4-panel diagnostic PNG, and `metrics.json`.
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
import optax
import pyloudnorm
from scipy.signal import find_peaks, resample_poly
import soundfile as sf

from soundbench.scripts.models import oud
from soundbench.scripts.models.jax_fit.losses import a_weight_linear, stft_mag_jax
from soundbench.scripts.models.jax_fit.report import match_lufs
from soundbench.scripts.models.oud import SR, assign_course, load_config
from soundbench.scripts.models.string_fit import hearing

jax.config.update("jax_enable_x64", True)

KNOTS = np.array([65.0, 130.0, 260.0, 520.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0, 24000.0])
MIN_RATE = math.log(1000.0) / 5.0
THIRD_OCT_CENTERS = 1000.0 * 2.0 ** (np.arange(-11, 11) / 3.0)  # ~79 Hz .. 10 kHz


# ---------------------------------------------------------------------------
# Audio loading & isolated-note harvesting from openly licensed recordings
# ---------------------------------------------------------------------------

def load_mono_48k(path: Path) -> np.ndarray:
    y, sr = sf.read(path, dtype="float64", always_2d=True)
    x = y.mean(axis=1)
    if sr != SR:
        g = math.gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g)
    return np.asarray(x, dtype=np.float64)


def _attacks(x: np.ndarray, size: int = 1024, hop: int = 256) -> np.ndarray:
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (0, size)), size)[::hop]
    level = np.log(1e-4 + np.abs(np.fft.rfft(frames * np.hanning(size), axis=1)))[:, 4:220]
    rise = np.maximum(level[2:] - level[:-2], 0.0).mean(axis=1)
    baseline = np.convolve(rise, np.ones(41) / 41.0, mode="same")
    peaks, _ = find_peaks(rise - baseline, height=0.16, distance=10)
    return (peaks + 2) * hop / SR


def estimate_pitch_and_purity(y: np.ndarray, low: float = 34.0, high: float = 75.0):
    """Harmonic-comb pitch estimate with octave guard and sub-fundamental purity check."""
    fsize = 1 << 17
    ff = np.fft.rfftfreq(fsize, 1.0 / SR)
    P = np.abs(np.fft.rfft(y * np.hanning(len(y)), fsize))
    P2 = P * P
    lv = np.log(P / (P.max() + 1e-12) + 1e-3) - math.log(1e-3)
    grid = np.arange(low, high, 0.02)
    fgrid = 440.0 * 2.0 ** ((grid - 69.0) / 12.0)
    h = np.arange(1, 9)
    w = 0.84 ** np.arange(8)
    bins = fgrid[:, None] * fsize / SR
    b_hi = np.clip(np.rint(bins * h).astype(int), 0, fsize // 2)
    b_lo = np.clip(np.rint(bins * (h - 0.5)).astype(int), 0, fsize // 2)
    score = ((lv[b_hi] - lv[b_lo]) * w).sum(axis=1)
    idx = int(score.argmax())
    midi = float(grid[idx])
    clarity = float(score[idx])
    f0 = 440.0 * 2.0 ** ((midi - 69.0) / 12.0)
    if 0.5 * f0 >= 58.0:
        e_half = float(np.sum(P2[np.abs(ff - 0.5 * f0) < 0.04 * 0.5 * f0]))
        e_f0 = float(np.sum(P2[np.abs(ff - f0) < 0.04 * f0])) + 1e-18
        if e_half > 0.22 * e_f0:
            midi -= 12.0
            f0 *= 0.5
    sub_e = float(np.sum(P2[(ff >= 55.0) & (ff < 0.80 * f0)]))
    h_e = sum(float(np.sum(P2[np.abs(ff - k * f0) < 0.035 * k * f0])) for k in range(1, 22) if k * f0 <= 8000.0)
    tot_e = float(np.sum(P2[(ff >= 55.0) & (ff <= 8000.0)])) + 1e-18
    return midi, f0, clarity, h_e / tot_e, sub_e / tot_e


def harvest_solo_notes(
    path: Path,
    source_id: str,
    config: dict,
    *,
    min_dur: float = 0.26,
    min_purity: float = 0.78,
    max_sub: float = 0.09,
    min_jump: float = 4.5,
    max_per_pitch: int = 3,
    target_samples: int = 24000,
) -> list[dict]:
    """Extract clean monophonic notes from a solo oud recording, onset-aligned to 5 ms pre-roll."""
    x = load_mono_48k(path)
    times = np.r_[_attacks(x), len(x) / SR]
    raw_notes = []
    global_peak = float(np.max(np.abs(x)) + 1e-12)
    for a, b in zip(times, times[1:]):
        if b - a < min_dur:
            continue
        s_lo = max(0, int((a - 0.030) * SR))
        s_hi = min(len(x), int((a + 0.045) * SR))
        if s_hi - s_lo < 256:
            continue
        env = np.sqrt(np.convolve(x[s_lo:s_hi] ** 2, np.ones(96) / 96.0, mode="same"))
        pk_rel = int(np.argmax(env))
        loc_pk = float(env[pk_rel])
        if loc_pk < 0.020 * global_peak or pk_rel < 16:
            continue
        # Walk backward from the attack peak to the rising edge above any ringing tail.
        pre_floor = float(np.percentile(env[:pk_rel], 15))
        thresh = pre_floor + 0.18 * (loc_pk - pre_floor)
        below = np.flatnonzero(env[:pk_rel] <= thresh)
        i_on = s_lo + (int(below[-1]) if len(below) else 0)
        dur = b - i_on / SR - 0.015
        if dur < min_dur:
            continue
        pre_s = max(0, i_on - int(0.005 * SR))
        end_s = min(len(x), int((b - 0.015) * SR))
        y = x[pre_s:end_s].copy()
        pre = x[max(0, i_on - int(0.035 * SR)) : max(1, i_on - int(0.004 * SR))]
        att = y[int(0.005 * SR) : min(len(y), int(0.080 * SR))]
        jump = 20.0 * math.log10((math.sqrt(float(np.mean(att ** 2))) + 1e-12) / (math.sqrt(float(np.mean(pre ** 2))) + 1e-12))
        if jump < min_jump:
            continue
        # Reject double-attacks / late swells where 45..110 ms is much louder than the 5..45 ms attack.
        if len(y) > int(0.110 * SR):
            e_att0 = math.sqrt(float(np.mean(y[int(0.005 * SR) : int(0.045 * SR)] ** 2)) + 1e-12)
            e_late0 = math.sqrt(float(np.mean(y[int(0.045 * SR) : int(0.110 * SR)] ** 2)) + 1e-12)
            if e_late0 > 1.35 * e_att0:
                continue
        st = y[int(0.025 * SR) : min(len(y), int(0.50 * SR))]
        if len(st) < 4096:
            continue
        midi, f0, clarity, purity, sub_r = estimate_pitch_and_purity(st)
        if clarity < 10.0 or purity < min_purity or sub_r > max_sub:
            continue
        if not (config["strings"]["open_midi"][-1] - 1.0 <= midi <= config["strings"]["open_midi"][0] + 15.0):
            continue
        # Reject notes with strong pitch slide/vibrato drift inside the steady window.
        m1, _, _, _, _ = estimate_pitch_and_purity(st[: len(st) // 2], low=max(32.0, midi - 2.0), high=midi + 2.0)
        m2, _, _, _, _ = estimate_pitch_and_purity(st[len(st) // 2 :], low=max(32.0, midi - 2.0), high=midi + 2.0)
        if abs(m2 - m1) * 100.0 > 35.0:
            continue
        course = assign_course(midi, config)
        # Smooth 10 ms fade-out at clip boundary so truncated tails never click in FFT.
        fade = min(480, len(y) // 5)
        if fade > 8:
            y[-fade:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade)))
        # Normalize clip to fixed analysis RMS while recording original level.
        clip = y[:target_samples]
        raw_rms = float(np.sqrt(np.mean(clip ** 2)) + 1e-12)
        clip_norm = clip * (0.05 / raw_rms)
        valid_len = len(clip_norm)
        if valid_len < target_samples:
            clip_norm = np.pad(clip_norm, (0, target_samples - valid_len))
        raw_notes.append(
            dict(
                source=source_id,
                file=path.name,
                onset_s=round(i_on / SR, 4),
                duration_s=round(min(dur, target_samples / SR), 4),
                valid_samples=valid_len,
                midi=round(midi, 3),
                pitch_bin=int(round(midi)),
                frequency=round(f0, 3),
                course=course,
                is_stopped=bool((midi - config["strings"]["open_midi"][course]) > 0.15),
                jump_db=round(jump, 2),
                purity=round(purity, 4),
                sub_ratio=round(sub_r, 4),
                score=purity * min(dur, 0.7) * (1.0 + 0.03 * min(jump, 20.0)),
                audio=clip_norm,
            )
        )
    # Keep top `max_per_pitch` cleanest takes per rounded MIDI pitch.
    by_pitch: dict[int, list[dict]] = {}
    for item in raw_notes:
        by_pitch.setdefault(item["pitch_bin"], []).append(item)
    selected = []
    for p_bin in sorted(by_pitch):
        selected.extend(sorted(by_pitch[p_bin], key=lambda r: -r["score"])[:max_per_pitch])
    return selected


def harvest_single_file_note(
    path: Path,
    source_id: str,
    approx_midi: float,
    config: dict,
    *,
    target_samples: int = 24000,
) -> dict:
    """Extract a single pre-isolated studio oud note (e.g. hammondman CC0 G2/A2/C3)."""
    x = load_mono_48k(path)
    pk = float(np.max(np.abs(x)) + 1e-12)
    i_on = int(np.argmax(np.abs(x) > 0.04 * pk))
    pre_s = max(0, i_on - int(0.005 * SR))
    y = x[pre_s:].copy()
    st = y[int(0.03 * SR) : min(len(y), int(0.60 * SR))]
    midi, f0, clarity, purity, sub_r = estimate_pitch_and_purity(st, low=approx_midi - 2.0, high=approx_midi + 2.0)
    course = assign_course(midi, config)
    clip = y[:target_samples].copy()
    fade = min(480, len(clip) // 6)
    clip[-fade:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade)))
    rms = float(np.sqrt(np.mean(clip ** 2)) + 1e-12)
    clip_norm = clip * (0.05 / rms)
    valid_len = len(clip_norm)
    if valid_len < target_samples:
        clip_norm = np.pad(clip_norm, (0, target_samples - valid_len))
    return dict(
        source=source_id,
        file=path.name,
        onset_s=round(i_on / SR, 4),
        duration_s=round(min(len(y) / SR, target_samples / SR), 4),
        valid_samples=valid_len,
        midi=round(midi, 3),
        pitch_bin=int(round(midi)),
        frequency=round(f0, 3),
        course=course,
        is_stopped=bool((midi - config["strings"]["open_midi"][course]) > 0.15),
        jump_db=30.0,
        purity=round(purity, 4),
        sub_ratio=round(sub_r, 4),
        score=2.0,
        audio=clip_norm,
    )


def build_datasets(raw_dir: Path, preset_kind: str = "default"):
    """Curate deterministic train/held-out (>=30%) note splits for Egyptian or Istanbul oud."""
    target_samples = int(0.55 * SR)  # 550 ms window: captures full attack + body + clear string decay
    if preset_kind == "default":
        cfg = load_config()
        notes = []
        notes.extend(harvest_solo_notes(raw_dir / "wiki_andy_jordan_2v2.wav", "andy", cfg, min_dur=0.24, min_purity=0.72, max_sub=0.12, min_jump=4.0, max_per_pitch=4, target_samples=target_samples))
        notes.extend(harvest_solo_notes(raw_dir / "wiki_andy_jordan_1v2_long.wav", "andy", cfg, min_dur=0.24, min_purity=0.74, max_sub=0.11, min_jump=4.0, max_per_pitch=4, target_samples=target_samples))
        if (raw_dir / "wiki_andy_jordan_1v2_short.wav").exists():
            notes.extend(harvest_solo_notes(raw_dir / "wiki_andy_jordan_1v2_short.wav", "andy", cfg, min_dur=0.24, min_purity=0.74, max_sub=0.11, min_jump=4.0, max_per_pitch=3, target_samples=target_samples))
        notes.extend(harvest_solo_notes(raw_dir / "fs_162410_hieronyme_fez_ud_tuning.mp3", "fez", cfg, min_dur=0.30, min_purity=0.84, max_sub=0.07, min_jump=5.0, max_per_pitch=3, target_samples=target_samples))
        # Deduplicate close takes per (source, pitch_bin) and keep balanced set (~22–34 notes).
        by_key: dict[tuple[str, int], list[dict]] = {}
        for n in notes:
            by_key.setdefault((n["source"], n["pitch_bin"]), []).append(n)
        curated = []
        for (src, pb), items in sorted(by_key.items()):
            cap = 4 if src == "andy" else 3
            curated.extend(sorted(items, key=lambda r: -r["score"])[:cap])
    elif preset_kind == "istanbul":
        cfg = load_config(oud.preset_path("oud", "istanbul"))
        curated = harvest_solo_notes(
            raw_dir / "fs_115226_xserra_oud.mp3",
            "xserra",
            cfg,
            min_dur=0.26,
            min_purity=0.84,
            max_sub=0.07,
            min_jump=5.0,
            max_per_pitch=4,
            target_samples=target_samples,
        )
    else:
        raise ValueError(f"unknown preset_kind {preset_kind!r}")

    # Deterministic stratified train / held-out split (>=30% held out across low/mid/high registers).
    curated.sort(key=lambda r: (r["midi"], r["source"], r["onset_s"]))
    train, held = [], []
    for idx, item in enumerate(curated):
        # Every 3rd note across sorted pitch order is strictly held out (33.3% held out across ALL registers!).
        if idx % 3 == 1:
            held.append(item)
        else:
            train.append(item)
    return train, held, cfg


# ---------------------------------------------------------------------------
# Differentiable JAX Physical Twin (exact match to `oud.py` / `banjo._render`)
# ---------------------------------------------------------------------------

def _fft_size(seconds: float) -> int:
    return 1 << math.ceil(math.log2(max(seconds + 0.5, 2.7) * SR))


def fir_loss_jax(rates: jnp.ndarray, f0: jnp.ndarray) -> jnp.ndarray:
    """Differentiable 65-tap contractive minimum-phase FIR matching `string_loss.design_loss`."""
    grid = jnp.linspace(0.0, 24000.0, 257)
    r_interp = jnp.interp(jnp.log(jnp.maximum(grid, 1.0)), jnp.log(jnp.asarray(KNOTS)), rates)
    r_interp = jnp.maximum(r_interp, MIN_RATE)
    target = jnp.exp(-2.0 * r_interp / f0)
    spectrum = target * jnp.exp(-2j * jnp.pi * grid * 64.0 / SR)
    linear = jnp.fft.irfft(spectrum, 512)[:129] * jnp.hamming(129)
    n_hilb = 8192
    spec_h0 = jnp.fft.fft(linear, n_hilb)
    mag = jnp.sqrt(spec_h0.real ** 2 + spec_h0.imag ** 2 + 1e-18)
    log_m = 0.5 * jnp.log(mag + 1e-7 * jnp.min(mag))
    cep = jnp.fft.ifft(log_m).real
    causal = jnp.concatenate((jnp.ones(1), jnp.full(n_hilb // 2 - 1, 2.0), jnp.ones(1), jnp.zeros(n_hilb // 2 - 1)))
    h = jnp.fft.ifft(jnp.exp(jnp.fft.fft(cep * causal))).real[:65]
    spec_h = jnp.fft.fft(h, n_hilb)
    resp = jnp.sqrt(spec_h.real ** 2 + spec_h.imag ** 2 + 1e-18)
    bound = jnp.max(resp) + jnp.pi / float(n_hilb) * jnp.sum(jnp.arange(65) * jnp.abs(h))
    return h * jnp.minimum(1.0, (1.0 - 1e-7) / bound)


def discrete_loop_jax(f: jnp.ndarray, z: jnp.ndarray, pitch: jnp.ndarray, rates: jnp.ndarray, dispersion: jnp.ndarray, stages: jnp.ndarray):
    """Exact 65-tap FIR, 3-stage dispersion cascade, and fundamental-compensated Thiran loop."""
    low = jnp.floor(pitch)
    frac = pitch - low
    f_lo = 440.0 * (2.0 ** ((low - 69.0) / 12.0))
    f_hi = 440.0 * (2.0 ** ((low + 1.0 - 69.0) / 12.0))
    h = (1.0 - frac) * fir_loss_jax(rates, f_lo) + frac * fir_loss_jax(rates, f_hi)
    f0 = 440.0 * (2.0 ** ((pitch - 69.0) / 12.0))
    w0 = 2.0 * jnp.pi * f0 / SR
    phase = -jnp.angle(jnp.sum(h * jnp.exp(-1j * w0 * jnp.arange(65))))
    ds = jnp.concatenate((jnp.array([dispersion]), stages))
    phase = phase + jnp.sum(2.0 * jnp.arctan((1.0 - ds) / (1.0 + ds) * jnp.tan(w0 / 2.0)))
    delay = SR / f0 - phase / w0
    integer = jnp.floor(delay - 0.5)
    t_w = jnp.tan(w0 / 2.0)
    u_w = jnp.tan(w0 * (delay - integer) / 2.0)
    a = (t_w - u_w) / (t_w + u_w)
    nfft = (f.shape[0] - 1) * 2
    loop = (z ** integer) * (a + z) / (1.0 + a * z) * jnp.fft.rfft(h, nfft)
    for k in range(4):
        d = ds[k]
        loop = loop * (d + z) / (1.0 + d * z)
    return loop


def body_response_jax(z: jnp.ndarray, mode_hz: jnp.ndarray, mode_t60: jnp.ndarray, mode_w: jnp.ndarray, direct: jnp.ndarray):
    """Parallel peak-normalized causal pear-bowl + spruce-rosette body matching `oud.render`."""
    def step(acc, mode):
        hz, t60, w = mode
        r = jnp.exp(-jnp.log(1000.0) / (SR * t60))
        ang = 2.0 * jnp.pi * hz / SR
        b0 = (1.0 - r) * jnp.abs(1.0 - r * jnp.exp(-2j * ang))
        return acc + w * b0 / (1.0 - 2.0 * r * jnp.cos(ang) * z + (r * r) * (z * z)), None

    total, _ = jax.lax.scan(step, jnp.zeros_like(z), (mode_hz, mode_t60, mode_w))
    return direct + total


def bandpass_response_jax(z: jnp.ndarray, hz: jnp.ndarray, t60: jnp.ndarray):
    """Peak-normalized 2nd-order bandpass matching `oud._bandpass_impulse` exactly."""
    r = jnp.exp(-jnp.log(1000.0) / (SR * t60))
    w = 2.0 * jnp.pi * hz / SR
    b0 = (1.0 - r) * jnp.abs(1.0 - r * jnp.exp(-2j * w)) / jnp.maximum(jnp.abs(1.0 - jnp.exp(-2j * w)), 1e-6)
    return b0 * (1.0 - z * z) / (1.0 - 2.0 * r * jnp.cos(w) * z + (r * r) * (z * z))


def init_fit_params(config: dict, train_notes: list[dict]):
    """Initialize unconstrained JAX latents from the physical oud preset prior."""
    s, x, b, br = config["strings"], config["excitation"], config["body"], config["bridge"]
    # Base shared log-increments of decay rate across the 10 knots + small per-course deltas.
    rates_init = np.log(1000.0) / np.asarray(s["decay_t60"], dtype=np.float64)  # (6, 10)
    mean_rates = np.mean(rates_init, axis=0)
    base_inc = np.maximum(np.diff(np.r_[MIN_RATE, mean_rates]), 0.05)
    base_loss = np.log(base_inc)
    # Per-course multiplier delta (log space) initialized from preset ratios.
    course_scale = np.log(np.clip(rates_init[:, 0] / mean_rates[0], 0.5, 2.0))
    course_tilt = np.zeros(6, dtype=np.float64)

    n_modes = len(b["frequency_hz"])
    n_notes = len(train_notes)
    sources = sorted({n["source"] for n in train_notes})
    primary_src = "andy" if "andy" in sources else sources[0]
    src_map = {src: i for i, src in enumerate(sources)}

    params = dict(
        base_loss=jnp.asarray(base_loss, dtype=jnp.float64),
        course_scale=jnp.asarray(course_scale, dtype=jnp.float64),
        course_tilt=jnp.asarray(course_tilt, dtype=jnp.float64),
        stopped_rate=jnp.asarray(math.log(max(s["stopped_rate_add"], 0.1)), dtype=jnp.float64),
        stopped_corner=jnp.asarray(0.0, dtype=jnp.float64),
        stages=jnp.full((6, 3), -2.5, dtype=jnp.float64),
        course_cents=jnp.asarray(np.log(np.clip((np.asarray(s["polarization_cents"]) - 0.6) / np.maximum(3.8 - np.asarray(s["polarization_cents"]), 0.2), 0.05, 20.0)), dtype=jnp.float64),
        course_rate=jnp.asarray(np.log(np.asarray(s["polarization_rate"])), dtype=jnp.float64),
        course_delay=jnp.asarray(math.log(max(min(x["course_delay_ms"], 2.4), 0.8)), dtype=jnp.float64),
        pick_ms=jnp.asarray(math.log(x["pick_ms"]), dtype=jnp.float64),
        lowpass_hz=jnp.asarray(math.log(x["lowpass_hz"]), dtype=jnp.float64),
        string_corner=jnp.asarray(np.log(np.asarray(x["string_corner"])), dtype=jnp.float64),
        position=jnp.asarray(math.log((x["position"] - 0.06) / (0.42 - x["position"])), dtype=jnp.float64),
        pluck_comb=jnp.asarray(math.log(x["pluck_comb"] / max(1.0 - x["pluck_comb"], 0.05)), dtype=jnp.float64),
        tap_hz=jnp.asarray(math.log(x["tap_hz"]), dtype=jnp.float64),
        tap_t60=jnp.asarray(math.log(x["tap_t60"]), dtype=jnp.float64),
        tap_gain=jnp.asarray(math.log(max(x["tap_gain"], 1e-4)), dtype=jnp.float64),
        snap_hz=jnp.asarray(math.log(x["snap_hz"]), dtype=jnp.float64),
        snap_t60=jnp.asarray(math.log(x["snap_t60"]), dtype=jnp.float64),
        snap_gain=jnp.asarray(math.log(max(x["snap_gain"], 1e-4)), dtype=jnp.float64),
        mode_freq=jnp.zeros(n_modes, dtype=jnp.float64),
        mode_t60=jnp.zeros(n_modes, dtype=jnp.float64),
        mode_weight=jnp.asarray(np.arctanh(np.clip(np.asarray(b["weights"], dtype=np.float64) / 6.0, -0.85, 0.85)), dtype=jnp.float64),
        direct=jnp.asarray(math.log(max(br["direct"], 1e-4)), dtype=jnp.float64),
        # Per-note nuisances (not exported to preset!)
        note_level=jnp.zeros(n_notes, dtype=jnp.float64),
        note_detune=jnp.zeros(n_notes, dtype=jnp.float64),
        note_beta_off=jnp.zeros(n_notes, dtype=jnp.float64),
        note_onset=jnp.zeros(n_notes, dtype=jnp.float64),
        note_corner=jnp.zeros(n_notes, dtype=jnp.float64),
        # Recording-source tilt nuisance for non-primary sources (primary locked to 0.0).
        source_tilt=jnp.zeros(len(sources), dtype=jnp.float64),
    )
    meta = dict(
        init_base_loss=base_loss.copy(),
        init_mode_w=np.arctanh(np.clip(np.asarray(b["weights"], dtype=np.float64) / 6.0, -0.85, 0.85)),
        base_mode_hz=np.asarray(b["frequency_hz"], dtype=np.float64),
        base_mode_t60=np.asarray(b["t60_seconds"], dtype=np.float64),
        base_mode_w=np.asarray(b["weights"], dtype=np.float64),
        dispersion=np.asarray(s["dispersion"], dtype=np.float64),
        paired=np.asarray(s["course_paired"], dtype=bool),
        pol_mix=np.asarray(s["polarization_mix"], dtype=np.float64),
        open_midi=np.asarray(s["open_midi"], dtype=np.float64),
        sources=sources,
        primary_src_idx=src_map[primary_src],
        src_map=src_map,
    )
    return params, meta


def decode_physical(p: dict, meta: dict) -> dict:
    """Map unconstrained latents into bounded physical oud parameters."""
    base_rates = MIN_RATE + jnp.cumsum(jnp.exp(jnp.clip(p["base_loss"], -8.0, 6.0)))
    k_norm = jnp.linspace(0.0, 1.0, len(KNOTS))
    scales = jnp.exp(jnp.clip(p["course_scale"], -0.55, 0.55))[:, None]
    tilts = jnp.exp(jnp.clip(p["course_tilt"], -0.45, 0.45)[:, None] * k_norm[None, :])
    rates = jnp.maximum(MIN_RATE, base_rates[None, :] * scales * tilts)

    # Anchor Helmholtz air cavity A0 (95..152 Hz), lower bowl (140..215 Hz), and main spruce top T(1,1) (190..285 Hz).
    base_hz = jnp.asarray(meta["base_mode_hz"])
    base_t60 = jnp.asarray(meta["base_mode_t60"])
    hz_all = base_hz * jnp.exp(0.22 * jnp.tanh(p["mode_freq"]))
    hz0 = 95.0 + 57.0 * jax.nn.sigmoid(p["mode_freq"][0] + math.log(max(meta["base_mode_hz"][0] - 95.0, 1.0) / max(152.0 - meta["base_mode_hz"][0], 1.0)))
    hz1 = 140.0 + 75.0 * jax.nn.sigmoid(p["mode_freq"][1] + math.log(max(meta["base_mode_hz"][1] - 140.0, 1.0) / max(215.0 - meta["base_mode_hz"][1], 1.0)))
    hz2 = 190.0 + 95.0 * jax.nn.sigmoid(p["mode_freq"][2] + math.log(max(meta["base_mode_hz"][2] - 190.0, 1.0) / max(285.0 - meta["base_mode_hz"][2], 1.0)))
    mode_hz = hz_all.at[0].set(hz0).at[1].set(hz1).at[2].set(hz2)
    # Realistic wooden pear-bowl damping (broad Q, no narrow 240 ms sine-needle modes).
    t60_cap = jnp.where(base_hz < 350.0, 0.11, jnp.where(base_hz < 1200.0, 0.065, 0.035))
    mode_t60 = jnp.clip(base_t60 * jnp.exp(0.65 * jnp.tanh(p["mode_t60"])), 0.004, t60_cap)
    # Signed modal residues allow constructive phase addition between A0, lower bowl, and T(1,1).
    mode_w = 6.0 * jnp.tanh(p["mode_weight"])

    return dict(
        rates=rates,
        stopped_rate_add=jnp.exp(jnp.clip(p["stopped_rate"], -3.0, 1.8)),
        stopped_corner_scale=0.55 + 0.45 * jax.nn.sigmoid(p["stopped_corner"] + 0.6),
        stages=-0.55 * jax.nn.sigmoid(p["stages"]),
        course_cents=0.6 + 3.2 * jax.nn.sigmoid(p["course_cents"]),
        course_rate=jnp.exp(jnp.clip(p["course_rate"], -0.45, 0.45)),
        course_delay_ms=jnp.clip(jnp.exp(p["course_delay"]), 0.7, 2.6),
        pick_ms=jnp.clip(jnp.exp(p["pick_ms"]), 0.22, 2.2),
        lowpass_hz=jnp.clip(jnp.exp(p["lowpass_hz"]), 400.0, 9000.0),
        string_corner=jnp.exp(jnp.clip(p["string_corner"], -0.45, 0.45)),
        position=0.06 + 0.36 * jax.nn.sigmoid(p["position"]),
        pluck_comb=0.25 + 0.72 * jax.nn.sigmoid(p["pluck_comb"]),
        tap_hz=jnp.clip(jnp.exp(p["tap_hz"]), 500.0, 2600.0),
        tap_t60=jnp.clip(jnp.exp(p["tap_t60"]), 0.0025, 0.016),
        tap_gain=jnp.clip(jnp.exp(p["tap_gain"]), 1e-5, 0.04),
        snap_hz=jnp.clip(jnp.exp(p["snap_hz"]), 1800.0, 7500.0),
        snap_t60=jnp.clip(jnp.exp(p["snap_t60"]), 0.0012, 0.014),
        snap_gain=jnp.clip(jnp.exp(p["snap_gain"]), 1e-5, 0.04),
        mode_hz=mode_hz,
        mode_t60=mode_t60,
        mode_w=mode_w,
        direct=jnp.clip(jnp.exp(p["direct"]), 0.002, 0.45),
        note_level=jnp.exp(jnp.clip(p["note_level"], -2.5, 2.5)),
        note_detune=25.0 * jnp.tanh(p["note_detune"]),
        note_beta_off=0.14 * jnp.tanh(p["note_beta_off"]),
        note_onset=0.008 * jnp.tanh(p["note_onset"]),
        note_corner=jnp.exp(jnp.clip(p["note_corner"], -0.45, 0.45)),
        source_tilt=jnp.clip(p["source_tilt"], -0.5, 0.5).at[meta["primary_src_idx"]].set(0.0),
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
    """Render a batch of isolated oud notes through the exact differentiable JAX twin."""
    q = decode_physical(p, meta)
    nfft = _fft_size(samples / SR)
    f = jnp.fft.rfftfreq(nfft, 1.0 / SR)
    z = jnp.exp(-2j * jnp.pi * f / SR)
    body = body_response_jax(z, q["mode_hz"], q["mode_t60"], q["mode_w"], q["direct"])
    pole_hp = math.exp(-2.0 * math.pi * 10.0 / SR)
    hp = ((1.0 + pole_hp) / 2.0) * (1.0 - z) / (1.0 - pole_hp * z)
    tap_H = bandpass_response_jax(z, q["tap_hz"], q["tap_t60"])
    snap_H = bandpass_response_jax(z, q["snap_hz"], q["snap_t60"])

    courses = jnp.asarray([n["course"] for n in notes], dtype=jnp.int32)
    midis = jnp.asarray([n["midi"] for n in notes], dtype=jnp.float64)
    is_stopped_arr = jnp.asarray([1.0 if n["is_stopped"] else 0.0 for n in notes], dtype=jnp.float64)
    src_ids = jnp.asarray([meta["src_map"].get(n["source"], meta["primary_src_idx"]) for n in notes], dtype=jnp.int32)
    dispersion = jnp.asarray(meta["dispersion"], dtype=jnp.float64)
    paired_arr = jnp.asarray(meta["paired"], dtype=jnp.float64)
    pol_mix_arr = jnp.asarray(meta["pol_mix"], dtype=jnp.float64)
    open_midi_arr = jnp.asarray(meta["open_midi"], dtype=jnp.float64)
    onset_pad = round(0.005 * SR)  # match 5 ms pre-roll in harvested real clips

    def one(args):
        idx, c_idx, midi0, stopped, s_id = args
        detune_c = q["note_detune"][idx] if use_nuisances else 0.0
        pitch = midi0 + detune_c / 100.0
        f0 = 440.0 * (2.0 ** ((pitch - 69.0) / 12.0))
        fret = jnp.maximum(0.0, pitch - open_midi_arr[c_idx])
        nom_beta = jnp.minimum(q["position"] * (2.0 ** (fret / 12.0)), 0.45)
        beta = jnp.clip(nom_beta + (q["note_beta_off"][idx] if use_nuisances else 0.0), 0.04, 0.46)
        spread = 0.014 * paired_arr[c_idx]
        beta1 = jnp.clip(beta - 0.5 * spread, 0.02, 0.48)
        beta2 = jnp.clip(beta + 0.5 * spread, 0.02, 0.48)

        # Symmetric unison detuning (+/-cents/2) on paired courses 1..5; one-sided on single bass 6.
        half_c = 0.5 * paired_arr[c_idx] * q["course_cents"][c_idx]
        pitch1 = pitch - half_c / 100.0
        f0_1 = 440.0 * (2.0 ** ((pitch1 - 69.0) / 12.0))
        loop1 = discrete_loop_jax(f, z, pitch1, q["rates"][c_idx], dispersion[c_idx], q["stages"][c_idx])
        loop1 = loop1 * jnp.exp(-stopped * q["stopped_rate_add"] / f0_1)
        str1 = 1.0 / (1.0 - loop1)

        # Companion lane waveguide (double course 1..5 or 2nd polarization on bass course 6)
        pitch2 = pitch + (q["course_cents"][c_idx] - half_c) / 100.0
        f0_2 = 440.0 * (2.0 ** ((pitch2 - 69.0) / 12.0))
        rates2 = q["rates"][c_idx] * q["course_rate"][c_idx]
        loop2 = discrete_loop_jax(f, z, pitch2, rates2, dispersion[c_idx], q["stages"][c_idx])
        loop2 = loop2 * jnp.exp(-stopped * q["stopped_rate_add"] / f0_2)
        str2 = 1.0 / (1.0 - loop2)

        # Flexible risha pulse (velocity=96 nominal for parity; note_level absorbs per-note gain).
        v_nom = 96.0 / 127.0
        width_s = jnp.clip(q["pick_ms"] * (v_nom ** -0.22), 0.04, 4.5) / 1000.0
        pole = jnp.exp(-2.0 / (SR * width_s))
        corner = q["lowpass_hz"] * q["string_corner"][c_idx] * (v_nom ** 0.45)
        corner = corner * (1.0 - stopped + stopped * q["stopped_corner_scale"])
        if use_nuisances:
            corner = corner * q["note_corner"][idx]
        corner = jnp.clip(corner, 120.0, 20000.0)
        alpha = 1.0 - jnp.exp(-2.0 * jnp.pi * corner / SR)
        pulse = (1.0 - pole) / (1.0 - pole * z) * alpha / (1.0 - (1.0 - alpha) * z)

        if exact_comb_interp:
            tr1 = jnp.maximum(1.0, beta1 * SR / f0_1)
            c1 = jnp.floor(tr1)
            fr1 = tr1 - c1
            comb1 = 1.0 - q["pluck_comb"] * ((1.0 - fr1) * (z ** c1) + fr1 * (z ** (c1 + 1.0)))
            tr2 = jnp.maximum(1.0, beta2 * SR / f0_2)
            c2 = jnp.floor(tr2)
            fr2 = tr2 - c2
            comb2 = 1.0 - q["pluck_comb"] * ((1.0 - fr2) * (z ** c2) + fr2 * (z ** (c2 + 1.0)))
        else:
            comb1 = 1.0 - q["pluck_comb"] * jnp.exp(-2j * jnp.pi * f * beta1 / f0_1)
            comb2 = 1.0 - q["pluck_comb"] * jnp.exp(-2j * jnp.pi * f * beta2 / f0_2)

        w2 = pol_mix_arr[c_idx]
        d_sec = paired_arr[c_idx] * q["course_delay_ms"] / 1000.0
        if exact_comb_interp:
            d_sec = jnp.round(d_sec * SR) / SR
        delay2 = jnp.exp(-2j * jnp.pi * f * d_sec)
        amp_nom = v_nom ** 1.45
        str_spec = amp_nom * pulse * ((1.0 - w2) * comb1 * str1 + w2 * comb2 * delay2 * str2)

        # Dual-band risha snap + spruce-top tap transient
        trans_spec = q["tap_gain"] * (v_nom ** 1.5) * tap_H + q["snap_gain"] * (v_nom ** 1.8) * snap_H
        spec = (str_spec * body * hp) + trans_spec

        # Apply subtle source-recording tilt nuisance ONLY for secondary sources during training.
        if use_nuisances:
            tilt = q["source_tilt"][s_id]
            spec = spec * (((f + 150.0) / 800.0) ** tilt)
            t_shift = (onset_pad / SR) + q["note_onset"][idx]
            spec = spec * jnp.exp(-2j * jnp.pi * f * t_shift)
        else:
            spec = spec * jnp.exp(-2j * jnp.pi * f * (onset_pad / SR))

        raw = jnp.fft.irfft(spec, nfft)[:samples]
        raw = raw * (0.05 / jnp.sqrt(jnp.mean(raw ** 2) + 1e-20))
        if use_nuisances:
            raw = raw * q["note_level"][idx]
        return raw

    return jax.lax.map(jax.checkpoint(one), (jnp.arange(len(notes)), courses, midis, is_stopped_arr, src_ids))


# ---------------------------------------------------------------------------
# Multi-objective acoustic loss (STFT + 1/3-oct + attack/sustain + partial decay)
# ---------------------------------------------------------------------------

def _third_oct_matrix(nfft: int = 32768) -> jnp.ndarray:
    ff = np.fft.rfftfreq(nfft, 1.0 / SR)
    rows = []
    for fc in THIRD_OCT_CENTERS:
        m = ((ff >= fc * 2.0 ** (-1.0 / 6.0)) & (ff < fc * 2.0 ** (1.0 / 6.0))).astype(np.float64)
        rows.append(m)
    return jnp.asarray(np.stack(rows), dtype=jnp.float64)


def _floored_stft_loss(pred, target, fft_sizes=(256, 512, 1024, 2048, 4096), sr=float(SR)):
    """A-weighted multi-scale STFT loss with a -48 dB relative floor so room hiss cannot hijack gradients."""
    total = jnp.asarray(0.0, dtype=pred.dtype)
    for n_fft in fft_sizes:
        hop = n_fft // 4
        mp = stft_mag_jax(pred, n_fft, hop)
        mt = stft_mag_jax(target, n_fft, hop)
        freqs = jnp.fft.rfftfreq(n_fft, 1.0 / sr).astype(pred.dtype)
        mask = ((freqs >= 65.0) & (freqs <= 10000.0)).astype(pred.dtype)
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


def make_loss_fn(train_notes: list[dict], meta: dict):
    samples = len(train_notes[0]["audio"])
    targets = jnp.asarray(np.stack([n["audio"] for n in train_notes]), dtype=jnp.float64)
    masks = jnp.asarray(
        np.stack([np.concatenate([np.ones(n["valid_samples"]), np.zeros(samples - n["valid_samples"])]) for n in train_notes]),
        dtype=jnp.float64,
    )
    nfft_oct = 1 << math.ceil(math.log2(max(samples, 8192)))
    band_mat = _third_oct_matrix(nfft_oct)
    floor_lin = 10.0 ** (-45.0 / 10.0)

    def third_oct_db(x, i0=0, i1=None):
        seg = x[:, i0:i1]
        win = jnp.hanning(seg.shape[-1])[None, :]
        spec2 = jnp.abs(jnp.fft.rfft(seg * win, n=nfft_oct, axis=-1)) ** 2
        band_e = jnp.einsum("nf,bf->nb", spec2, band_mat)
        band_e = band_e / (jnp.sum(band_e, axis=-1, keepdims=True) + 1e-18)
        return 10.0 * jnp.log10(jnp.maximum(band_e, floor_lin))

    tgt_oct_full = third_oct_db(targets * masks)
    a0, a1 = round(0.005 * SR), round(0.055 * SR)
    s0, s1 = round(0.085 * SR), round(0.280 * SR)
    tgt_oct_att = third_oct_db(targets * masks, a0, a1)
    tgt_oct_sus = third_oct_db(targets * masks, s0, s1)

    # Mask 1/3-octave spectral loss to each note's active bands (>=0.85*f0, within 35 dB of peak).
    tgt_oct_np = np.asarray(tgt_oct_full)
    oct_mask_np = np.stack([active_third_oct_mask(tgt_oct_np[i], n["frequency"]).astype(np.float64) for i, n in enumerate(train_notes)])
    oct_mask = jnp.asarray(oct_mask_np, dtype=jnp.float64)
    oct_denom = jnp.sum(oct_mask) + 1e-8

    def att_sus_db(x):
        ea = jnp.sqrt(jnp.mean(x[:, a0:round(0.045 * SR)] ** 2, axis=-1) + 1e-12)
        es = jnp.sqrt(jnp.mean(x[:, s0:s1] ** 2, axis=-1) + 1e-12)
        return 20.0 * jnp.log10((ea + 1e-7) / (es + 1e-7))

    tgt_as = att_sus_db(targets)

    # 10 ms RMS envelope track for decay matching (T20/T30 fidelity).
    hop = 480
    n_fr = samples // hop

    def env_db(x):
        xr = x[:, : n_fr * hop].reshape(x.shape[0], n_fr, hop)
        rms = jnp.sqrt(jnp.mean(xr ** 2, axis=-1) + 1e-10)
        return 20.0 * jnp.log10(jnp.maximum(rms / (jnp.max(rms, axis=-1, keepdims=True) + 1e-8), 3e-3))

    tgt_env = env_db(targets * masks)
    env_mask = masks[:, : n_fr * hop].reshape(masks.shape[0], n_fr, hop).mean(axis=-1)

    init_base_loss = jnp.asarray(meta["init_base_loss"], dtype=jnp.float64)
    init_mode_w = jnp.asarray(meta["init_mode_w"], dtype=jnp.float64)
    corpus_band_mask = jnp.asarray(((THIRD_OCT_CENTERS >= 100.0) & (THIRD_OCT_CENTERS <= 8500.0)).astype(np.float64))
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
        as_err = jnp.mean(jnp.abs(att_sus_db(pm) - tgt_as))
        env_err = jnp.sum(jnp.abs(env_db(pm) - tgt_env) * env_mask) / (jnp.sum(env_mask) + 1e-8)

        # Smooth physical priors prevent overfitting while preserving viscoelastic high-frequency rolloff.
        reg = (
            beta_reg * jnp.mean(p["note_beta_off"] ** 2)
            + nuisance_reg * (jnp.mean(p["note_corner"] ** 2) + 0.5 * jnp.mean(p["note_detune"] ** 2) + 0.4 * jnp.mean(p["note_onset"] ** 2))
            + 0.10 * jnp.mean(p["course_scale"] ** 2)
            + 0.14 * jnp.mean(p["course_tilt"] ** 2)
            + 0.12 * jnp.mean(p["string_corner"] ** 2)
            + 0.03 * (p["course_delay"] - math.log(1.6)) ** 2
            + 0.02 * jnp.mean(p["mode_freq"] ** 2)
            + 0.02 * jnp.mean(p["mode_t60"] ** 2)
            + 0.015 * jnp.mean((p["mode_weight"] - init_mode_w) ** 2)
            + 0.01 * jnp.mean((p["stages"] + 2.5) ** 2)
            + 0.15 * jnp.mean(p["source_tilt"] ** 2)
            + 0.015 * jnp.mean((p["base_loss"] - init_base_loss) ** 2)
            + 0.01 * jnp.mean(jnp.diff(p["base_loss"], n=2) ** 2)
        )
        return stft + 0.22 * oct_full_err + 0.30 * corpus_oct_err + 0.10 * oct_att_err + 0.12 * oct_sus_err + 0.20 * as_err + 0.12 * env_err + reg

    return loss_fn


def fit_oud_preset(train_notes: list[dict], base_config: dict, *, stage1_steps: int = 320, stage2_steps: int = 200):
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

    p1, _ = run_stage(params, stage1_steps, lr=0.035, beta_reg=0.10, nuisance_reg=0.04, label="oud-stage1")
    # Stage 2 tightens per-note nuisances so shared instrument physics carry the dry timbre.
    p2, best_loss = run_stage(p1, stage2_steps, lr=0.018, beta_reg=0.45, nuisance_reg=0.22, label="oud-stage2")
    fitted_cfg = export_config(p2, meta, base_config)
    return fitted_cfg, p2, meta, best_loss


def export_config(p: dict, meta: dict, base_config: dict) -> dict:
    """Export fitted JAX physical parameters into a clean runtime `oud` config dict."""
    q = decode_physical(p, meta)
    c = copy.deepcopy(base_config)
    rates = np.asarray(q["rates"], dtype=np.float64)
    decay_t60 = np.clip(np.log(1000.0) / rates, 0.025, 6.0)
    c["strings"]["decay_hz"] = [round(float(v), 1) for v in KNOTS]
    c["strings"]["decay_t60"] = [[round(float(v), 4) for v in row] for row in decay_t60]
    c["strings"]["t60"] = [round(float(row[0]), 4) for row in decay_t60]
    c["strings"]["dispersion_stages"] = [[round(float(v), 5) for v in row] for row in np.asarray(q["stages"])]
    c["strings"]["polarization_cents"] = [round(float(v), 3) for v in np.asarray(q["course_cents"])]
    c["strings"]["polarization_rate"] = [round(float(v), 4) for v in np.asarray(q["course_rate"])]
    c["strings"]["stopped_rate_add"] = round(float(q["stopped_rate_add"]), 4)

    c["excitation"]["position"] = round(float(q["position"]), 4)
    c["excitation"]["pluck_comb"] = round(float(q["pluck_comb"]), 4)
    c["excitation"]["pick_ms"] = round(float(q["pick_ms"]), 4)
    c["excitation"]["lowpass_hz"] = round(float(q["lowpass_hz"]), 1)
    c["excitation"]["string_corner"] = [round(float(v), 4) for v in np.asarray(q["string_corner"])]
    c["excitation"]["stopped_corner_scale"] = round(float(q["stopped_corner_scale"]), 4)
    c["excitation"]["course_delay_ms"] = round(float(q["course_delay_ms"]), 3)
    c["excitation"]["tap_hz"] = round(float(q["tap_hz"]), 1)
    c["excitation"]["tap_t60"] = round(float(q["tap_t60"]), 5)
    c["excitation"]["tap_gain"] = round(float(q["tap_gain"]), 5)
    c["excitation"]["snap_hz"] = round(float(q["snap_hz"]), 1)
    c["excitation"]["snap_t60"] = round(float(q["snap_t60"]), 5)
    c["excitation"]["snap_gain"] = round(float(q["snap_gain"]), 5)

    order = np.argsort(np.asarray(q["mode_hz"]))
    c["body"]["frequency_hz"] = [round(float(v), 1) for v in np.asarray(q["mode_hz"])[order]]
    c["body"]["t60_seconds"] = [round(float(v), 5) for v in np.asarray(q["mode_t60"])[order]]
    c["body"]["weights"] = [round(float(v), 5) for v in np.asarray(q["mode_w"])[order]]
    c["bridge"]["direct"] = round(float(q["direct"]), 5)

    # Calibrate output_gain so a mf open G3 (vel 90) sits comfortably around -14 dBFS RMS / ~0.35 peak.
    test_ev = oud.note(0.01, 0.7, c["strings"]["open_midi"][1], 90, 2, 1)
    probe = oud.render(test_ev, 0.8, 1, c)[0]
    pk = float(np.max(np.abs(probe)) + 1e-12)
    c["engine"]["output_gain"] = round(float(c["engine"]["output_gain"] * (0.38 / pk)), 4)
    return c


def write_preset_toml(config: dict, out_path: Path, header: str, *, inherits: str | None = None):
    """Serialize a validated oud config dict to clean TOML."""
    lines = [f"# {header}"]
    if inherits:
        lines.append(f'inherits = "{inherits}"')
    lines.append("")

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

    for table in ("engine", "strings", "excitation", "body", "bridge"):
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
# Held-out acoustic evaluation, Numba runtime parity, diagnostic PNG & etude
# ---------------------------------------------------------------------------

def third_oct_spectrum_db(x: np.ndarray, sr: int = SR, floor_db: float = -45.0) -> np.ndarray:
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


def active_third_oct_mask(real_db: np.ndarray, f0: float, *, max_hz: float = 8500.0, rel_thresh_db: float = -35.0) -> np.ndarray:
    """Active 1/3-octave bands at/above the note's fundamental and within `rel_thresh_db` of peak."""
    peak_db = float(np.max(real_db))
    mask = (THIRD_OCT_CENTERS >= 0.85 * f0) & (THIRD_OCT_CENTERS <= max_hz) & (real_db >= peak_db + rel_thresh_db)
    if not np.any(mask):
        mask = (THIRD_OCT_CENTERS >= 0.85 * f0) & (THIRD_OCT_CENTERS <= max_hz)
    return mask


def attack_sustain_db(x: np.ndarray, sr: int = SR) -> float:
    a0, a1 = round(0.005 * sr), min(len(x), round(0.045 * sr))
    s0, s1 = round(0.085 * sr), min(len(x), round(0.280 * sr))
    if s1 <= s0 + 200 or a1 <= a0 + 200:
        return 0.0
    ea = math.sqrt(float(np.mean(x[a0:a1] ** 2)) + 1e-14)
    es = math.sqrt(float(np.mean(x[s0:s1] ** 2)) + 1e-14)
    return float(20.0 * math.log10((ea + 1e-9) / (es + 1e-9)))


def schroeder_t20_t30(x: np.ndarray, sr: int = SR) -> tuple[float, float]:
    """Noise-floor-aware T20 and T30 decay times (extrapolated to T60 in seconds)."""
    y = np.asarray(x[round(0.015 * sr) :], dtype=np.float64)
    if len(y) < round(0.20 * sr):
        return 0.0, 0.0
    # Estimate late noise floor from quietest 15% of 20 ms blocks (Lundeby-inspired).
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
            # Fallback to linear slope over middle 60% of available clip.
            i0, i1 = int(0.08 * len(t)), int(0.80 * len(t))
            sl, _ = np.polyfit(t[i0:i1], sch_db[i0:i1], 1)
        else:
            sl, _ = np.polyfit(t[m], sch_db[m], 1)
        return float(min(8.0, max(0.05, -60.0 / min(sl, -3.0))))

    return fit_span(-3.0, -23.0), fit_span(-3.0, -33.0)


def measure_pitch_cents(y: np.ndarray, expected_midi: float, sr: int = SR) -> float:
    """Energy-weighted pitch error in cents across harmonics 1..4 on the steady portion."""
    st = y[round(0.04 * sr) : min(len(y), round(0.45 * sr))]
    if len(st) < 4096:
        st = y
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


def render_numba_isolated(note_item: dict, config: dict, samples: int, *, velocity: int = 96) -> np.ndarray:
    """Render one isolated note through the actual 48 kHz Numba `oud.render()` runtime."""
    dur_s = samples / SR
    ev = oud.note(0.005, dur_s + 1.0, note_item["midi"], velocity, note_item["course"] + 1, 1, let_ring=True)
    y = oud.render(ev, dur_s, owners=1, config=config)[0][:samples]
    valid = note_item["valid_samples"]
    out = y.copy()
    fade = min(480, valid // 5)
    if fade > 8 and valid <= len(out):
        out[valid - fade : valid] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade)))
        out[valid:] = 0.0
    return out


def verify_jax_numba_parity(notes: list[dict], p: dict, meta: dict, fitted_cfg: dict) -> dict:
    """Verify 48 kHz Numba runtime parity against the differentiable JAX twin."""
    # Disable random pluck-position jitter & bridge cross-coupling for exact single-note parity check.
    cfg_det = copy.deepcopy(fitted_cfg)
    cfg_det["excitation"]["jitter"] = 0.0
    cfg_det["bridge"]["coupling"] = 0.0
    samples = len(notes[0]["audio"])
    jax_audio = np.asarray(render_jax_batch(p, meta, notes, samples, use_nuisances=False, exact_comb_interp=True))
    rmses, corrs = [], []
    for i, item in enumerate(notes):
        nb = render_numba_isolated(item, cfg_det, samples, velocity=96)
        v = item["valid_samples"]
        jx = jax_audio[i, :v].copy()
        fade = min(480, v // 5)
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
    return dict(
        mean_third_oct_rmse_db=round(float(np.mean(rmses)), 3),
        max_third_oct_rmse_db=round(float(np.max(rmses)), 3),
        mean_waveform_corr=round(float(np.mean(corrs)), 4),
    )


def evaluate_heldout_and_export(
    held_notes: list[dict],
    prior_cfg: dict,
    fitted_cfg: dict,
    parity_report: dict,
    auditions_dir: Path,
    *,
    target_lufs: float = -23.0,
    preset_label: str = "oud/default",
) -> dict:
    """Evaluate held-out Real vs Model at -23 LUFS, write WAVs, 4-panel PNG, and metrics.json."""
    auditions_dir.mkdir(parents=True, exist_ok=True)
    meter = pyloudnorm.Meter(SR)
    samples = len(held_notes[0]["audio"])
    per_note = []
    real_clips, model_clips, prior_clips = [], [], []

    for item in held_notes:
        v = item["valid_samples"]
        r_sig = item["audio"][:v].copy()
        m_sig = render_numba_isolated(item, fitted_cfg, samples, velocity=96)[:v]
        b_sig = render_numba_isolated(item, prior_cfg, samples, velocity=96)[:v]

        r_m = match_lufs(r_sig, target_lufs, SR)
        m_m = match_lufs(m_sig, target_lufs, SR)
        b_m = match_lufs(b_sig, target_lufs, SR)
        # Keep peak headroom < 0.92 with identical shared gain across the pair.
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
                source=item["source"],
                file=item["file"],
                midi=item["midi"],
                course=item["course"] + 1,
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

    # Quarter-tone accuracy audit via `render_oud.schedule` (MIDI pitchwheel & maqam.py).
    from soundbench.scripts.render_oud import schedule as schedule_oud

    qt_checks = []
    for label, midi_note, wheel, opts, exp_midi in [
        ("bayati_E_half_flat_pw", 64, -2048, {}, 63.5),
        ("rast_B_half_flat_pw", 59, -2048, {}, 58.5),
        ("hijaz_F_half_sharp_pw", 53, 2048, {}, 53.5),
        ("bayati_E_half_flat_maqam", 64, 0, {"maqam": "bayati", "tonic": "D"}, 63.5),
    ]:
        probe_midi = mido.MidiFile(ticks_per_beat=480)
        tr = mido.MidiTrack([
            mido.MetaMessage("track_name", name="oud", time=0),
            mido.MetaMessage("set_tempo", tempo=500000, time=0),
            mido.Message("pitchwheel", channel=0, pitch=wheel, time=0),
            mido.Message("note_on", channel=0, note=midi_note, velocity=88, time=0),
            mido.Message("note_off", channel=0, note=midi_note, velocity=0, time=720),
        ])
        probe_midi.tracks.append(tr)
        ev, sec, _ = schedule_oud(probe_midi, {"oud_model": opts}, [0], fitted_cfg)
        sig = oud.render(ev, sec, 1, fitted_cfg)[0]
        qt_checks.append(dict(name=label, expected_midi=round(exp_midi, 3), err_cents=round(measure_pitch_cents(sig, exp_midi), 2)))

    # Select up to 6 diverse held-out notes across LOW, MID, HIGH registers for A/B audition WAVs.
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

    # Interleaved real -> model held-out audition WAV
    ab_pieces = []
    for i in pick_idx:
        ab_pieces.extend([real_clips[i], gap, model_clips[i], pair_gap])
    ab_wav = match_lufs(np.concatenate(ab_pieces), target_lufs, SR)
    if float(np.max(np.abs(ab_wav))) > 0.92:
        ab_wav *= 0.92 / float(np.max(np.abs(ab_wav)))

    sf.write(auditions_dir / "real.wav", real_cat.astype(np.float32), SR, subtype="FLOAT")
    sf.write(auditions_dir / "model.wav", model_cat.astype(np.float32), SR, subtype="FLOAT")
    sf.write(auditions_dir / "real-vs-model-heldout.wav", ab_wav.astype(np.float32), SR, subtype="FLOAT")

    # Corpus-averaged 1/3-octave spectral balance (100 Hz..8 kHz) and Soundbench ERB hearing balance.
    r_mean_spec = np.mean([third_oct_spectrum_db(x) for x in real_clips], axis=0)
    m_mean_spec = np.mean([third_oct_spectrum_db(x) for x in model_clips], axis=0)
    b_mean_spec = np.mean([third_oct_spectrum_db(x) for x in prior_clips], axis=0)
    cm = (THIRD_OCT_CENTERS >= 100.0) & (THIRD_OCT_CENTERS <= 8500.0)
    corpus_rmse_model = float(np.sqrt(np.mean((r_mean_spec[cm] - m_mean_spec[cm]) ** 2)))
    corpus_rmse_prior = float(np.sqrt(np.mean((r_mean_spec[cm] - b_mean_spec[cm]) ** 2)))

    real_blocks = [hearing.blocks(x, 0.0)[:3] for x in real_clips]
    model_blocks = [hearing.blocks(x, 0.0)[:3] for x in model_clips]
    prior_blocks = [hearing.blocks(x, 0.0)[:3] for x in prior_clips]
    hearing_bal_model = float(hearing.balance(model_blocks, real_blocks))
    hearing_bal_prior = float(hearing.balance(prior_blocks, real_blocks))

    # Print per-note held-out breakdown to stdout for rapid inspection.
    print("Per-note held-out breakdown:", flush=True)
    for r in per_note:
        print(
            f"  {r['source']:6s} MIDI {r['midi']:5.1f} c{r['course']}: "
            f"1/3-oct={r['third_oct_rmse_db']:4.2f} dB (prior {r['prior_third_oct_rmse_db']:4.2f}, {r['active_bands']} bands) | "
            f"A/S real={r['attack_sustain_real_db']:+5.1f} model={r['attack_sustain_model_db']:+5.1f} (err {r['attack_sustain_err_db']:4.1f} dB) | "
            f"T20 {r['t20_real_s']:.2f}/{r['t20_model_s']:.2f}s | pitch {r['pitch_err_cents']:+.1f}c",
            flush=True,
        )

    # 4-panel diagnostic figure (visually inspected via read_file before completion).
    mid_idx = pick_idx[len(pick_idx) // 2]
    _plot_diagnostic_png(
        real_clips,
        prior_clips,
        model_clips,
        held_notes,
        per_note,
        qt_checks,
        fitted_cfg,
        mid_idx,
        auditions_dir / "diagnostic.png",
        corpus_rmse_model=corpus_rmse_model,
        hearing_bal_model=hearing_bal_model,
        preset_label=preset_label,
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
        mean_fullband_third_oct_rmse_db=round(float(np.mean([r["fullband_third_oct_rmse_db"] for r in per_note])), 3),
        mean_attack_sustain_err_db=round(float(np.mean([r["attack_sustain_err_db"] for r in per_note])), 3),
        mean_attack_sustain_real_db=round(float(np.mean([r["attack_sustain_real_db"] for r in per_note])), 2),
        mean_attack_sustain_model_db=round(float(np.mean([r["attack_sustain_model_db"] for r in per_note])), 2),
        mean_t20_real_s=round(float(np.mean([r["t20_real_s"] for r in per_note])), 3),
        mean_t20_model_s=round(float(np.mean([r["t20_model_s"] for r in per_note])), 3),
        mean_t30_real_s=round(float(np.mean([r["t30_real_s"] for r in per_note])), 3),
        mean_t30_model_s=round(float(np.mean([r["t30_model_s"] for r in per_note])), 3),
        max_pitch_err_cents=round(float(np.max([abs(r["pitch_err_cents"]) for r in per_note])), 2),
        max_quarter_tone_err_cents=round(float(np.max([abs(q["err_cents"]) for q in qt_checks])), 2),
        quarter_tone_checks=qt_checks,
        lufs_audit=dict(
            target_lufs=target_lufs,
            real_lufs=round(real_lufs, 2),
            model_lufs=round(model_lufs, 2),
            delta_lu=round(abs(real_lufs - model_lufs), 3),
        ),
        jax_numba_parity=parity_report,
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
    preset_label: str = "oud/default",
):
    """4-panel held-out diagnostic figure: spectrograms, 1/3-oct spectrum, decay+onset, modal body+summary."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.5))

    # Panel 1 (top-left): Real vs Fitted Model A-weighted spectrograms (stacked side-by-side in time).
    ax = axes[0, 0]
    r_rep, m_rep = real_clips[rep_idx], model_clips[rep_idx]
    gap = np.zeros(round(0.06 * SR))
    combo = np.concatenate([r_rep, gap, m_rep])
    nfft, hop = 2048, 256
    frames = np.lib.stride_tricks.sliding_window_view(combo, nfft)[::hop] * np.hanning(nfft)
    ff = np.fft.rfftfreq(nfft, 1.0 / SR)
    spec_db = 20.0 * np.log10(np.abs(np.fft.rfft(frames, axis=1)) + 1e-9) + _a_weight_db(ff)
    spec_db -= np.max(spec_db)
    t_split = (len(r_rep) + len(gap) / 2) / SR
    ax.imshow(spec_db.T, origin="lower", aspect="auto", vmin=-70, vmax=0, cmap="magma",
              extent=[0.0, len(combo) / SR, 0.0, SR / 2.0])
    ax.axvline(t_split, color="#ffffff", ls="--", lw=1.2)
    ax.set_ylim(0, 7500)
    ax.set_xlabel("Time (s)  [Left: Real held-out | Right: Fitted Model]")
    ax.set_ylabel("Frequency (Hz, A-weighted)")
    item = held_notes[rep_idx]
    ax.set_title(f"1. Held-Out Spectrogram (MIDI {item['midi']:.1f}, {item['source']}, RMSE={per_note[rep_idx]['third_oct_rmse_db']:.2f} dB)")

    # Panel 2 (top-right): Mean held-out 1/3-octave spectral envelope (Real vs Prior vs Fitted).
    ax = axes[0, 1]
    r_mean = np.mean([third_oct_spectrum_db(x) for x in real_clips], axis=0)
    b_mean = np.mean([third_oct_spectrum_db(x) for x in prior_clips], axis=0)
    m_mean = np.mean([third_oct_spectrum_db(x) for x in model_clips], axis=0)
    rmse_b = float(np.mean([r["prior_third_oct_rmse_db"] for r in per_note]))
    rmse_m = float(np.mean([r["third_oct_rmse_db"] for r in per_note]))
    ax.semilogx(THIRD_OCT_CENTERS, r_mean, color="#111111", lw=2.3, label="Real held-out (mean)")
    ax.semilogx(THIRD_OCT_CENTERS, b_mean, color="#d95f02", lw=1.5, ls="--", label=f"Initial prior (RMSE {rmse_b:.2f} dB)")
    ax.semilogx(THIRD_OCT_CENTERS, m_mean, color="#1b9e77", lw=2.2, label=f"Fitted oud (RMSE {rmse_m:.2f} dB)")
    ax.fill_between(THIRD_OCT_CENTERS, r_mean, m_mean, color="#1b9e77", alpha=0.14)
    ax.set_xlim(75, 11000)
    ax.set_ylim(-52, 2)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("1/3-octave relative level (dB)")
    ax.set_title("2. Held-Out 1/3-Octave Spectrum Match (-23 LUFS)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.28)

    # Panel 3 (bottom-left): Decay envelope (Real vs Model) + 25 ms onset transient inset.
    ax = axes[1, 0]
    win = round(0.015 * SR)
    hop_e = round(0.004 * SR)
    for sig, lbl, col in ((r_rep, "Real held-out", "#111111"), (m_rep, "Fitted oud", "#1b9e77")):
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
    # Onset waveform inset (first 25 ms)
    ins = ax.inset_axes([0.48, 0.14, 0.48, 0.36])
    n_in = min(len(r_rep), len(m_rep), round(0.025 * SR))
    t_in = np.arange(n_in) / SR * 1000.0
    ins.plot(t_in, r_rep[:n_in] / (np.max(np.abs(r_rep[:n_in])) + 1e-9), color="#111111", lw=0.8, alpha=0.8)
    ins.plot(t_in, m_rep[:n_in] / (np.max(np.abs(m_rep[:n_in])) + 1e-9), color="#1b9e77", lw=0.8, alpha=0.85)
    ins.set_title("First 25 ms risha onset", fontsize=7.5)
    ins.set_yticks([])
    ins.tick_params(labelsize=7)

    # Panel 4 (bottom-right): Fitted Pear-Bowl & Spruce Rosette body response + held-out register metrics.
    ax = axes[1, 1]
    f_grid = np.geomspace(50.0, 10000.0, 1200)
    z_g = np.exp(-2j * np.pi * f_grid / SR)
    b_cfg = fitted_cfg["body"]
    H = np.full(len(f_grid), float(fitted_cfg["bridge"]["direct"]), dtype=np.complex128)
    for hz, t60, w in zip(b_cfg["frequency_hz"], b_cfg["t60_seconds"], b_cfg["weights"]):
        r = math.exp(-math.log(1000.0) / (SR * t60))
        ang = 2.0 * math.pi * hz / SR
        b0 = (1.0 - r) * abs(1.0 - r * np.exp(-2j * ang))
        H += w * b0 / (1.0 - 2.0 * r * math.cos(ang) * z_g + (r * r) * (z_g * z_g))
    H_db = 20.0 * np.log10(np.abs(H) + 1e-9)
    H_db -= np.max(H_db)
    ax.semilogx(f_grid, H_db, color="#3b528b", lw=2.0, label="Fitted bowl+rosette |H(f)|")
    a0_hz = b_cfg["frequency_hz"][0]
    t1_hz = b_cfg["frequency_hz"][2] if len(b_cfg["frequency_hz"]) > 2 else b_cfg["frequency_hz"][1]
    ax.axvline(a0_hz, color="#e7298a", ls=":", lw=1.4, label=f"A0 Helmholtz ({a0_hz:.0f} Hz)")
    ax.axvline(t1_hz, color="#d95f02", ls=":", lw=1.4, label=f"T(1,1) Spruce top ({t1_hz:.0f} Hz)")
    qt_max = max(abs(q["err_cents"]) for q in qt_checks)
    summary = (
        f"Held-out notes: {len(per_note)}\n"
        f"Active 1/3-oct RMSE: {rmse_m:.2f} dB\n"
        f"Corpus 1/3-oct RMSE: {corpus_rmse_model:.2f} dB\n"
        f"ERB hearing balance: {hearing_bal_model:.1f}%\n"
        f"Mean A/S err: {np.mean([r['attack_sustain_err_db'] for r in per_note]):.2f} dB\n"
        f"Quarter-tone max err: {qt_max:.1f} c"
    )
    ax.text(0.03, 0.06, summary, transform=ax.transAxes, fontsize=8.2, family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7f7f7", edgecolor="#cccccc"))
    ax.set_xlim(50, 10000)
    ax.set_ylim(-42, 3)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Body response (dB re peak)")
    ax.set_title("4. Fitted Pear-Bowl + Rosette Modal Body & Summary")
    ax.legend(loc="upper right", fontsize=8.0)
    ax.grid(alpha=0.28)

    fig.suptitle(f"Soundbench Arabic Oud ({preset_label}) — Colab T4 Differentiable Fit Held-Out Diagnostics", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=125)
    plt.close(fig)


def render_cairo_taqsim_etude(fitted_cfg: dict, out_wav: Path):
    """Render a 14-second Cairo oud taqsim (Maqam Bayati on D -> Maqam Rast on C) showcasing technique."""
    from soundbench.scripts.render_oud import schedule

    midi = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    midi.tracks.append(tr)
    tr.append(mido.MetaMessage("track_name", name="oud"))
    tr.append(mido.MetaMessage("set_tempo", tempo=500000))  # 120 BPM (1 beat = 0.5 s)

    events_raw = []  # (time_s, prio, mido.Message)

    def add_cc(t_s, cc, val):
        events_raw.append((t_s, 1, mido.Message("control_change", channel=0, control=cc, value=val)))

    def add_pw(t_s, pitch_val):
        events_raw.append((t_s, 1, mido.Message("pitchwheel", channel=0, pitch=int(pitch_val))))

    def add_note(t_s, dur_s, pitch, vel):
        events_raw.append((t_s, 2, mido.Message("note_on", channel=0, note=int(pitch), velocity=int(vel))))
        events_raw.append((t_s + dur_s, 0, mido.Message("note_off", channel=0, note=int(pitch), velocity=0)))

    # Section 1 (0.0–6.8 s): Maqam Bayati on D (D3=50, E-half-flat=52@-2048, F3=53, G3=55, A3=57, Bb3=58, C4=60, D4=62)
    add_cc(0.0, 64, 127)  # gentle open-course ring on initial call
    add_note(0.05, 0.90, 50, 88)       # open D3 tonic call
    add_cc(0.95, 64, 0)
    add_pw(1.00, -2048)                # E-half-flat (-50c) via LilyPond pitchwheel!
    add_cc(1.00, 24, 3)                # zahfa grace slide into E-half-flat
    add_note(1.02, 0.55, 52, 80)
    add_cc(1.60, 24, 0)
    add_pw(1.60, 0)
    add_cc(1.60, 25, 0); add_note(1.62, 0.24, 53, 86)  # F3 down
    add_cc(1.88, 25, 127); add_note(1.90, 0.24, 55, 92)  # G3 up
    add_cc(2.16, 25, 0); add_note(2.18, 0.26, 57, 94)  # A3 down
    add_cc(2.46, 25, 127); add_note(2.48, 0.26, 55, 84)  # G3 up
    add_cc(2.76, 25, 0); add_note(2.78, 0.28, 53, 82)  # F3 down
    add_pw(3.08, -2048); add_cc(3.08, 25, 127); add_note(3.10, 0.42, 52, 78)  # E-half-flat
    add_pw(3.55, 0); add_cc(3.55, 25, 0); add_note(3.56, 0.65, 50, 92)       # D3 settle

    # Passionate rash tremolo on G3 -> A3 with mid-note fretless pitchwheel slide
    add_cc(4.25, 20, 62)   # ~12.3 strokes/s
    add_cc(4.25, 21, 110)  # natural human feel
    add_cc(4.25, 22, 38)   # micro downstroke accent
    add_cc(4.25, 23, 64)   # rash tremolo ON
    add_note(4.28, 1.15, 55, 86)
    add_pw(4.75, 0); add_pw(5.05, 8191)  # slide smoothly +200c G3 -> A3 during rash!
    add_cc(5.48, 23, 0)    # rash OFF
    add_pw(5.48, 0)
    # Crisp katm muted rhythmic figure + bass qarar C2 answer
    add_cc(5.55, 23, 127); add_note(5.56, 0.18, 58, 92)  # Bb3 katm
    add_cc(5.78, 23, 0); add_note(5.80, 0.24, 57, 88)    # A3
    add_note(6.08, 0.24, 55, 84)                         # G3
    add_note(6.35, 0.24, 53, 82)                         # F3
    add_pw(6.62, -2048); add_note(6.64, 0.30, 52, 78)    # E-half-flat

    # Section 2 (7.0–13.5 s): Pivot to Maqam Rast on C (C2/C3/C4, D, E-half-flat, F, G, A, B-half-flat, C)
    add_pw(6.98, 0)
    add_cc(6.98, 64, 127)
    add_note(7.00, 0.85, 36, 98)   # deep single bass C2 qarar!
    add_note(7.06, 0.78, 48, 86)   # C3 octave reinforcement
    add_cc(7.85, 64, 0)
    # Ascending Rast scalar flourish with quarter-tone E-half-flat & B-half-flat
    add_note(7.90, 0.22, 50, 84)                          # D3
    add_pw(8.14, -2048); add_note(8.16, 0.26, 52, 86)     # E-half-flat (-50c)
    add_pw(8.44, 0); add_note(8.46, 0.22, 53, 88)         # F3
    add_note(8.70, 0.26, 55, 92)                          # G3
    add_note(8.98, 0.24, 57, 94)                          # A3
    add_pw(9.24, -2048); add_note(9.26, 0.32, 59, 92)     # B-half-flat (-50c)
    add_pw(9.60, 0)
    # High C4 rash climax with expressive sigh
    add_cc(9.62, 23, 64); add_note(9.64, 1.05, 60, 94)    # C4 rash!
    add_cc(10.74, 23, 0)
    # Descending Cairo cadence to C3 + open C2 bass drone
    add_pw(10.76, -2048); add_cc(10.76, 25, 127); add_note(10.78, 0.26, 59, 84)  # B-half-flat
    add_pw(11.06, 0); add_cc(11.06, 25, 0); add_note(11.08, 0.24, 57, 84)        # A3
    add_cc(11.34, 25, 127); add_note(11.36, 0.26, 55, 86)                        # G3
    add_cc(11.64, 25, 0); add_note(11.66, 0.24, 53, 82)                          # F3
    add_pw(11.92, -2048); add_cc(11.92, 25, 127); add_note(11.94, 0.34, 52, 80)  # E-half-flat
    add_pw(12.30, 0); add_cc(12.30, 25, 0); add_note(12.32, 0.30, 50, 82)        # D3
    add_cc(12.64, 64, 127)
    add_note(12.66, 1.25, 48, 94)   # final C3
    add_note(12.70, 1.25, 36, 90)   # final C2 single bass
    add_cc(13.95, 64, 0)

    events_raw.sort(key=lambda r: (round(r[0] * 960), r[1]))
    last_tick = 0
    for t_s, _, msg in events_raw:
        tick = round(t_s * 960)
        tr.append(msg.copy(time=max(0, tick - last_tick)))
        last_tick = tick

    ev, seconds, _ = schedule(midi, {"oud_model": {"bend_range": 2.0}}, [0], fitted_cfg)
    audio = oud.render(ev, seconds, owners=1, config=fitted_cfg)[0]
    audio_norm = match_lufs(audio, -20.0, SR)
    pk = float(np.max(np.abs(audio_norm)) + 1e-12)
    if pk > 0.92:
        audio_norm *= 0.92 / pk
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_wav, audio_norm.astype(np.float32), SR, subtype="FLOAT")
    print(f"Rendered Cairo Bayati/Rast taqsim etude: {len(audio_norm)/SR:.2f}s -> {out_wav}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--presets-dir", type=Path, required=True)
    parser.add_argument("--auditions-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--stage1-steps", type=int, default=320)
    parser.add_argument("--stage2-steps", type=int, default=200)
    parser.add_argument("--skip-istanbul", action="store_true")
    args = parser.parse_args()

    print("JAX devices:", jax.devices(), flush=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fit primary Egyptian/Arabic Oud (`default.toml`).
    train_eg, held_eg, prior_eg = build_datasets(args.raw_dir, "default")
    src_counts_eg = {}
    for n in train_eg + held_eg:
        src_counts_eg[n["source"]] = src_counts_eg.get(n["source"], 0) + 1
    pitches_eg = [n["midi"] for n in train_eg + held_eg]
    print(
        f"Egyptian/Arabic Oud split: {len(train_eg)} train, {len(held_eg)} held-out "
        f"({100*len(held_eg)/(len(train_eg)+len(held_eg)):.1f}%), "
        f"MIDI {min(pitches_eg):.1f}..{max(pitches_eg):.1f}, sources={src_counts_eg}",
        flush=True,
    )
    fitted_eg, p_eg, meta_eg, loss_eg = fit_oud_preset(
        train_eg, prior_eg, stage1_steps=args.stage1_steps, stage2_steps=args.stage2_steps
    )
    write_preset_toml(
        fitted_eg,
        args.presets_dir / "default.toml",
        "Egyptian/Arabic fretless 6-course oud (C4-G3-D3-A2-F2-C2), fitted via differentiable JAX waveguide+modal optimization.",
    )
    (args.auditions_dir / "presets").mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.presets_dir / "default.toml", args.auditions_dir / "presets" / "default.toml")
    parity_eg = verify_jax_numba_parity(held_eg[:6], p_eg, meta_eg, fitted_eg)
    print("JAX vs Numba 48 kHz parity:", parity_eg, flush=True)

    metrics = evaluate_heldout_and_export(held_eg, prior_eg, fitted_eg, parity_eg, args.auditions_dir)
    metrics["train_count"] = len(train_eg)
    metrics["held_out_fraction"] = round(len(held_eg) / (len(train_eg) + len(held_eg)), 3)
    metrics["final_train_loss"] = round(float(loss_eg), 4)
    metrics["source_counts"] = src_counts_eg

    # 2. Fit secondary Istanbul/Turkish Oud (`istanbul.toml`) on Xavier Serra's CC-BY 4.0 solo oud.
    if not args.skip_istanbul and (args.raw_dir / "fs_115226_xserra_oud.mp3").exists():
        train_ist, held_ist, prior_ist = build_datasets(args.raw_dir, "istanbul")
        print(f"Istanbul Oud split: {len(train_ist)} train, {len(held_ist)} held-out ({100*len(held_ist)/(len(train_ist)+len(held_ist)):.1f}%)", flush=True)
        fitted_ist, p_ist, meta_ist, loss_ist = fit_oud_preset(
            train_ist, prior_ist, stage1_steps=max(220, args.stage1_steps - 60), stage2_steps=max(140, args.stage2_steps - 40)
        )
        write_preset_toml(
            fitted_ist,
            args.presets_dir / "istanbul.toml",
            "Istanbul/Turkish fretless 6-course oud (D4-A3-E3-B2-F#2-C#2), fitted to solo Istanbul oud recording.",
        )
        shutil.copy2(args.presets_dir / "istanbul.toml", args.auditions_dir / "presets" / "istanbul.toml")
        ist_eval_dir = args.work_dir / "istanbul_eval"
        parity_ist = verify_jax_numba_parity(held_ist[:6], p_ist, meta_ist, fitted_ist)
        ist_metrics = evaluate_heldout_and_export(held_ist, prior_ist, fitted_ist, parity_ist, ist_eval_dir, preset_label="oud/istanbul")
        if (ist_eval_dir / "diagnostic.png").exists():
            shutil.copy2(ist_eval_dir / "diagnostic.png", args.auditions_dir / "diagnostic_istanbul.png")
        metrics["istanbul"] = dict(
            train_count=len(train_ist),
            held_out_count=len(held_ist),
            mean_third_oct_rmse_db=ist_metrics["mean_third_oct_rmse_db"],
            prior_mean_third_oct_rmse_db=ist_metrics["prior_mean_third_oct_rmse_db"],
            corpus_mean_third_oct_rmse_db=ist_metrics["corpus_mean_third_oct_rmse_db"],
            hearing_balance_pct=ist_metrics["hearing_balance_pct"],
            mean_attack_sustain_err_db=ist_metrics["mean_attack_sustain_err_db"],
            jax_numba_parity=parity_ist,
        )

    (args.auditions_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    # 3. Render the 14s Bayati/Rast Cairo oud taqsim etude.
    render_cairo_taqsim_etude(fitted_eg, args.auditions_dir / "etude.wav")
    print("FINAL SUMMARY:", json.dumps({k: v for k, v in metrics.items() if k != "per_note"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
