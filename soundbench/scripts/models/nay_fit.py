"""Differentiable JAX twin, GPU global + gradient fitter, and held-out evaluator for `nay`.

Fits both `nay/default` (oblique-rim Arabic/Turkish nay) and `nay/kawala`
(deeper, rawer rim-blown open cylindrical folk kawala) to openly licensed
Freesound CC0/CC-BY recordings on Colab T4:
  1. `nay_scan_jax`: exact `jax.lax.scan` twin of `nay._nay_core` (<1e-10 RMS parity in f64).
  2. Stage 1: GPU-batched Sobol -> DE -> CMA-ES (`jax_fit.run_gpu_global_fit`) on the
     self-sustained jet-bore oscillator across training notes + full-compass probes.
  3. Stage 2: Optax Adam autodiff polish (`jax_fit.run_gradient_fit`) on the smooth
     rim edge-tone, warm lip-air, cane-node formants, and radiation filter stages
     using A-weighted multi-scale STFT + 1/3-octave + HNR losses.
  4. Per-note compass tuning and gain calibration on the 48 kHz Numba production renderer,
     loudness-matched (-23 LUFS) held-out evaluation, audition WAVs, Bayati/Saba etude,
     4-panel diagnostic PNG, and `metrics.json`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
from typing import Any

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyloudnorm
from scipy.signal import butter, lfilter, resample_poly, sosfilt, welch
import soundfile as sf
import tomli_w

from soundbench.scripts.models import maqam, nay
from soundbench.scripts.models.chamber_fit.features import envelope_db, note_features
from soundbench.scripts.models.note_random import wind_noise
from soundbench.scripts.paths import preset_path

SR = 48000
FLOOR = -62.0
THIRD_OCT_HZ = np.array([1000.0 * (2.0 ** (k / 3.0)) for k in range(-9, 11)], dtype=np.float64)  # 125 Hz .. 10 kHz

# Verified openly licensed Freesound recordings (CC0 1.0 / CC BY 3.0 / CC BY 4.0).
SOURCES: dict[str, list[dict[str, str]]] = {
    "default": [
        {
            "id": "194637",
            "user": "ajaysm",
            "title": "Scale of Huzzam Makam",
            "page_url": "https://freesound.org/people/ajaysm/sounds/194637/",
            "audio_url": "https://cdn.freesound.org/previews/194/194637_2385996-hq.mp3",
            "license": "CC BY 4.0",
            "sha256": "f02f3881ad47786dee4f5d9c368e0ae9de6ae3f60d341fd5a7ba02756153af51",
            "tag": "nay_ajaysm",
            "raw_stem": "ney_194637_ajaysm",
        },
        {
            "id": "115398",
            "user": "xserra",
            "title": "ney.wav (recorded in Istanbul)",
            "page_url": "https://freesound.org/people/xserra/sounds/115398/",
            "audio_url": "https://cdn.freesound.org/previews/115/115398_43-hq.mp3",
            "license": "CC BY 4.0",
            "sha256": "3b71c5f91d06bef14b36c7031d3b538604822b0a6a69efd5a77684cf19d6c127",
            "tag": "nay_xserra",
            "raw_stem": "ney_115398_xserra",
        },
        {
            "id": "440815",
            "user": "avnonsen",
            "title": "ney-1.wav",
            "page_url": "https://freesound.org/people/avnonsen/sounds/440815/",
            "audio_url": "https://cdn.freesound.org/previews/440/440815_9068944-hq.mp3",
            "license": "CC0 1.0",
            "sha256": "9219922752119de211155a94d49e65972af8b0d9509c12c567c0a715b5422d71",
            "tag": "nay_avnonsen",
            "raw_stem": "ney_440815_avnonsen",
        },
    ],
    "kawala": [
        {
            "id": "110332",
            "user": "Tomlija",
            "title": "Traditional Eastern instrument Kaval - improvisation played by Boris Todorovic",
            "page_url": "https://freesound.org/people/Tomlija/sounds/110332/",
            "audio_url": "https://cdn.freesound.org/previews/110/110332_1163166-hq.mp3",
            "license": "CC BY 3.0",
            "sha256": "10a1bc92ff2d523db42456bbe1d1030d0ea025d1e3bfefee67c334aa5e732cd6",
            "tag": "kaw_tomlija",
            "raw_stem": "kaval_110332_Tomlija",
        },
        {
            "id": "159153",
            "user": "cms4f",
            "title": "Kaval Play 15.wav",
            "page_url": "https://freesound.org/people/cms4f/sounds/159153/",
            "audio_url": "https://cdn.freesound.org/previews/159/159153_2018306-hq.mp3",
            "license": "CC0 1.0",
            "sha256": "7c5f5e5e7d0e66538464912d2efce7a7a9db2b101980a0b68c7e01eb5c451eb5",
            "tag": "kaw_cms153",
            "raw_stem": "kaval_159153_cms4f",
        },
        {
            "id": "159148",
            "user": "cms4f",
            "title": "Kaval Play 12.wav",
            "page_url": "https://freesound.org/people/cms4f/sounds/159148/",
            "audio_url": "https://cdn.freesound.org/previews/159/159148_2018306-hq.mp3",
            "license": "CC0 1.0",
            "sha256": "8f160bdaa3838f2cecd531b2a30a8bc79daf1a49e0ac28ee1a91e5a602f052b3",
            "tag": "kaw_cms148",
            "raw_stem": "kaval_159148_cms4f",
        },
        {
            "id": "159144",
            "user": "cms4f",
            "title": "Kaval Play 06.wav",
            "page_url": "https://freesound.org/people/cms4f/sounds/159144/",
            "audio_url": "https://cdn.freesound.org/previews/159/159144_2018306-hq.mp3",
            "license": "CC0 1.0",
            "sha256": "0eb14c0940cf9f1e2e2827e19b58a7ba80d5a909b5b76362b543cbbe038d597e",
            "tag": "kaw_cms144",
            "raw_stem": "kaval_159144_cms4f",
        },
    ],
}


# ---------------------------------------------------------------------------
# Exact JAX twin of `nay._nay_core`
# ---------------------------------------------------------------------------

def nay_scan_jax(
    delay,
    jet_delay,
    jet_smooth,
    speed,
    jet_turb,
    air_white,
    loss_pole,
    loss_gain,
    edge_hz,
    edge_scale,
    sr,
    jet_gain,
    jet_offset,
    jet_asym,
    bore_bleed,
    edge1_gain,
    edge2_gain,
    edge1_q,
    edge2_q,
    *,
    return_components: bool = False,
    unroll: int = 1,
):
    """Exact JAX `lax.scan` twin of `nay._nay_core` (matches to <1e-10 RMS in float64)."""
    import jax
    import jax.numpy as jnp
    from soundbench.scripts.models.jax_fit.dsp import read_pow2

    dtype = delay.dtype
    size = 2048
    mask = jnp.int32(size - 1)
    zero = jnp.asarray(0.0, dtype)
    one = jnp.asarray(1.0, dtype)
    two = jnp.asarray(2.0, dtype)
    dc_pole = jnp.asarray(0.995, dtype)
    eps_u = jnp.asarray(1e-6, dtype)
    min_fc = jnp.asarray(60.0, dtype)
    max_fc = jnp.asarray(0.42 * float(sr), dtype)
    pi_inv_sr = jnp.asarray(math.pi / float(sr), dtype)

    jg = jnp.asarray(jet_gain, dtype)
    joff = jnp.asarray(jet_offset, dtype)
    jasym = jnp.asarray(jet_asym, dtype)
    bleed_c = one - jnp.asarray(bore_bleed, dtype)
    e1g = jnp.asarray(edge1_gain, dtype)
    e2g = jnp.asarray(edge2_gain, dtype)
    k1 = one / jnp.asarray(edge1_q, dtype)
    k2 = one / jnp.asarray(edge2_q, dtype)
    bias = jnp.tanh(joff)

    def step(carry, inputs):
        bore, jet, ly1, dcx, dcy, deflect, ic1_1, ic2_1, ic1_2, ic2_2, i = carry
        d_i, jd_i, js_i, spd_i, jt_i, wn_i, gp_i, lg_i, ehz_i, esc_i = inputs
        pos = i & mask

        arriving = read_pow2(bore, pos, d_i, mask)
        r = lg_i * (one - gp_i) * arriving + gp_i * ly1
        bore_out = arriving - bleed_c * r

        dcy_n = r - dcx + dc_pole * dcy
        incoming = dcy_n

        u = jnp.maximum(spd_i, eps_u)
        deflect_n = deflect + js_i * (jg * incoming / jnp.sqrt(u) + jt_i - deflect)
        jet_n = jet.at[pos].set(deflect_n)
        eta = read_pow2(jet_n, pos, jd_i, mask)
        t_eta = jnp.tanh(eta)
        jet_flow = (jnp.tanh(eta + joff) - bias) + jasym * (t_eta * t_eta)
        bore_n = bore.at[pos].set(incoming - u * jet_flow)

        fc1 = jnp.clip(ehz_i, min_fc, max_fc)
        g1 = jnp.tan(pi_inv_sr * fc1)
        a1_1 = one / (one + g1 * (g1 + k1))
        a2_1 = g1 * a1_1
        a3_1 = g1 * a2_1
        v3_1 = wn_i - ic2_1
        v1_1 = a1_1 * ic1_1 + a2_1 * v3_1
        v2_1 = ic2_1 + a2_1 * ic1_1 + a3_1 * v3_1
        ic1_1_n = two * v1_1 - ic1_1
        ic2_1_n = two * v2_1 - ic2_1
        bp1 = k1 * v1_1

        fc2 = jnp.minimum(two * fc1, max_fc)
        g2 = jnp.tan(pi_inv_sr * fc2)
        a1_2 = one / (one + g2 * (g2 + k2))
        a2_2 = g2 * a1_2
        a3_2 = g2 * a2_2
        v3_2 = wn_i - ic2_2
        v1_2 = a1_2 * ic1_2 + a2_2 * v3_2
        v2_2 = ic2_2 + a2_2 * ic1_2 + a3_2 * v3_2
        ic1_2_n = two * v1_2 - ic1_2
        ic2_2_n = two * v2_2 - ic2_2
        bp2 = k2 * v1_2

        out_i = bore_out + esc_i * (e1g * bp1 + e2g * bp2)
        carry_n = (bore_n, jet_n, r, r, dcy_n, deflect_n, ic1_1_n, ic2_1_n, ic1_2_n, ic2_2_n, i + jnp.int32(1))
        if return_components:
            return carry_n, (bore_out, esc_i * bp1, esc_i * bp2)
        return carry_n, out_i

    zbuf = jnp.zeros(size, dtype=dtype)
    init = (zbuf, zbuf, zero, zero, zero, zero, zero, zero, zero, zero, jnp.int32(0))
    _, ys = jax.lax.scan(
        step, init,
        (delay, jet_delay, jet_smooth, speed, jet_turb, air_white, loss_pole, loss_gain, edge_hz, edge_scale),
        unroll=unroll,
    )
    return ys


def verify_numba_jax_parity(cfg: dict[str, Any]) -> dict[str, float]:
    """Verify Numba CPU vs JAX twin parity in float64 (<1e-10 RMS) and float32 spectrum (<0.25 dB)."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    rows = [dict(time=0.05, off=0.45, pitch=69, velocity=78)]
    p = nay.plan(rows, 0.55, cfg, bends=[dict(time=0.0, cents=-50.0)])
    n = len(p["breath"])
    bend_ratio = 2.0 ** (p["cents"] / 1200.0)
    note_hz = nay.glide(p["note_hz"] * bend_ratio, 0.005, SR)
    bore_hz = nay.glide(p["bore_hz"] * bend_ratio, 0.005, SR)
    jet_ratio = nay.glide(p["jet_ratio"], 0.005, SR)
    shading = p["shading"]

    loss_hz_eff = np.clip(float(cfg["loss_hz"]) * (1.0 - float(cfg["half_hole_lp_drop"]) * shading), 250.0, 20000.0)
    loss_pole = np.exp(-2.0 * np.pi * loss_hz_eff / SR)
    loss_gain = np.clip(float(cfg["loss_gain"]) * (1.0 - float(cfg["half_hole_damp"]) * shading), 0.50, 0.992)
    delay = np.clip(SR / bore_hz - nay._one_pole_phase_delay(loss_pole, note_hz, float(SR)) - nay._dc_phase_delay(0.995, note_hz, float(SR)), 4.0, 2040.0)
    speed = np.sqrt(np.maximum(p["breath"] * (1.0 + p["vib_cents"] / 360.0), 0.0))
    jet_delay = np.clip(jet_ratio * SR / note_hz, 2.0, 2040.0)
    jet_smooth = 1.0 - np.exp(-2.0 * np.pi * float(cfg["jet_lowpass"]) * note_hz / SR)

    raw_jt = wind_noise(rows, n, SR, cfg["seed"], 0, 1, normal=True)
    shaped_jt = sosfilt(butter(2, [280.0, 7200.0], btype="bandpass", fs=SR, output="sos"), raw_jt) / 0.538
    air_reg = np.clip((440.0 / note_hz) ** float(cfg["air_pitch_slope"]), 0.35, 2.5)
    hh_air = 1.0 + float(cfg["half_hole_air"]) * shading
    turb_gate = np.minimum(speed / 0.05, 1.0)
    jet_turb = float(cfg["jet_noise"]) * shaped_jt * turb_gate * hh_air * (1.0 + 1.8 * p["chiff"])
    air_white = wind_noise(rows, n, SR, cfg["seed"], 0, 8171, normal=True)
    edge_scale = speed * air_reg * hh_air * (1.0 + float(cfg["chiff_noise"]) * 12.0 * p["chiff"])

    args = (delay, jet_delay, jet_smooth, speed, jet_turb, air_white, loss_pole, loss_gain, note_hz, edge_scale)
    scalars = (
        float(SR), float(cfg["jet_gain"]), float(cfg["jet_offset"]), float(cfg["jet_asym"]),
        float(cfg["bore_bleed"]), float(cfg["edge1_gain"]), float(cfg["edge2_gain"]),
        float(cfg["edge1_q"]), float(cfg["edge2_q"]),
    )

    cpu = nay._nay_core(*args, *scalars)
    j64 = np.asarray(nay_scan_jax(*[jnp.asarray(a, jnp.float64) for a in args], *scalars))
    f64_rms_rel = float(np.sqrt(np.mean((j64 - cpu) ** 2)) / max(np.sqrt(np.mean(cpu ** 2)), 1e-12))

    j32 = np.asarray(nay_scan_jax(*[jnp.asarray(a, jnp.float32) for a in args], *scalars))
    seg_c, seg_j = cpu[SR // 5:int(0.42 * SR)], j32[SR // 5:int(0.42 * SR)]
    sc = 20.0 * np.log10(np.abs(np.fft.rfft(seg_c * np.hanning(len(seg_c)))) + 1e-9)
    sj = 20.0 * np.log10(np.abs(np.fft.rfft(seg_j * np.hanning(len(seg_j)))) + 1e-9)
    strong = sc > sc.max() - 40.0
    f32_spec_med_db = float(np.median(np.abs(sc[strong] - sj[strong])))
    return dict(f64_rms_rel_err=f64_rms_rel, f32_spec_median_db=f32_spec_med_db)


# ---------------------------------------------------------------------------
# Audio sourcing & octave-guarded note dataset extraction
# ---------------------------------------------------------------------------

def third_oct_db(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """Level-normalized 1/3-octave band levels (dB re total band power) from 125 Hz to 10 kHz."""
    nperseg = min(8192, len(x))
    f, p = welch(x, fs=sr, window="hann", nperseg=nperseg, noverlap=nperseg // 2)
    vals = []
    for fc in THIRD_OCT_HZ:
        lo, hi = fc / (2.0 ** (1.0 / 6.0)), fc * (2.0 ** (1.0 / 6.0))
        m = (f >= lo) & (f < hi)
        if not np.any(m):
            vals.append(-90.0)
        else:
            e = float(np.trapezoid(p[m], f[m])) if np.sum(m) > 1 else float(p[m][0] * sr / nperseg)
            vals.append(10.0 * math.log10(max(e, 1e-20)))
    arr = np.asarray(vals, dtype=np.float64)
    tot = 10.0 * math.log10(float(np.sum(10.0 ** (arr / 10.0))) + 1e-20)
    return arr - tot


def measure_acoustic_note(seg_y: np.ndarray, interior: np.ndarray, f0_guess: float, sr: int = SR) -> dict[str, Any] | None:
    """Exact pitch (octave-guarded against sub-octave bore halo) + harmonic/breath/attack features."""
    if len(interior) < 2048:
        return None
    nfft = 65536
    spec = np.abs(np.fft.rfft(interior * np.hanning(len(interior)), nfft))
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    df = freqs[1]

    def refine(f_init: float):
        cents = np.arange(-85.0, 85.5, 0.5)
        cands = f_init * (2.0 ** (cents / 1200.0))
        score = np.interp(cands[:, None] * np.arange(1, 6), freqs, spec).sum(axis=1)
        f_best = float(cands[int(np.argmax(score))])
        def pk(f_q: float) -> float:
            idx = int(round(f_q / df))
            w = max(3, int(0.035 * f_best / df))
            return float(spec[max(0, idx - w):min(len(spec), idx + w + 1)].max())
        pks = np.array([pk(h * f_best) for h in range(1, 17)], dtype=np.float64)
        return f_best, pks

    f1, p1 = refine(f0_guess)
    # Guard against pyin locking onto the weak sub-octave bore breath halo on overblown 2nd-register notes.
    if p1[0] < 0.25 * p1[1] and (p1[0] + p1[2]) < 0.25 * (p1[1] + p1[3]):
        f1, p1 = refine(2.0 * f1)

    f0 = f1
    count = min(16, int(10500.0 / f0))
    if count < 3:
        return None
    pks = p1[:count]
    band = (freqs >= 0.6 * f0) & (freqs <= min(6.5 * f0, 12000.0))
    floor_med = float(np.median(spec[band])) + 1e-15
    top_hnr = 20.0 * math.log10((float(pks[:min(6, count)].max()) + 1e-15) / floor_med)
    if top_hnr < 14.0:
        return None

    S = spec * spec
    harm_e = 0.0
    harm_mask = np.zeros(len(freqs), dtype=bool)
    for h in range(1, count + 1):
        fh = h * f0
        bw = max(3, int(0.038 * fh / df))
        ci = int(round(fh / df))
        lo, hi = max(0, ci - bw), min(len(S), ci + bw + 1)
        harm_e += float(S[lo:hi].sum())
        harm_mask[lo:hi] = True

    tot_e = float(S[(freqs >= 0.65 * f0) & (freqs <= 11000.0)].sum()) + 1e-20
    hnr_db = 10.0 * math.log10(harm_e / max(tot_e - harm_e, 1e-20))

    h_pow_db = 10.0 * math.log10(float(np.sum(pks * pks)) + 1e-30)
    h_db = np.maximum(20.0 * np.log10(pks + 1e-15) - h_pow_db, FLOOR)

    # Inter-harmonic valley using 30th percentile between harmonics (robust to vibrato sidebands).
    valleys = []
    for h in range(1, count):
        if 900.0 <= h * f0 <= 6000.0:
            lo, hi = int((h + 0.30) * f0 / df), int((h + 0.70) * f0 / df)
            if hi > lo + 2:
                valleys.append(20.0 * math.log10((float(pks[h - 1]) + 1e-15) / (float(np.percentile(spec[lo:hi], 30)) + 1e-15)))
    valley_db = float(np.mean(valleys)) if valleys else None

    h1_bw = max(3, int(0.038 * f0 / df))
    h1_ci = int(round(f0 / df))
    h1_e = float(S[max(0, h1_ci - h1_bw):h1_ci + h1_bw + 1].sum()) + 1e-20
    sub_m = (freqs >= max(100.0, 0.42 * f0)) & (freqs <= 0.62 * f0)
    sub_halo_db = 10.0 * math.log10(float(S[sub_m].sum()) / h1_e + 1e-12) if np.any(sub_m) else -60.0
    mid_m = (freqs >= 1500.0) & (freqs <= 4500.0) & (~harm_mask)
    mid_air_db = 10.0 * math.log10(float(S[mid_m].sum()) / h1_e + 1e-12)
    hi_m = (freqs >= 4500.0) & (freqs <= 9500.0) & (~harm_mask)
    hi_air_db = 10.0 * math.log10(float(S[hi_m].sum()) / h1_e + 1e-12)

    hop = 480
    nf = max(1, len(seg_y) // hop)
    env = np.array([np.sqrt(np.mean(seg_y[k * hop:(k + 1) * hop] ** 2)) for k in range(nf)])
    env_db = 20.0 * np.log10(env + 1e-12)
    steady_db = 20.0 * math.log10(np.sqrt(np.mean(interior ** 2)) + 1e-12)
    reached = np.flatnonzero(env_db > steady_db - 3.0)
    atk_s = None
    if len(reached):
        r0 = int(reached[0])
        before = np.flatnonzero(env_db[:r0 + 1] < steady_db - 18.0)
        if len(before):
            atk_s = float(max(1, r0 - int(before[-1])) * hop / sr)

    midi_exact = 69.0 + 12.0 * math.log2(f0 / 440.0)
    return dict(
        f0=round(f0, 2),
        midi_exact=round(midi_exact, 3),
        pitch=int(round(midi_exact)),
        harmonics_db=[round(float(v), 2) for v in h_db],
        third_oct_db=[round(float(v), 2) for v in third_oct_db(interior, sr)],
        hnr_db=round(float(hnr_db), 2),
        valley_db=round(valley_db, 2) if valley_db is not None else None,
        sub_halo_db=round(float(sub_halo_db), 2),
        mid_air_db=round(float(mid_air_db), 2),
        hi_air_db=round(float(hi_air_db), 2),
        rms_db=round(float(steady_db), 2),
        attack_s=round(atk_s, 4) if atk_s is not None else None,
    )


def fetch_and_extract(preset_name: str, work_dir: Path) -> tuple[list[dict], list[dict], dict[str, str]]:
    """Fetch verified Freesound sources, segment steady notes, and create stratified train/held-out split."""
    raw_dir = work_dir / "raw"
    clip_dir = work_dir / f"clips_{preset_name}"
    raw_dir.mkdir(parents=True, exist_ok=True)
    clip_dir.mkdir(parents=True, exist_ok=True)
    sources = SOURCES[preset_name]
    sha_map: dict[str, str] = {}

    def _download(src: dict[str, str]) -> tuple[str, Path, str]:
        stem = src.get("raw_stem", f"{src['tag']}_{src['id']}_{src['user']}")
        mp3 = raw_dir / f"{stem}.mp3"
        if not mp3.exists() or mp3.stat().st_size < 10_000:
            subprocess.run(["curl", "-4", "-sSL", "--max-time", "120", "-o", str(mp3), src["audio_url"]], check=True)
        digest = hashlib.sha256(mp3.read_bytes()).hexdigest()
        if src["sha256"] and not digest.startswith(src["sha256"]):
            raise ValueError(f"SHA-256 mismatch for {mp3.name}: got {digest}, expected prefix {src['sha256']}")
        return src["id"], mp3, digest

    with ThreadPoolExecutor(4) as ex:
        fetched = list(ex.map(_download, sources))

    all_notes: list[dict[str, Any]] = []
    for src, (sid, mp3, digest) in zip(sources, fetched):
        sha_map[sid] = digest
        stem = src.get("raw_stem", f"{src['tag']}_{sid}_{src['user']}")
        wav = raw_dir / f"{stem}.wav"
        if not wav.exists():
            x, orig_sr = sf.read(mp3, always_2d=True)
            y = x.mean(axis=1)
            if orig_sr != SR:
                g = math.gcd(orig_sr, SR)
                y = resample_poly(y, SR // g, orig_sr // g)
            sf.write(wav, y.astype(np.float32), SR, subtype="FLOAT")
        else:
            x, orig_sr = sf.read(wav, always_2d=True)
            y = x.mean(axis=1)
            if orig_sr != SR:
                g = math.gcd(orig_sr, SR)
                y = resample_poly(y, SR // g, orig_sr // g)

        y24 = resample_poly(y, 1, 2)
        f0_tr, voiced, _ = librosa.pyin(y24, fmin=140.0, fmax=2200.0, sr=24000, frame_length=2048, hop_length=240)
        hop = 480
        nf = min(len(f0_tr), len(y) // hop)
        f0_tr = f0_tr[:nf]
        voiced = voiced[:nf] & np.isfinite(f0_tr)
        rms_db = np.array([20.0 * math.log10(np.sqrt(np.mean(y[k * hop:(k + 1) * hop] ** 2)) + 1e-12) for k in range(nf)])
        top_db = float(np.percentile(rms_db, 98))
        midi_f = np.where(voiced, 69.0 + 12.0 * np.log2(np.maximum(f0_tr, 1.0) / 440.0), np.nan)

        min_dur = 0.45 if src["tag"] == "nay_avnonsen" else 0.35
        i = 0
        count_src = 0
        while i < nf:
            if not voiced[i] or rms_db[i] < top_db - 26.0:
                i += 1
                continue
            j = i + 1
            vals = [midi_f[i]]
            while j < nf and voiced[j] and rms_db[j] > top_db - 28.0:
                if abs(midi_f[j] - np.median(vals[-8:])) > 0.42:
                    break
                vals.append(midi_f[j])
                j += 1
            dur = (j - i) * 0.01
            if dur >= min_dur:
                core = vals[4:-4] if len(vals) > 12 else vals[2:-2]
                if len(core) >= 8 and float(np.std(core)) * 100.0 < 28.0:
                    s0 = max(0, (i - 12) * hop)
                    s1 = min(len(y), (j + 12) * hop)
                    seg_y = y[s0:s1]
                    a_i = i + max(5, int(0.15 * (j - i)))
                    b_i = j - max(4, int(0.12 * (j - i)))
                    if b_i - a_i >= 18:
                        interior = y[a_i * hop:b_i * hop]
                        f0_g = 440.0 * (2.0 ** ((float(np.median(core)) - 69.0) / 12.0))
                        m = measure_acoustic_note(seg_y, interior, f0_g, SR)
                        min_hnr = 16.0 if src["tag"] == "nay_avnonsen" else 8.0
                        if m is not None and 48 <= m["pitch"] <= 91 and m["hnr_db"] >= min_hnr:
                            clip_name = f"{src['tag']}_{count_src:03d}_m{m['pitch']}_{int(round(m['f0']))}hz.wav"
                            sf.write(clip_dir / clip_name, seg_y.astype(np.float32), SR, subtype="FLOAT")
                            m.update(
                                source_id=sid, source_tag=src["tag"], clip=str(clip_dir / clip_name),
                                t0=round(i * 0.01, 2), t1=round(j * 0.01, 2), dur_s=round(dur, 2),
                                int_a_s=round((a_i * hop - s0) / SR, 3), int_b_s=round((b_i * hop - s0) / SR, 3),
                            )
                            all_notes.append(m)
                            count_src += 1
            i = j

    # Balance up to 2 cleanest (longest, highest HNR) takes per pitch, preferring primary recordings.
    by_pitch: dict[int, list[dict]] = {}
    for row in all_notes:
        by_pitch.setdefault(row["pitch"], []).append(row)

    primary_tags = {"nay_ajaysm", "nay_xserra", "kaw_tomlija"}
    curated: list[dict] = []
    for p in sorted(by_pitch):
        pool = [r for r in by_pitch[p] if r["source_tag"] in primary_tags] or by_pitch[p]
        best = sorted(pool, key=lambda r: min(r["dur_s"], 1.5) + 0.05 * r["hnr_db"], reverse=True)[:2]
        curated.extend(best)

    # Stratified split: hold out every 3rd unique pitch (>= 33% of unique pitches spanning all registers).
    uniq_pitches = sorted({r["pitch"] for r in curated})
    held_pitches = {p for idx, p in enumerate(uniq_pitches) if idx % 3 == 1}
    if len(held_pitches) < max(2, math.ceil(0.28 * len(uniq_pitches))):
        held_pitches.add(uniq_pitches[-2])

    train = [r for r in curated if r["pitch"] not in held_pitches]
    held = [r for r in curated if r["pitch"] in held_pitches]
    print(
        f"[{preset_name}] extracted {len(all_notes)} raw -> {len(curated)} curated notes across "
        f"{len(uniq_pitches)} unique pitches ({min(uniq_pitches)}..{max(uniq_pitches)}); "
        f"train={len(train)} ({len(uniq_pitches)-len(held_pitches)}p), held={len(held)} ({len(held_pitches)}p: {sorted(held_pitches)})",
        flush=True,
    )
    return train, held, sha_map


# ---------------------------------------------------------------------------
# Stage 1 (GPU Sobol/DE/CMA-ES) + Stage 2 (Optax Adam Autodiff Polish)
# ---------------------------------------------------------------------------

STAGE1_SPACE: list[tuple[str, float, float, bool]] = [
    ("jet_ratio", 0.30, 0.62, False),
    ("register_jet_ratio.1", 0.85, 1.18, False),
    ("register_jet_ratio.2", 0.80, 1.18, False),
    ("jet_gain", 0.35, 1.45, False),
    ("jet_offset", 0.08, 0.85, False),
    ("jet_asym", -0.18, 0.25, False),
    ("jet_lowpass", 1.8, 7.5, True),
    ("loss_hz", 900.0, 7500.0, True),
    ("loss_gain", 0.80, 0.975, False),
    ("bore_bleed", 0.0, 0.28, False),
    ("pressure.0", 0.03, 0.30, True),
    ("pressure.1", 0.45, 2.20, True),
    ("pressure_slope", -0.25, 1.15, False),
    ("register_pressure.1", 0.70, 1.45, False),
    ("register_pressure.2", 0.75, 1.65, False),
    ("jet_noise", 0.02, 0.26, True),
    ("edge1_gain", 0.002, 0.16, True),
    ("edge2_gain", 0.001, 0.12, True),
    ("breath_noise", 0.003, 0.14, True),
    ("air_hz", 1400.0, 4200.0, True),
    ("air_q", 0.60, 2.20, False),
    ("air_pitch_slope", 0.20, 1.15, False),
    ("formant1.0", 240.0, 950.0, True),
    ("formant1.1", -6.0, 10.0, False),
    ("formant2.0", 950.0, 3400.0, True),
    ("formant2.1", -8.0, 10.0, False),
    ("lowpass_hz", 3600.0, 11500.0, True),
]


def _encode_stage1(cfg: dict[str, Any]) -> np.ndarray:
    vals = []
    for name, lo, hi, is_log in STAGE1_SPACE:
        key, _, idx = name.partition(".")
        v = float(cfg[key][int(idx)] if idx else cfg[key])
        v = float(np.clip(v, lo, hi))
        vals.append(math.log(v) if is_log else v)
    return np.asarray(vals, dtype=np.float64)


def _decode_stage1(x: np.ndarray, base: dict[str, Any]) -> dict[str, Any]:
    cfg = copy.deepcopy(base)
    for (name, lo, hi, is_log), v in zip(STAGE1_SPACE, x):
        val = float(np.clip(math.exp(float(v)) if is_log else float(v), lo, hi))
        key, _, idx = name.partition(".")
        if idx:
            cfg[key][int(idx)] = val
        else:
            cfg[key] = val
    if cfg["pressure"][1] < cfg["pressure"][0] * 1.6:
        cfg["pressure"][1] = cfg["pressure"][0] * 1.6
    return cfg


def _bounds_stage1() -> np.ndarray:
    return np.array(
        [[math.log(lo), math.log(hi)] if is_log else [lo, hi] for _, lo, hi, is_log in STAGE1_SPACE],
        dtype=np.float64,
    )


def _bandpass_biquad_response_jax(z, hz, q, sr=48000.0):
    import jax.numpy as jnp
    dtype = jnp.asarray(hz).dtype
    w = jnp.asarray(2.0 * math.pi, dtype) * hz / jnp.asarray(sr, dtype)
    alpha = jnp.sin(w) / (jnp.asarray(2.0, dtype) * q)
    a0 = jnp.asarray(1.0, dtype) + alpha
    b0 = alpha / a0
    b2 = -b0
    a1 = jnp.asarray(-2.0, dtype) * jnp.cos(w) / a0
    a2 = (jnp.asarray(1.0, dtype) - alpha) / a0
    return (b0 + b2 * (z * z)) / (jnp.asarray(1.0, dtype) + a1 * z + a2 * (z * z))


def _butter2_hp_response_jax(z, fc, sr=48000.0):
    import jax.numpy as jnp
    dtype = jnp.asarray(fc).dtype
    k = jnp.tan(jnp.asarray(math.pi, dtype) * fc / jnp.asarray(sr, dtype))
    k2 = k * k
    sq2 = jnp.asarray(math.sqrt(2.0), dtype)
    a0 = jnp.asarray(1.0, dtype) + sq2 * k + k2
    a1 = jnp.asarray(2.0, dtype) * (k2 - jnp.asarray(1.0, dtype))
    a2 = jnp.asarray(1.0, dtype) - sq2 * k + k2
    num = jnp.asarray(1.0, dtype) - jnp.asarray(2.0, dtype) * z + z * z
    return num / (a0 + a1 * z + a2 * (z * z))


def _precompute_fit_tensors(train_notes: list[dict], base_cfg: dict[str, Any]):
    """Build fixed per-note tensors for training notes + full-compass dynamic probes."""
    import jax.numpy as jnp

    note_s = 0.68
    n = round(note_s * SR)
    t = np.arange(n, dtype=np.float32) / SR
    on_i = round(0.04 * SR)
    off_i = round(0.60 * SR)
    age = np.maximum(0.0, t - 0.04).astype(np.float32)
    rel_s = float(base_cfg["release_s"])
    fall = np.maximum(0.0, t - 0.60).astype(np.float32)
    active = ((t >= 0.04) & (t < 0.60 + rel_s)).astype(np.float32)
    rel_env = np.where(fall > 0.0, np.exp(-fall / (rel_s / 4.0)), 1.0).astype(np.float32) * active
    chiff_tau = max(float(base_cfg["chiff_ms"]) * 1e-3, 0.005)
    chiff_env = (np.exp(-age / chiff_tau) * active).astype(np.float32)
    atk_env = (1.0 - np.exp(-age / max(float(base_cfg["attack_s"]), 0.005))).astype(np.float32) * rel_env

    # Add 18 speaking probes across compass boundaries & register breaks (6 pitches x 3 dynamics: pp, mf, ff)
    low, high = base_cfg["compass"]
    r2, r3 = base_cfg["register_breaks"]
    probe_pitches = sorted({low, max(low, r2 - 1), r2, max(r2, r3 - 1), min(high, r3), high})
    probes = [dict(pitch=p, f0=440.0 * (2.0 ** ((p - 69.0) / 12.0)), vel=v, is_real=False)
              for p in probe_pitches for v in (32, 72, 112)]

    items = [dict(r, vel=78, is_real=True) for r in train_notes] + probes
    jt_sos = butter(2, [280.0, 7200.0], btype="bandpass", fs=SR, output="sos")

    f0s, bore_f0s, modes, vels, is_real = [], [], [], [], []
    j_noises, e_noises, a_noises = [], [], []
    tgt_h = np.full((len(items), 16), FLOOR, dtype=np.float32)
    tgt_h_mask = np.zeros((len(items), 16), dtype=np.float32)
    tgt_toct = np.full((len(items), len(THIRD_OCT_HZ)), -60.0, dtype=np.float32)
    tgt_hnr = np.zeros(len(items), dtype=np.float32)
    tgt_val = np.zeros(len(items), dtype=np.float32)
    tgt_val_ok = np.zeros(len(items), dtype=np.float32)
    tgt_sub = np.full(len(items), -35.0, dtype=np.float32)
    tgt_mid = np.full(len(items), -25.0, dtype=np.float32)
    tgt_hi = np.full(len(items), -35.0, dtype=np.float32)

    for idx, it in enumerate(items):
        p = int(it["pitch"])
        f0 = float(it["f0"])
        m, _ = nay.fingering(p, base_cfg)
        rows = [dict(time=0.04, off=0.60, pitch=p, velocity=it["vel"])]
        raw_jt = wind_noise(rows, n, SR, base_cfg["seed"] + idx, 0, 1, normal=True)
        shaped_jt = (sosfilt(jt_sos, raw_jt) / 0.538).astype(np.float32)
        ew = wind_noise(rows, n, SR, base_cfg["seed"] + idx, 0, 8171, normal=True).astype(np.float32)
        aw = wind_noise(rows, n, SR, base_cfg["seed"] + idx, 0, 8293, normal=True).astype(np.float32)
        f0s.append(f0)
        bore_f0s.append(f0 / m)
        modes.append(m - 1)  # 0, 1, 2
        vels.append(it["vel"] / 127.0)
        is_real.append(1.0 if it["is_real"] else 0.0)
        j_noises.append(shaped_jt)
        e_noises.append(ew)
        a_noises.append(aw)
        if it["is_real"]:
            hs = it["harmonics_db"][:16]
            tgt_h[idx, :len(hs)] = np.maximum(np.asarray(hs, np.float32), FLOOR)
            tgt_h_mask[idx, :len(hs)] = 1.0
            tgt_toct[idx] = np.asarray(it["third_oct_db"], np.float32)
            tgt_hnr[idx] = float(it["hnr_db"])
            if it.get("valley_db") is not None:
                tgt_val[idx] = float(it["valley_db"])
                tgt_val_ok[idx] = 1.0
            tgt_sub[idx] = float(it["sub_halo_db"])
            tgt_mid[idx] = float(it["mid_air_db"])
            tgt_hi[idx] = float(it["hi_air_db"])

    return dict(
        n=n, on_i=on_i, off_i=off_i, n_real=len(train_notes), n_probes=len(probes),
        atk_env=jnp.asarray(atk_env), chiff_env=jnp.asarray(chiff_env),
        f0=jnp.asarray(f0s, jnp.float32), bore_f0=jnp.asarray(bore_f0s, jnp.float32),
        mode_idx=jnp.asarray(modes, jnp.int32), vel_frac=jnp.asarray(vels, jnp.float32),
        is_real=jnp.asarray(is_real, jnp.float32),
        j_noise=jnp.asarray(np.stack(j_noises)), e_noise=jnp.asarray(np.stack(e_noises)),
        a_noise=jnp.asarray(np.stack(a_noises)),
        tgt_h=jnp.asarray(tgt_h), tgt_h_mask=jnp.asarray(tgt_h_mask),
        tgt_toct=jnp.asarray(tgt_toct), tgt_hnr=jnp.asarray(tgt_hnr),
        tgt_val=jnp.asarray(tgt_val), tgt_val_ok=jnp.asarray(tgt_val_ok),
        tgt_sub=jnp.asarray(tgt_sub), tgt_mid=jnp.asarray(tgt_mid), tgt_hi=jnp.asarray(tgt_hi),
    )


def _gpu_measure_nay_note(audio, expected_hz, on_i, off_i, toct_masks):
    """Differentiable/vectorized GPU acoustic measurement matching `measure_acoustic_note`."""
    import jax.numpy as jnp

    a = on_i + round(0.22 * SR)
    b = off_i - round(0.05 * SR)
    seg = audio[a:b]
    seg_len = seg.shape[0]
    rms = jnp.sqrt(jnp.mean(seg * seg) + 1e-20)
    rms_db = 20.0 * jnp.log10(rms)
    finite_ok = jnp.all(jnp.isfinite(audio)) & (rms_db > -80.0) & (rms_db < 45.0)

    nfft = 32768
    win = jnp.hanning(seg_len).astype(jnp.float32)
    spec = jnp.abs(jnp.fft.rfft(seg * win, n=nfft))
    freqs = jnp.fft.rfftfreq(nfft, 1.0 / SR).astype(jnp.float32)
    bin_hz = SR / float(nfft)
    S = spec * spec

    # Pitch comb in +-90c
    cents_grid = jnp.linspace(-90.0, 90.0, 181, dtype=jnp.float32)
    cands = expected_hz * jnp.exp2(cents_grid / 1200.0)
    h_idx = jnp.arange(1, 6, dtype=jnp.float32)
    bin_pos = jnp.clip(cands[:, None] * h_idx[None, :] / bin_hz, 0.0, nfft // 2 - 2)
    b0 = jnp.floor(bin_pos).astype(jnp.int32)
    bf = bin_pos - b0.astype(jnp.float32)
    vals = spec[b0] * (1.0 - bf) + spec[b0 + 1] * bf
    best_c = jnp.argmax(jnp.sum(vals, axis=-1))
    f0 = cands[best_c]
    cents = cents_grid[best_c]

    # Harmonics 1..16
    h_nums = jnp.arange(1, 17, dtype=jnp.float32)
    h_freqs = h_nums * f0
    h_valid = h_freqs < 10500.0
    offsets = jnp.arange(-16, 17, dtype=jnp.int32)
    half_w = jnp.maximum(2.0, 0.038 * f0 / bin_hz)
    centers = jnp.round(h_freqs / bin_hz).astype(jnp.int32)
    idx_mat = jnp.clip(centers[:, None] + offsets[None, :], 0, nfft // 2)
    in_w = jnp.abs(offsets[None, :].astype(jnp.float32)) <= half_w
    spec_win = jnp.where(in_w, spec[idx_mat], 0.0)
    peaks = jnp.where(h_valid, jnp.max(spec_win, axis=-1), 0.0)

    # Check periodicity & reject subharmonic/octave/twelfth drop
    sub_mask = (freqs >= jnp.maximum(65.0, 0.28 * f0)) & (freqs <= 0.80 * f0)
    sub_max = jnp.max(jnp.where(sub_mask, spec, 0.0))
    top_pk = jnp.max(peaks[:6])
    band_m = (freqs >= 0.6 * f0) & (freqs <= jnp.minimum(6.5 * f0, 12000.0))
    floor_med = jnp.nanmedian(jnp.where(band_m, spec, jnp.nan))
    top_hnr = 20.0 * jnp.log10((top_pk + 1e-15) / (floor_med + 1e-15))
    spoke_ok = finite_ok & (top_hnr >= 13.0) & (sub_max <= 0.85 * top_pk) & (jnp.abs(cents) <= 55.0)

    h_pow_db = 10.0 * jnp.log10(jnp.sum(peaks * peaks) + 1e-30)
    h_db = jnp.maximum(20.0 * jnp.log10(peaks + 1e-15) - h_pow_db, FLOOR)

    # Harmonic vs non-harmonic energy (HNR + mid/high air bands + sub-octave bore halo)
    h_energy_per = jnp.sum(jnp.where(in_w & h_valid[:, None], S[idx_mat], 0.0), axis=-1)
    harm_e = jnp.sum(h_energy_per)
    tot_e = jnp.sum(jnp.where((freqs >= 0.65 * f0) & (freqs <= 11000.0), S, 0.0)) + 1e-20
    hnr_db = 10.0 * jnp.log10(harm_e / jnp.maximum(tot_e - harm_e, 1e-20) + 1e-12)

    # Valley breathiness (1–6 kHz)
    v_valid = (h_freqs[:-1] >= 900.0) & (h_freqs[:-1] <= 6000.0)
    v_fracs = jnp.linspace(0.30, 0.70, 11, dtype=jnp.float32)
    v_bins = jnp.clip(jnp.round((h_nums[:-1, None] + v_fracs[None, :]) * f0 / bin_hz).astype(jnp.int32), 0, nfft // 2)
    v_q30 = jnp.quantile(spec[v_bins], 0.30, axis=-1)
    v_db = 20.0 * jnp.log10((peaks[:-1] + 1e-15) / (v_q30 + 1e-15))
    v_cnt = jnp.sum(v_valid.astype(jnp.float32))
    valley_db = jnp.sum(jnp.where(v_valid, v_db, 0.0)) / jnp.maximum(v_cnt, 1.0)
    valley_has = v_cnt > 0.0

    # Sub-octave halo & mid/high non-harmonic air (approximate excluding harmonic peaks)
    h1_e = h_energy_per[0] + 1e-20
    sub_e = jnp.sum(jnp.where((freqs >= jnp.maximum(100.0, 0.42 * f0)) & (freqs <= 0.62 * f0), S, 0.0))
    sub_halo_db = 10.0 * jnp.log10(sub_e / h1_e + 1e-12)
    mid_tot = jnp.sum(jnp.where((freqs >= 1500.0) & (freqs <= 4500.0), S, 0.0))
    mid_h = jnp.sum(jnp.where((h_freqs >= 1500.0) & (h_freqs <= 4500.0), h_energy_per, 0.0))
    mid_air_db = 10.0 * jnp.log10(jnp.maximum(mid_tot - mid_h, 1e-20) / h1_e + 1e-12)
    hi_tot = jnp.sum(jnp.where((freqs >= 4500.0) & (freqs <= 9500.0), S, 0.0))
    hi_h = jnp.sum(jnp.where((h_freqs >= 4500.0) & (h_freqs <= 9500.0), h_energy_per, 0.0))
    hi_air_db = 10.0 * jnp.log10(jnp.maximum(hi_tot - hi_h, 1e-20) / h1_e + 1e-12)

    # 1/3-octave band levels (20 bands, 125 Hz .. 10 kHz)
    band_e = toct_masks @ S  # (20,)
    band_tot = jnp.sum(band_e) + 1e-20
    toct_db = 10.0 * jnp.log10(band_e / band_tot + 1e-12)

    centroid = jnp.sum(freqs * S) / (jnp.sum(S) + 1e-20)
    return spoke_ok, cents, h_db, toct_db, hnr_db, valley_db, valley_has, sub_halo_db, mid_air_db, hi_air_db, rms_db, centroid


def fit_preset_gpu(
    preset_name: str,
    train_notes: list[dict],
    base_cfg: dict[str, Any],
    *,
    sobol_samples: int = 256,
    de_pop: int = 64,
    de_gens: int = 35,
    cma_pop: int = 32,
    cma_gens: int = 35,
    grad_steps: int = 320,
    seed: int = 7,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Two-stage GPU fit: Stage 1 Sobol/DE/CMA-ES + Stage 2 Optax Adam autodiff polish."""
    import jax
    import jax.numpy as jnp
    from soundbench.scripts.models import jax_fit as jf

    print(f"[{preset_name}] JAX devices: {jax.devices()}", flush=True)
    data = _precompute_fit_tensors(train_notes, base_cfg)
    n = data["n"]
    nfft = 1 << math.ceil(math.log2(n + 4096))
    freqs_fft = jnp.fft.rfftfreq(nfft, 1.0 / SR).astype(jnp.float32)
    z_fft = jnp.exp(-2j * jnp.pi * freqs_fft / SR)

    # Precompute 1/3-octave bin masks for nfft=32768 measurement FFT
    f_meas = np.fft.rfftfreq(32768, 1.0 / SR)
    masks = []
    for fc in THIRD_OCT_HZ:
        lo, hi = fc / (2.0 ** (1.0 / 6.0)), fc * (2.0 ** (1.0 / 6.0))
        masks.append(((f_meas >= lo) & (f_meas < hi)).astype(np.float32))
    toct_masks = jnp.asarray(np.stack(masks), jnp.float32)  # (20, 16385)

    p_alpha = 1.0 - math.exp(-1.0 / (0.002 * SR))
    H_smooth = p_alpha / (1.0 + (p_alpha - 1.0) * z_fft)
    hp_hz_fixed = jnp.float32(min(float(base_cfg["highpass_hz"]), 240.0))
    H_hp_fixed = _butter2_hp_response_jax(z_fft, hp_hz_fixed, SR)
    dc_b = jnp.array([1.0, -1.0], dtype=jnp.float32)
    dc_a = jnp.array([1.0, -0.995], dtype=jnp.float32)
    f1_q = jnp.float32(base_cfg["formant1"][2])
    f2_q = jnp.float32(base_cfg["formant2"][2])
    e1_q = jnp.float32(base_cfg["edge1_q"])
    e2_q = jnp.float32(base_cfg["edge2_q"])
    chiff_noise_c = jnp.float32(base_cfg["chiff_noise"])

    def eval_one_candidate(x):
        jet_ratio = x[0]
        rjr = jnp.array([1.0, x[1], x[2]], dtype=jnp.float32)
        jet_gain = x[3]
        jet_offset = x[4]
        jet_asym = x[5]
        jet_lp = jnp.exp(x[6])
        loss_hz = jnp.exp(x[7])
        loss_gain = x[8]
        bore_bleed = x[9]
        p0 = jnp.exp(x[10])
        p1 = jnp.maximum(jnp.exp(x[11]), p0 * 1.6)
        p_slope = x[12]
        rp = jnp.array([1.0, x[13], x[14]], dtype=jnp.float32)
        jet_noise = jnp.exp(x[15])
        edge1_gain = jnp.exp(x[16])
        edge2_gain = jnp.exp(x[17])
        breath_noise = jnp.exp(x[18])
        air_hz = jnp.exp(x[19])
        air_q = x[20]
        air_pslope = x[21]
        f1_hz = jnp.exp(x[22])
        f1_db = x[23]
        f2_hz = jnp.exp(x[24])
        f2_db = x[25]
        lowpass_hz = jnp.exp(x[26])

        H_air = _bandpass_biquad_response_jax(z_fft, air_hz, air_q, SR)
        air_norm = jnp.sqrt(jnp.maximum(jnp.float32(math.pi) * air_hz / (SR * air_q), 1e-4))
        H_post = (
            H_hp_fixed
            * jf.peaking_eq_response(z_fft, f1_hz, f1_db, f1_q, SR)
            * jf.peaking_eq_response(z_fft, f2_hz, f2_db, f2_q, SR)
            * jf.butter3_lp_response(z_fft, lowpass_hz, SR)
        )
        g_lp = jnp.exp(jnp.float32(-2.0 * math.pi / SR) * loss_hz)

        def render_note(f0, bore_f0, m_idx, vel_f, jn, en, an):
            level = p0 * jnp.power(p1 / jnp.maximum(p0, 1e-4), vel_f)
            level = level * jnp.power(f0 / 440.0, p_slope) * rp[m_idx]
            breath = jnp.maximum(jf.apply_freq_response(level * data["atk_env"], H_smooth, nfft), 0.0)
            speed = jnp.sqrt(breath)

            w0 = jnp.float32(2.0 * math.pi / SR) * f0
            pd_loss = jnp.arctan2(g_lp * jnp.sin(w0), 1.0 - g_lp * jnp.cos(w0)) / jnp.maximum(w0, 1e-7)
            pd_dc = jf.phase_delay_jax(dc_b, dc_a, f0, SR)
            d_val = jnp.clip(SR / bore_f0 - pd_loss - pd_dc, 4.0, 2040.0)
            jd_val = jnp.clip(jet_ratio * rjr[m_idx] * SR / f0, 2.0, 2040.0)
            js_val = 1.0 - jnp.exp(jnp.float32(-2.0 * math.pi / SR) * jet_lp * f0)

            air_reg = jnp.clip(jnp.power(440.0 / f0, air_pslope), 0.35, 2.5)
            tgate = jnp.minimum(speed / 0.05, 1.0)
            jt = jet_noise * jn * tgate * (1.0 + 1.8 * data["chiff_env"])
            esc = speed * air_reg * (1.0 + chiff_noise_c * 12.0 * data["chiff_env"])

            core = nay_scan_jax(
                jnp.full((n,), d_val, jnp.float32),
                jnp.full((n,), jd_val, jnp.float32),
                jnp.full((n,), js_val, jnp.float32),
                speed, jt, en,
                jnp.full((n,), g_lp, jnp.float32),
                jnp.full((n,), loss_gain, jnp.float32),
                jnp.full((n,), f0, jnp.float32),
                esc,
                SR, jet_gain, jet_offset, jet_asym, bore_bleed,
                edge1_gain, edge2_gain, e1_q, e2_q,
                unroll=4,
            )
            lip_air = jf.apply_freq_response(an, H_air, nfft) / air_norm
            y = core + lip_air * speed * air_reg * (breath_noise + chiff_noise_c * data["chiff_env"])
            y = jf.apply_freq_response(y, H_post, nfft)
            return _gpu_measure_nay_note(y, f0, data["on_i"], data["off_i"], toct_masks)

        (spoke, cents, h_mod, toct_mod, hnr_mod, val_mod, val_has,
         sub_mod, mid_mod, hi_mod, rms_mod, cent_mod) = jax.vmap(render_note)(
            data["f0"], data["bore_f0"], data["mode_idx"], data["vel_frac"],
            data["j_noise"], data["e_noise"], data["a_noise"],
        )

        # Real-note acoustic loss (harmonic + 1/3-oct broadband + HNR + valley + breath halo)
        nr = data["n_real"]
        mh = data["tgt_h_mask"][:nr]
        th = data["tgt_h"][:nr]
        # Level-weighted Huber/squared harmonic error
        hw = jnp.clip((jnp.maximum(th, h_mod[:nr]) - FLOOR) / 35.0, 0.08, 1.0) * mh
        h_diff = jnp.abs(th - h_mod[:nr])
        harm_loss = jnp.sum(hw * jnp.where(h_diff < 8.0, h_diff * h_diff, 16.0 * h_diff - 64.0), axis=-1) / jnp.maximum(jnp.sum(hw, axis=-1), 1e-6)

        # 1/3-octave broadband loss (bands above -50 dB in target or model)
        t_toct = data["tgt_toct"][:nr]
        m_toct = jnp.maximum(toct_mod[:nr], -60.0)
        t_toct_c = jnp.maximum(t_toct, -60.0)
        bw_w = jnp.where(jnp.maximum(t_toct_c, m_toct) > -52.0, 1.0, 0.25)
        toct_loss = jnp.sum(bw_w * (t_toct_c - m_toct) ** 2, axis=-1) / jnp.maximum(jnp.sum(bw_w, axis=-1), 1.0)

        # Asymmetric HNR penalty (extra hiss hurts 2.2x more than slight cleanliness)
        hnr_err = hnr_mod[:nr] - data["tgt_hnr"][:nr]
        hnr_loss = jnp.where(hnr_err < 0.0, 0.85 * hnr_err * hnr_err, 0.40 * hnr_err * hnr_err)

        v_ok = val_has[:nr] & (data["tgt_val_ok"][:nr] > 0.5)
        val_loss = jnp.where(v_ok, 0.25 * (val_mod[:nr] - data["tgt_val"][:nr]) ** 2, 0.0)

        halo_loss = 0.12 * (
            (sub_mod[:nr] - data["tgt_sub"][:nr]) ** 2
            + (mid_mod[:nr] - data["tgt_mid"][:nr]) ** 2
            + (hi_mod[:nr] - data["tgt_hi"][:nr]) ** 2
        )
        pitch_pen = 0.02 * jnp.maximum(0.0, jnp.abs(cents[:nr]) - 22.0) ** 2
        real_total = jnp.where(
            spoke[:nr],
            1.1 * harm_loss + 1.3 * toct_loss + hnr_loss + val_loss + halo_loss + pitch_pen,
            jnp.float32(350.0),
        )

        # Full-compass probe stability + dynamic contrast (pp vs ff)
        p_spoke = spoke[nr:]
        p_cents = cents[nr:]
        p_rms = rms_mod[nr:].reshape(-1, 3)       # (4 pitches, 3 dynamics: pp, mf, ff)
        p_cent = cent_mod[nr:].reshape(-1, 3)
        probe_speak = jnp.mean(jnp.where(p_spoke, 0.01 * jnp.maximum(0.0, jnp.abs(p_cents) - 25.0) ** 2, jnp.float32(180.0)))
        dyn_rms_gap = jnp.maximum(0.0, 5.5 - (p_rms[:, 2] - p_rms[:, 0]))
        dyn_bright_gap = jnp.maximum(0.0, 1.04 - (p_cent[:, 2] / jnp.maximum(p_cent[:, 0], 100.0)))
        dyn_pen = 8.0 * jnp.mean(dyn_rms_gap ** 2) + 80.0 * jnp.mean(dyn_bright_gap ** 2)

        return jnp.mean(real_total) + 0.65 * probe_speak + dyn_pen

    batched_fn = jax.jit(jax.vmap(eval_one_candidate))
    bounds = _bounds_stage1()
    x0 = _encode_stage1(base_cfg)

    def eval_batch(X_np):
        out = batched_fn(jnp.asarray(X_np, jnp.float32))
        return np.asarray(out, dtype=np.float64)

    res1 = jf.run_gpu_global_fit(
        eval_batch, bounds, x0=x0,
        sobol_samples=sobol_samples, de_popsize=de_pop, de_generations=de_gens,
        cma_popsize=cma_pop, cma_generations=cma_gens, cma_sigma0=0.09,
        batch_size=32, seed=seed, verbose=True,
    )
    cfg1 = _decode_stage1(res1.x, base_cfg)
    print(f"[{preset_name}] Stage 1 done: best={res1.fun:.2f} in {res1.wall_s:.1f}s ({res1.nfev} evals)", flush=True)

    # --- Stage 2: Optax Adam Autodiff Gradient Polish on Smooth Radiation / Breath / Formant Stage ---
    # Extract fixed self-sustained bore + pitch-tracked SVF components + real audio interiors.
    nr = data["n_real"]
    seg_a = data["on_i"] + round(0.22 * SR)
    seg_b = data["off_i"] - round(0.05 * SR)
    seg_len = seg_b - seg_a

    real_segs = []
    for r in train_notes:
        y_r, _ = sf.read(r["clip"])
        ia = int(round(r["int_a_s"] * SR))
        ib = int(round(r["int_b_s"] * SR))
        seg = y_r[ia:ib]
        if len(seg) < seg_len:
            seg = np.pad(seg, (0, seg_len - len(seg)), mode="reflect")
        else:
            seg = seg[:seg_len]
        seg = seg / (np.sqrt(np.mean(seg ** 2)) + 1e-9)
        real_segs.append(seg.astype(np.float32))
    real_segs_j = jnp.asarray(np.stack(real_segs), jnp.float32)  # (nr, seg_len)

    # Pre-render frozen Stage-1 nonlinear bore + raw bp1/bp2 components on the nr training notes
    g_lp1 = math.exp(-2.0 * math.pi * cfg1["loss_hz"] / SR)
    rjr1 = jnp.array(cfg1["register_jet_ratio"], jnp.float32)
    rp1 = jnp.array(cfg1["register_pressure"], jnp.float32)

    def precompute_components(f0, bore_f0, m_idx, vel_f, jn, en):
        level = cfg1["pressure"][0] * jnp.power(cfg1["pressure"][1] / cfg1["pressure"][0], vel_f)
        level = level * jnp.power(f0 / 440.0, cfg1["pressure_slope"]) * rp1[m_idx]
        breath = jnp.maximum(jf.apply_freq_response(level * data["atk_env"], H_smooth, nfft), 0.0)
        speed = jnp.sqrt(breath)
        w0 = jnp.float32(2.0 * math.pi / SR) * f0
        pd_loss = jnp.arctan2(g_lp1 * jnp.sin(w0), 1.0 - g_lp1 * jnp.cos(w0)) / jnp.maximum(w0, 1e-7)
        pd_dc = jf.phase_delay_jax(dc_b, dc_a, f0, SR)
        d_val = jnp.clip(SR / bore_f0 - pd_loss - pd_dc, 4.0, 2040.0)
        jd_val = jnp.clip(cfg1["jet_ratio"] * rjr1[m_idx] * SR / f0, 2.0, 2040.0)
        js_val = 1.0 - jnp.exp(jnp.float32(-2.0 * math.pi / SR) * cfg1["jet_lowpass"] * f0)
        tgate = jnp.minimum(speed / 0.05, 1.0)
        jt = cfg1["jet_noise"] * jn * tgate * (1.0 + 1.8 * data["chiff_env"])
        esc_base = speed * (1.0 + chiff_noise_c * 12.0 * data["chiff_env"])
        bore_out, bp1_s, bp2_s = nay_scan_jax(
            jnp.full((n,), d_val, jnp.float32), jnp.full((n,), jd_val, jnp.float32),
            jnp.full((n,), js_val, jnp.float32), speed, jt, en,
            jnp.full((n,), g_lp1, jnp.float32), jnp.full((n,), cfg1["loss_gain"], jnp.float32),
            jnp.full((n,), f0, jnp.float32), esc_base,
            SR, cfg1["jet_gain"], cfg1["jet_offset"], cfg1["jet_asym"], cfg1["bore_bleed"],
            1.0, 1.0, cfg1["edge1_q"], cfg1["edge2_q"],
            return_components=True, unroll=4,
        )
        return bore_out, bp1_s, bp2_s, speed

    bore_c, bp1_c, bp2_c, speed_c = jax.jit(jax.vmap(precompute_components))(
        data["f0"][:nr], data["bore_f0"][:nr], data["mode_idx"][:nr], data["vel_frac"][:nr],
        data["j_noise"][:nr], data["e_noise"][:nr],
    )
    f0_r = data["f0"][:nr]
    an_r = data["a_noise"][:nr]
    tgt_toct_r = jnp.maximum(data["tgt_toct"][:nr], -60.0)
    tgt_hnr_r = data["tgt_hnr"][:nr]

    # Smooth bounded parameterization for Stage 2 Optax Adam
    def _inv_sig(v, lo, hi):
        u = float(np.clip((v - lo) / max(hi - lo, 1e-9), 0.02, 0.98))
        return math.log(u / (1.0 - u))

    s2_bounds = dict(
        edge1_gain=(0.001, 0.14, True),
        edge2_gain=(0.0005, 0.10, True),
        breath_noise=(0.002, 0.12, True),
        air_hz=(1200.0, 4600.0, True),
        air_q=(0.55, 2.5, False),
        air_pitch_slope=(0.15, 1.15, False),
        f1_hz=(220.0, 950.0, True),
        f1_db=(-7.0, 11.0, False),
        f1_q=(0.6, 3.0, False),
        f2_hz=(950.0, 3600.0, True),
        f2_db=(-8.0, 11.0, False),
        f2_q=(0.6, 3.0, False),
        lowpass_hz=(3200.0, 12500.0, True),
        highpass_hz=(55.0, 115.0, True),
    )

    init_s2_vals = dict(
        edge1_gain=cfg1["edge1_gain"], edge2_gain=cfg1["edge2_gain"],
        breath_noise=cfg1["breath_noise"], air_hz=cfg1["air_hz"], air_q=cfg1["air_q"],
        air_pitch_slope=cfg1["air_pitch_slope"],
        f1_hz=cfg1["formant1"][0], f1_db=cfg1["formant1"][1], f1_q=cfg1["formant1"][2],
        f2_hz=cfg1["formant2"][0], f2_db=cfg1["formant2"][1], f2_q=cfg1["formant2"][2],
        lowpass_hz=cfg1["lowpass_hz"], highpass_hz=cfg1["highpass_hz"],
    )
    init_s2 = {
        k: jnp.float32(_inv_sig(math.log(init_s2_vals[k]) if lg else init_s2_vals[k],
                                math.log(lo) if lg else lo, math.log(hi) if lg else hi))
        for k, (lo, hi, lg) in s2_bounds.items()
    }

    def _unpack_s2(raw_p):
        out = {}
        for k, (lo, hi, lg) in s2_bounds.items():
            a_b = math.log(lo) if lg else lo
            b_b = math.log(hi) if lg else hi
            v = a_b + (b_b - a_b) * jax.nn.sigmoid(raw_p[k])
            out[k] = jnp.exp(v) if lg else v
        return out

    def s2_loss(raw_p):
        p = _unpack_s2(raw_p)
        H_air = _bandpass_biquad_response_jax(z_fft, p["air_hz"], p["air_q"], SR)
        air_norm = jnp.sqrt(jnp.maximum(jnp.float32(math.pi) * p["air_hz"] / (SR * p["air_q"]), 1e-4))
        H_post = (
            _butter2_hp_response_jax(z_fft, p["highpass_hz"], SR)
            * jf.peaking_eq_response(z_fft, p["f1_hz"], p["f1_db"], p["f1_q"], SR)
            * jf.peaking_eq_response(z_fft, p["f2_hz"], p["f2_db"], p["f2_q"], SR)
            * jf.butter3_lp_response(z_fft, p["lowpass_hz"], SR)
        )
        air_reg = jnp.clip(jnp.power(440.0 / f0_r, p["air_pitch_slope"]), 0.35, 2.5)[:, None]
        lip_air = jf.apply_freq_response(an_r, H_air[None, :], nfft) / air_norm
        y_full = (
            bore_c
            + air_reg * (p["edge1_gain"] * bp1_c + p["edge2_gain"] * bp2_c)
            + lip_air * speed_c * air_reg * (p["breath_noise"] + chiff_noise_c * data["chiff_env"][None, :])
        )
        y_filt = jf.apply_freq_response(y_full, H_post[None, :], nfft)
        y_seg = y_filt[:, seg_a:seg_b]
        y_norm = y_seg / (jnp.sqrt(jnp.mean(y_seg * y_seg, axis=-1, keepdims=True)) + 1e-8)

        # Differentiable multi-scale A-weighted STFT loss against real recordings
        stft_l = jnp.mean(jf.multi_scale_stft_loss(
            y_norm, real_segs_j, fft_sizes=(512, 1024, 2048, 4096), sr=float(SR), a_weighted=True,
            fmin=110.0, fmax=11000.0,
        ))

        # Differentiable 1/3-octave broadband RMSE
        win = jnp.hanning(seg_len).astype(jnp.float32)
        S = jnp.abs(jnp.fft.rfft(y_seg * win[None, :], n=32768, axis=-1)) ** 2
        band_e = S @ toct_masks.T  # (nr, 20)
        toct_pred = jnp.maximum(10.0 * jnp.log10(band_e / (jnp.sum(band_e, axis=-1, keepdims=True) + 1e-20) + 1e-12), -60.0)
        toct_rmse = jnp.sqrt(jnp.mean((toct_pred - tgt_toct_r) ** 2) + 1e-6)

        # Keep HNR faithful (differentiable harmonic vs residual ratio)
        f_grid = jnp.fft.rfftfreq(32768, 1.0 / SR).astype(jnp.float32)
        h_idx = jnp.arange(1, 13, dtype=jnp.float32)[None, :, None]
        h_f = f0_r[:, None, None] * h_idx  # (nr, 12, 1)
        dist = jnp.abs(f_grid[None, None, :] - h_f)
        h_mask = jnp.any(dist <= 0.04 * h_f, axis=1) & (f_grid[None, :] <= 10500.0)
        band_all = (f_grid[None, :] >= 0.65 * f0_r[:, None]) & (f_grid[None, :] <= 11000.0)
        he = jnp.sum(jnp.where(h_mask, S, 0.0), axis=-1)
        te = jnp.sum(jnp.where(band_all, S, 0.0), axis=-1) + 1e-20
        hnr_p = 10.0 * jnp.log10(he / jnp.maximum(te - he, 1e-20) + 1e-12)
        hnr_l = jnp.mean(jnp.where(hnr_p < tgt_hnr_r, 0.12 * (hnr_p - tgt_hnr_r) ** 2, 0.05 * (hnr_p - tgt_hnr_r) ** 2))

        return 1.2 * stft_l + 0.35 * toct_rmse + hnr_l

    res2 = jf.run_gradient_fit(
        s2_loss, init_s2, steps=grad_steps, lr=0.04, grad_clip=3.0, log_every=80, label=f"nay_s2_{preset_name}",
    )
    p2 = {k: float(v) for k, v in _unpack_s2(res2.params).items()}
    cfg2 = copy.deepcopy(cfg1)
    cfg2["edge1_gain"] = round(p2["edge1_gain"], 5)
    cfg2["edge2_gain"] = round(p2["edge2_gain"], 5)
    cfg2["breath_noise"] = round(p2["breath_noise"], 5)
    cfg2["air_hz"] = round(p2["air_hz"], 2)
    cfg2["air_q"] = round(p2["air_q"], 4)
    cfg2["air_pitch_slope"] = round(p2["air_pitch_slope"], 4)
    cfg2["formant1"] = [round(p2["f1_hz"], 2), round(p2["f1_db"], 3), round(p2["f1_q"], 3)]
    cfg2["formant2"] = [round(p2["f2_hz"], 2), round(p2["f2_db"], 3), round(p2["f2_q"], 3)]
    cfg2["lowpass_hz"] = round(p2["lowpass_hz"], 2)
    cfg2["highpass_hz"] = round(p2["highpass_hz"], 2)

    fit_log = dict(
        stage1_fun=round(float(res1.fun), 3),
        stage1_nfev=int(res1.nfev),
        stage1_wall_s=float(res1.wall_s),
        stage2_fun=round(float(res2.fun), 4),
        stage2_steps=int(res2.steps),
        stage2_wall_s=float(res2.wall_s),
    )
    return cfg2, fit_log


# ---------------------------------------------------------------------------
# Calibration & Held-Out Evaluation on 48 kHz Numba Production Renderer
# ---------------------------------------------------------------------------

def calibrate_compass_and_gain(cfg: dict[str, Any], target_peak: float = 0.55) -> dict[str, Any]:
    """Measure exact per-semitone tuning_cents at mf across the compass and set safe output_gain."""
    c = copy.deepcopy(cfg)
    # Disable gesture vibrato/scoop during steady calibration so tuning_cents reflects true bore pitch.
    g_saved = c.pop("gesture", None)
    low, high = c["compass"]
    c["tuning_cents"] = [0.0] * (high - low + 1)
    c["tremor_cents"] = 0.0
    c["output_gain"] = 1.0
    for _ in range(2):
        for p in range(low, high + 1):
            y = nay.render([dict(time=0.05, off=0.85, pitch=p, velocity=72)], 1.0, c)
            f0_t = 440.0 * (2.0 ** ((p - 69.0) / 12.0))
            m = note_features(y, SR, f0_t)
            if m is not None and abs(m["cents"]) < 90.0:
                c["tuning_cents"][p - low] = round(c["tuning_cents"][p - low] - float(m["cents"]), 1)

    c["tremor_cents"] = cfg["tremor_cents"]
    if g_saved is not None:
        c["gesture"] = g_saved

    # Calibrate output_gain so loudest note at velocity 127 across the compass peaks at target_peak.
    peaks = []
    for p in range(low, high + 1, 2):
        y = nay.render([dict(time=0.05, off=0.65, pitch=p, velocity=127)], 0.85, c)
        peaks.append(float(np.max(np.abs(y))))
    loudest = max(peaks) if peaks else 1.0
    c["output_gain"] = round(float(target_peak / max(loudest, 1e-6)), 4)
    return c


def _match_lufs(x: np.ndarray, target_lufs: float = -23.0, sr: int = SR) -> tuple[np.ndarray, float]:
    meter = pyloudnorm.Meter(sr)
    y = np.asarray(x, dtype=np.float64)
    min_len = int(0.45 * sr)
    for _ in range(3):
        padded = np.pad(y, (0, max(0, min_len - len(y))))
        cur = float(meter.integrated_loudness(padded))
        if not math.isfinite(cur) or abs(target_lufs - cur) < 0.02:
            break
        y = y * (10.0 ** ((target_lufs - cur) / 20.0))
    padded = np.pad(y, (0, max(0, min_len - len(y))))
    return y, float(meter.integrated_loudness(padded))


def evaluate_heldout(preset_name: str, cfg: dict[str, Any], held_notes: list[dict], out_dir: Path) -> dict[str, Any]:
    """Loudness-matched (-23 LUFS) held-out Real vs Model evaluation + WAV/PNG data."""
    per_note = []
    real_seq, model_seq, pair_seq = [], [], []
    gap = np.zeros(round(0.45 * SR), dtype=np.float64)
    big_gap = np.zeros(round(0.60 * SR), dtype=np.float64)

    # Render up to 6 held-out notes spanning low -> mid -> high for clean audition pairs
    held_sorted = sorted(held_notes, key=lambda r: r["midi_exact"])
    # Deduplicate by pitch for audition pair clarity
    by_p = {}
    for r in held_sorted:
        by_p.setdefault(r["pitch"], r)
    eval_list = [by_p[p] for p in sorted(by_p)]

    best_pair_for_plot = None
    for idx, r in enumerate(eval_list):
        real_raw, _ = sf.read(r["clip"])
        ia = int(round(r["int_a_s"] * SR))
        ib = int(round(r["int_b_s"] * SR))
        # Match rendered note exact pitch (including quarter-tone offset via bend!) and duration
        dur = float(np.clip(r["dur_s"], 0.45, 1.5))
        cents_off = (float(r["midi_exact"]) - float(r["pitch"])) * 100.0
        bends = [dict(time=0.0, cents=cents_off)] if abs(cents_off) > 0.5 else ()
        mod_raw = nay.render([dict(time=0.06, off=0.06 + dur, pitch=r["pitch"], velocity=78)], dur + 0.35, cfg, bends=bends)

        # Trim real to comparable length around onset
        r_trim = real_raw[:min(len(real_raw), len(mod_raw))]
        r_norm, r_lufs = _match_lufs(r_trim, -23.0)
        m_norm, m_lufs = _match_lufs(mod_raw, -23.0)

        # Steady interior measurements
        r_int = r_norm[ia:min(ib, len(r_norm))]
        m_a = round((0.06 + 0.22 * dur) * SR)
        m_b = round((0.06 + 0.85 * dur) * SR)
        m_int = m_norm[m_a:m_b]
        fr = measure_acoustic_note(r_norm, r_int, float(r["f0"]), SR)
        fm = measure_acoustic_note(m_norm, m_int, float(r["f0"]), SR)
        if fr is None or fm is None:
            continue

        toct_rmse = float(np.sqrt(np.mean((np.asarray(fr["third_oct_db"]) - np.asarray(fm["third_oct_db"])) ** 2)))
        k_h = min(len(fr["harmonics_db"]), len(fm["harmonics_db"]), 10)
        harm_rmse = float(np.sqrt(np.mean((np.asarray(fr["harmonics_db"][:k_h]) - np.asarray(fm["harmonics_db"][:k_h])) ** 2)))
        pitch_err_c = float(1200.0 * math.log2(fm["f0"] / fr["f0"]))
        hnr_diff = float(fm["hnr_db"] - fr["hnr_db"])

        per_note.append(dict(
            pitch=r["pitch"], midi_exact=r["midi_exact"], f0_real=fr["f0"], f0_model=fm["f0"],
            pitch_err_cents=round(pitch_err_c, 2),
            third_oct_rmse_db=round(toct_rmse, 2),
            harm_rmse_db=round(harm_rmse, 2),
            hnr_real_db=fr["hnr_db"], hnr_model_db=fm["hnr_db"], hnr_diff_db=round(hnr_diff, 2),
            valley_real_db=fr["valley_db"], valley_model_db=fm["valley_db"],
            attack_real_ms=round(fr["attack_s"] * 1000.0, 1) if fr["attack_s"] else None,
            attack_model_ms=round(fm["attack_s"] * 1000.0, 1) if fm["attack_s"] else None,
            lufs_real=round(r_lufs, 2), lufs_model=round(m_lufs, 2),
            real_toct=fr["third_oct_db"], model_toct=fm["third_oct_db"],
            real_harm=fr["harmonics_db"][:k_h], model_harm=fm["harmonics_db"][:k_h],
        ))
        real_seq.extend([r_norm, gap])
        model_seq.extend([m_norm, gap])
        pair_seq.extend([r_norm, gap, m_norm, big_gap])
        # Pick middle-register held-out note for 4-panel spectrogram display
        if best_pair_for_plot is None or idx == len(eval_list) // 2:
            best_pair_for_plot = (r_norm, m_norm, per_note[-1])

    out_dir.mkdir(parents=True, exist_ok=True)
    if preset_name == "default" and real_seq:
        r_all = np.concatenate(real_seq)
        m_all = np.concatenate(model_seq)
        p_all = np.concatenate(pair_seq)
        r_all, r_all_lufs = _match_lufs(r_all, -23.0)
        m_all, m_all_lufs = _match_lufs(m_all, -23.0)
        # Keep peak safely under 0.95 with identical trim if needed
        pk = max(float(np.max(np.abs(r_all))), float(np.max(np.abs(m_all))), float(np.max(np.abs(p_all))))
        scale = 0.92 / pk if pk > 0.92 else 1.0
        sf.write(out_dir / "real.wav", (r_all * scale).astype(np.float32), SR, subtype="FLOAT")
        sf.write(out_dir / "model.wav", (m_all * scale).astype(np.float32), SR, subtype="FLOAT")
        sf.write(out_dir / "real-vs-model-heldout.wav", (p_all * scale).astype(np.float32), SR, subtype="FLOAT")
    elif preset_name == "kawala" and pair_seq:
        p_all = np.concatenate(pair_seq)
        pk = float(np.max(np.abs(p_all)))
        scale = 0.92 / pk if pk > 0.92 else 1.0
        sf.write(out_dir / "kawala-real-vs-model.wav", (p_all * scale).astype(np.float32), SR, subtype="FLOAT")

    # Verify quarter-tone & half-hole physics explicitly on the fitted preset
    qt_tuning = maqam.parse_tuning({"maqam": "bayati", "tonic": "D"})
    # E4 (64) in Bayati on D is E-half-flat (-50c); compare natural E4 vs half-flat E4 vs CC20=110 half-hole
    y_nat = nay.render([dict(time=0.05, off=0.95, pitch=64, velocity=78)], 1.2, cfg)
    y_maq = nay.render([dict(time=0.05, off=0.95, pitch=64, velocity=78)], 1.2, cfg, tuning=qt_tuning)
    y_pw = nay.render([dict(time=0.05, off=0.95, pitch=64, velocity=78)], 1.2, cfg, bends=[dict(time=0.0, cents=-50.0)])
    y_hh = nay.render([dict(time=0.05, off=0.95, pitch=64, velocity=78)], 1.2, cfg, controls=[dict(time=0.0, control=20, value=115)])
    e4_hz = 440.0 * (2.0 ** ((64 - 69) / 12.0))
    ehf_hz = 440.0 * (2.0 ** ((63.5 - 69) / 12.0))
    m_nat = measure_acoustic_note(y_nat, y_nat[round(0.25 * SR):round(0.85 * SR)], e4_hz, SR)
    m_maq = measure_acoustic_note(y_maq, y_maq[round(0.25 * SR):round(0.85 * SR)], ehf_hz, SR)
    m_pw = measure_acoustic_note(y_pw, y_pw[round(0.25 * SR):round(0.85 * SR)], ehf_hz, SR)
    m_hh = measure_acoustic_note(y_hh, y_hh[round(0.25 * SR):round(0.85 * SR)], e4_hz, SR)

    qt_audit = dict(
        bayati_e_half_flat_err_cents=round(1200.0 * math.log2(m_maq["f0"] / ehf_hz), 2) if m_maq else None,
        pitchwheel_m2048_err_cents=round(1200.0 * math.log2(m_pw["f0"] / ehf_hz), 2) if m_pw else None,
        half_hole_hnr_drop_db=round(m_nat["hnr_db"] - m_hh["hnr_db"], 2) if (m_nat and m_hh) else None,
        half_hole_pitch_err_cents=round(1200.0 * math.log2(m_hh["f0"] / e4_hz), 2) if m_hh else None,
    )

    # Full-compass speaking & pitch audit across all semitones 50..91 at pp, mf, ff
    low, high = cfg["compass"]
    max_abs_cents = 0.0
    non_speaking = []
    for p in range(low, high + 1):
        for v in (32, 72, 112):
            y_t = nay.render([dict(time=0.05, off=0.95, pitch=p, velocity=v)], 1.2, cfg)
            ft = note_features(y_t, SR, 440.0 * (2.0 ** ((p - 69.0) / 12.0)))
            if ft is None or abs(ft["cents"]) > 20.0 or float(np.max(np.abs(y_t))) >= 1.0:
                non_speaking.append((p, v, ft and round(ft["cents"], 1)))
            else:
                max_abs_cents = max(max_abs_cents, abs(ft["cents"]))

    summary = dict(
        preset=preset_name,
        n_heldout_evaluated=len(per_note),
        third_oct_rmse_db=round(float(np.mean([r["third_oct_rmse_db"] for r in per_note])), 2) if per_note else None,
        harm_rmse_db=round(float(np.mean([r["harm_rmse_db"] for r in per_note])), 2) if per_note else None,
        hnr_real_median_db=round(float(np.median([r["hnr_real_db"] for r in per_note])), 2) if per_note else None,
        hnr_model_median_db=round(float(np.median([r["hnr_model_db"] for r in per_note])), 2) if per_note else None,
        valley_real_median_db=round(float(np.median([r["valley_real_db"] for r in per_note if r["valley_real_db"] is not None])), 2) if per_note else None,
        valley_model_median_db=round(float(np.median([r["valley_model_db"] for r in per_note if r["valley_model_db"] is not None])), 2) if per_note else None,
        pitch_mae_cents=round(float(np.mean([abs(r["pitch_err_cents"]) for r in per_note])), 2) if per_note else None,
        lufs_max_diff_lu=round(float(max(abs(r["lufs_real"] - r["lufs_model"]) for r in per_note)), 3) if per_note else None,
        compass_max_abs_cents=round(max_abs_cents, 2),
        compass_non_speaking=non_speaking,
        quarter_tone_and_half_hole=qt_audit,
        per_note=per_note,
        _plot_pair=best_pair_for_plot,
    )
    return summary


def plot_diagnostic_4panel(nay_eval: dict[str, Any], kaw_eval: dict[str, Any], out_png: Path) -> None:
    """Create 4-panel held-out diagnostic figure: A-weighted spectrograms, 1/3-oct spectrum, envelope & metrics."""
    plot_pair = nay_eval.get("_plot_pair") or kaw_eval.get("_plot_pair")
    if plot_pair is None:
        return
    r_sig, m_sig, row = plot_pair

    def _a_weight_db(f):
        f2 = np.asarray(f, dtype=np.float64) ** 2
        ra = (12194 ** 2) * (f2 ** 2) / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194 ** 2))
        return 20.0 * np.log10(np.maximum(ra, 1e-12)) + 2.0

    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.1))
    n, hop = 2048, 256
    f_spec = np.fft.rfftfreq(n, 1.0 / SR)
    aw = _a_weight_db(f_spec)

    for ax, sig, ttl in (
        (axes[0], r_sig, f"Held-out Real Nay (MIDI {row['pitch']}, {row['f0_real']:.0f} Hz)"),
        (axes[1], m_sig, f"Fitted Model Nay ({row['f0_model']:.0f} Hz, {row['pitch_err_cents']:+.1f}c)"),
    ):
        frames = np.lib.stride_tricks.sliding_window_view(sig, n)[::hop] * np.hanning(n)
        S = 20.0 * np.log10(np.abs(np.fft.rfft(frames, axis=1)) + 1e-9) + aw
        S -= S.max()
        ax.imshow(S.T, origin="lower", aspect="auto", vmin=-75, vmax=0, cmap="magma",
                  extent=[0, len(sig) / SR, 0, SR / 2])
        ax.set_ylim(0, 8500)
        ax.set_title(ttl, fontsize=9)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Hz (A-weighted)")

    # Panel 3: Held-out mean 1/3-octave spectrum (Nay + Kawala)
    ax = axes[2]
    r_mean = np.mean([x["real_toct"] for x in nay_eval["per_note"]], axis=0)
    m_mean = np.mean([x["model_toct"] for x in nay_eval["per_note"]], axis=0)
    ax.semilogx(THIRD_OCT_HZ, r_mean, "o-", color="#111111", lw=1.6, ms=3.5, label="Nay real (held-out)")
    ax.semilogx(THIRD_OCT_HZ, m_mean, "s-", color="#1b9e77", lw=1.6, ms=3.5,
                label=f"Nay model (RMSE {nay_eval['third_oct_rmse_db']:.1f} dB)")
    if kaw_eval["per_note"]:
        kr = np.mean([x["real_toct"] for x in kaw_eval["per_note"]], axis=0)
        km = np.mean([x["model_toct"] for x in kaw_eval["per_note"]], axis=0)
        ax.semilogx(THIRD_OCT_HZ, kr, "--", color="#7570b3", lw=1.2, alpha=0.85, label="Kawala real")
        ax.semilogx(THIRD_OCT_HZ, km, ":", color="#d95f02", lw=1.5,
                    label=f"Kawala model ({kaw_eval['third_oct_rmse_db']:.1f} dB)")
    ax.set_xlim(120, 10500)
    ax.set_ylim(-58, 2)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("1/3-oct level (dB re total)")
    ax.set_title("Held-out 1/3-Octave Spectrum", fontsize=9)
    ax.legend(fontsize=7.2, loc="lower left")
    ax.grid(True, which="both", alpha=0.25)

    # Panel 4: Attack/swell envelope + HNR & half-hole summary
    ax = axes[3]
    for sig, lbl, col in ((r_sig, f"Real (HNR {row['hnr_real_db']:.1f} dB)", "#111111"),
                          (m_sig, f"Model (HNR {row['hnr_model_db']:.1f} dB)", "#1b9e77")):
        e = envelope_db(sig)
        ax.plot(np.arange(len(e)) * 0.01, e - e.max(), color=col, lw=1.5, label=lbl)
    ax.set_ylim(-55, 3)
    ax.set_xlim(0, min(1.6, len(m_sig) / SR))
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Envelope (dB re peak)")
    qt = nay_eval["quarter_tone_and_half_hole"]
    ax.set_title(
        f"Envelope & Breath (QT err {qt['bayati_e_half_flat_err_cents']}c, HH ΔHNR {qt['half_hole_hnr_drop_db']}dB)",
        fontsize=8.5,
    )
    ax.legend(fontsize=7.8)
    ax.grid(alpha=0.25)

    fig.suptitle(
        f"Soundbench Nay & Kawala — Held-Out Evaluation (-23 LUFS) | "
        f"Nay 1/3-oct RMSE={nay_eval['third_oct_rmse_db']:.2f} dB, HNR {nay_eval['hnr_real_median_db']:.1f} vs {nay_eval['hnr_model_median_db']:.1f} dB | "
        f"Kawala RMSE={kaw_eval['third_oct_rmse_db']:.2f} dB",
        fontsize=10, y=1.02,
    )
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)


def render_etude(nay_cfg: dict[str, Any], kaw_cfg: dict[str, Any], out_wav: Path) -> None:
    """Render a 14s Egyptian Maqam Bayati/Saba nay + deeper kawala expressive phrase."""
    # Phrase 1 (0..7.5s): Egyptian Maqam Bayati on D (D4, E-half-flat, F4, G4, A4, Bb4, C5, D5)
    # with Saba inflection (Gb4 via pitchwheel), breath swells (CC2), delayed vibrato (CC1), and slurs!
    bayati = maqam.parse_tuning({"maqam": "bayati", "tonic": "D"})
    nay_notes = [
        dict(time=0.10, off=1.25, pitch=62, velocity=64),   # D4 soft breathy opening
        dict(time=1.22, off=2.10, pitch=64, velocity=76),   # E-half-flat (auto half-hole!)
        dict(time=2.07, off=2.70, pitch=65, velocity=86),   # F4
        dict(time=2.67, off=3.55, pitch=67, velocity=94),   # G4 swell
        dict(time=3.52, off=4.20, pitch=69, velocity=98),   # A4 overblown 2nd register
        dict(time=4.17, off=4.65, pitch=70, velocity=88),   # Bb4
        dict(time=4.62, off=5.20, pitch=69, velocity=84),   # A4
        dict(time=5.17, off=5.85, pitch=66, velocity=78),   # Gb4 Saba sorrowful color (half-hole)
        dict(time=5.82, off=6.50, pitch=65, velocity=74),   # F4
        dict(time=6.47, off=7.10, pitch=64, velocity=68),   # E-half-flat
        dict(time=7.07, off=8.10, pitch=62, velocity=60),   # D4 resting home
    ]
    nay_ccs = [
        dict(time=0.0, control=2, value=82),
        dict(time=0.5, control=2, value=96),
        dict(time=1.4, control=1, value=55),
        dict(time=2.8, control=2, value=108),
        dict(time=3.6, control=1, value=78),
        dict(time=5.2, control=20, value=95),   # explicit Saba half-hole shading
        dict(time=6.4, control=20, value=0),
        dict(time=7.2, control=2, value=78),
    ]
    nay_bends = [
        dict(time=0.0, cents=0.0),
        dict(time=3.10, cents=22.0),   # expressive head-tilt inflection on G4
        dict(time=3.35, cents=0.0),
        dict(time=5.15, cents=-25.0),  # Saba Gb4 lowered nuance
        dict(time=5.80, cents=0.0),
    ]

    # Phrase 2 (8.3..14.0s): Deeper, rawer Egyptian Folk Kawala response in lower D3-A4 range!
    kaw_notes = [
        dict(time=8.35, off=9.40, pitch=57, velocity=74),   # A3 deep breathy kawala
        dict(time=9.37, off=10.10, pitch=60, velocity=84),  # C4
        dict(time=10.07, off=10.85, pitch=62, velocity=92), # D4
        dict(time=10.82, off=11.55, pitch=64, velocity=86), # E-half-flat (kawala half-hole!)
        dict(time=11.52, off=12.15, pitch=65, velocity=94), # F4
        dict(time=12.12, off=12.75, pitch=64, velocity=80), # E-half-flat
        dict(time=12.72, off=13.85, pitch=62, velocity=70), # D4 warm breathy fade
    ]
    kaw_ccs = [
        dict(time=8.3, control=2, value=90),
        dict(time=9.5, control=2, value=104),
        dict(time=10.2, control=1, value=65),
        dict(time=11.0, control=20, value=70),
        dict(time=12.7, control=20, value=25),
        dict(time=13.2, control=2, value=76),
    ]
    total_s = 14.5
    y_nay = nay.render(nay_notes, total_s, nay_cfg, controls=nay_ccs, track_id=0, bends=nay_bends, tuning=bayati)
    y_kaw = nay.render(kaw_notes, total_s, kaw_cfg, controls=kaw_ccs, track_id=1, tuning=bayati)
    mix = y_nay + y_kaw
    mix_norm, _ = _match_lufs(mix, -20.0)
    pk = float(np.max(np.abs(mix_norm)))
    if pk > 0.92:
        mix_norm = mix_norm * (0.92 / pk)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_wav, mix_norm.astype(np.float32), SR, subtype="FLOAT")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--auditions-dir", type=Path, required=True)
    ap.add_argument("--presets-dir", type=Path, default=preset_path("nay").parent)
    ap.add_argument("--sobol", type=int, default=256)
    ap.add_argument("--de-pop", type=int, default=64)
    ap.add_argument("--de-gens", type=int, default=35)
    ap.add_argument("--cma-pop", type=int, default=32)
    ap.add_argument("--cma-gens", type=int, default=35)
    ap.add_argument("--grad-steps", type=int, default=320)
    args = ap.parse_args()

    t_start = time.perf_counter()
    results: dict[str, Any] = {}
    fitted_cfgs: dict[str, dict[str, Any]] = {}
    evals: dict[str, dict[str, Any]] = {}
    all_shas: dict[str, dict[str, str]] = {}

    for preset_name in ("default", "kawala"):
        base_cfg = nay.load_config(args.presets_dir / f"{preset_name}.toml")
        train, held, shas = fetch_and_extract(preset_name, args.work_dir)
        all_shas[preset_name] = shas
        cfg_fit, fit_log = fit_preset_gpu(
            preset_name, train, base_cfg,
            sobol_samples=args.sobol, de_pop=args.de_pop, de_gens=args.de_gens,
            cma_pop=args.cma_pop, cma_gens=args.cma_gens, grad_steps=args.grad_steps,
            seed=7 if preset_name == "default" else 19,
        )
        cfg_cal = calibrate_compass_and_gain(cfg_fit, target_peak=0.55)
        parity = verify_numba_jax_parity(cfg_cal)
        print(f"[{preset_name}] Numba-vs-JAX parity: f64_rms_rel={parity['f64_rms_rel_err']:.2e}, f32_spec_med={parity['f32_spec_median_db']:.3f} dB", flush=True)
        if parity["f64_rms_rel_err"] >= 1e-9:
            raise RuntimeError(f"Numba-vs-JAX float64 parity failed: {parity}")

        # Save fitted preset TOML
        out_toml = args.presets_dir / f"{preset_name}.toml"
        out_toml.write_text(tomli_w.dumps(cfg_cal))
        fitted_cfgs[preset_name] = cfg_cal

        ev = evaluate_heldout(preset_name, cfg_cal, held, args.auditions_dir)
        evals[preset_name] = ev
        ev_clean = {k: v for k, v in ev.items() if not k.startswith("_")}
        results[preset_name] = dict(fit=fit_log, parity=parity, heldout=ev_clean, source_sha256=shas)
        print(
            f"[{preset_name}] HELD-OUT: 1/3-oct RMSE={ev['third_oct_rmse_db']} dB, "
            f"harm RMSE={ev['harm_rmse_db']} dB, HNR {ev['hnr_real_median_db']} vs {ev['hnr_model_median_db']} dB, "
            f"pitch MAE={ev['pitch_mae_cents']}c, compass non-speaking={len(ev['compass_non_speaking'])}",
            flush=True,
        )

    plot_diagnostic_4panel(evals["default"], evals["kawala"], args.auditions_dir / "diagnostic.png")
    render_etude(fitted_cfgs["default"], fitted_cfgs["kawala"], args.auditions_dir / "etude.wav")

    results["wall_seconds"] = round(time.perf_counter() - t_start, 1)
    (args.auditions_dir / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"ALL DONE in {results['wall_seconds']}s -> {args.auditions_dir}", flush=True)


if __name__ == "__main__":
    main()
