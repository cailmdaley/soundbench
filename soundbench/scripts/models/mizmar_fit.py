"""Differentiable JAX twin, GPU global + gradient fitter, and held-out evaluator for `mizmar`.

Fits both `mizmar/default` (Sa'idi Egyptian conical double-reed shawm) and
`mizmar/arghul` (cylindrical dual-pipe cane single-reed melody + continuous bass
drone) to verified CC0/CC-BY recordings on Colab T4:
  1. `mizmar_reed_scan`: exact `jax.lax.scan` twin of `mizmar._mizmar_reed_kernel`
     (<1e-10 RMS parity in float64) plus `apply_radiation_chain_jax`.
  2. Stage 1: GPU-batched Sobol -> DE -> CMA-ES (`jax_fit.run_gpu_global_fit`) on
     the nonlinear beating-reed waveguide across training notes (active bands
     `f >= 0.85 * f0` to exclude outdoor sub-fundamental wind/traffic rumble)
     plus 18 full-compass dynamic probes (`pp=32, mf=76, ff=112`) enforcing
     speaking margin, intonation, loudness contrast, and dynamic brightening.
  3. Stage 2: Optax Adam autodiff polish (`jax_fit.run_gradient_fit`) on reed
     asymmetry, flared-bell high-pass, smooth nasal/cane formant cluster,
     escaped breath, and upper low-pass using A-weighted multi-scale STFT
     (identically high-passed at `0.78 * f0` on real and model) + active-band
     1/3-octave + HNR losses.
  4. For `arghul`, a dedicated cylindrical single-reed bass drone fit on staged
     single-reed drone recordings with disjoint held-out validation.
  5. Multi-dynamic quadratic bore-correction and gain calibration on the 48 kHz
     Numba production renderer, loudness-matched (-23 LUFS) held-out evaluation,
     audition WAVs, 14.6s Sa'idi Hijaz/Bayati etude, 4-panel diagnostic PNG,
     and `metrics.json`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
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

from soundbench.scripts.models import maqam, mizmar
from soundbench.scripts.models.chamber_fit.features import envelope_db, note_features
from soundbench.scripts.models.note_random import wind_noise
from soundbench.scripts.paths import preset_path

SR = 48000
FLOOR = -52.0
THIRD_OCT_HZ = np.array([1000.0 * (2.0 ** (k / 3.0)) for k in range(-10, 11)], dtype=np.float64)  # 100 Hz .. 10 kHz

# Verified openly licensed recordings staged under WORK_DIR/{raw,wav}/.
SOURCES: dict[str, list[dict[str, str]]] = {
    "default": [
        {
            "id": "683129",
            "user": "AhmadAiuby",
            "title": "Traditional Mezmar in Attaba - Cairo",
            "page_url": "https://freesound.org/people/AhmadAiuby/sounds/683129/",
            "audio_url": "https://cdn.freesound.org/previews/683/683129_8105512-hq.mp3",
            "license": "CC0 1.0",
            "sha256": "9dc787375dc0a86f3a63148f48826f0d3d6e86d85785df4aebed75ba3962c226",
            "tag": "mizmar_cairo",
            "raw_file": "mizmar_attaba_cairo_683129.mp3",
            "wav_file": "mizmar_attaba_cairo_683129.wav",
        },
        {
            "id": "161585",
            "user": "cormi",
            "title": "zourna_01B_060.wav",
            "page_url": "https://freesound.org/people/cormi/sounds/161585/",
            "audio_url": "https://cdn.freesound.org/previews/161/161585_1267745-hq.mp3",
            "license": "CC0 1.0",
            "sha256": "cb49c2b2c3f9c6be0359798cdd13e9916a55d937c5371ba4fd8d62f1981e5822",
            "tag": "zourna_cormi",
            "raw_file": "zourna_cormi_161585.mp3",
            "wav_file": "zourna_cormi_161585.wav",
        },
        {
            "id": "18661",
            "user": "cdrk",
            "title": "zurna_0001_[turkish]_4_shots_mono.wav",
            "page_url": "https://freesound.org/people/cdrk/sounds/18661/",
            "audio_url": "https://cdn.freesound.org/previews/18/18661_65641-hq.mp3",
            "license": "CC BY 4.0",
            "sha256": "513708fbd1acab4d6ff0e89f42b2201a43a08c1e4164dfc7c036023ab416325f",
            "tag": "zurna_cdrk",
            "raw_file": "zurna_cdrk_18661.mp3",
            "wav_file": "zurna_cdrk_18661.wav",
        },
        {
            "id": "aporee_60050_68967",
            "user": "malek41tah (Radio Aporee)",
            "title": "zurnaalger.flac",
            "page_url": "https://archive.org/details/aporee_60050_68967",
            "audio_url": "https://archive.org/download/aporee_60050_68967/zurnaalger.flac",
            "license": "CC BY 3.0",
            "sha256": "e8dc6b354846a0b199cc68725067461bed3dcc52c31a6e2691f68254e7c2455f",
            "tag": "zurna_alger",
            "raw_file": "zurna_alger_aporee.flac",
            "wav_file": "zurna_alger_aporee.wav",
        },
        {
            "id": "514114",
            "user": "jiemojiemo",
            "title": "suona.wav",
            "page_url": "https://freesound.org/people/jiemojiemo/sounds/514114/",
            "audio_url": "https://cdn.freesound.org/previews/514/514114_9230590-hq.mp3",
            "license": "CC0 1.0",
            "sha256": "c4526cb72ffd576392aa40a6efad62c1508642b3d4ff88c34df64e31b3af57b6",
            "tag": "suona_jiemo",
            "raw_file": "suona_jiemojiemo_514114.mp3",
            "wav_file": "suona_jiemojiemo_514114.wav",
        },
    ],
    "arghul": [
        {
            "id": "180004",
            "user": "juskiddink",
            "title": "Duduk.wav",
            "page_url": "https://freesound.org/people/juskiddink/sounds/180004/",
            "audio_url": "https://cdn.freesound.org/previews/180/180004_649468-hq.mp3",
            "license": "CC BY 4.0",
            "sha256": "a1ee6c644dcd9cc09f251a1a28da4be94afd1b6cef0fffbd9bc347fab893f8ee",
            "tag": "duduk_180004",
            "raw_file": "duduk1_juskiddink_180004.mp3",
            "wav_file": "duduk1_juskiddink_180004.wav",
        },
        {
            "id": "183454",
            "user": "juskiddink",
            "title": "Duduk 2.wav",
            "page_url": "https://freesound.org/people/juskiddink/sounds/183454/",
            "audio_url": "https://cdn.freesound.org/previews/183/183454_649468-hq.mp3",
            "license": "CC BY 4.0",
            "sha256": "8f2334da0c22689874e21563b425c3b366e954a3621456507628706301194cc2",
            "tag": "duduk_183454",
            "raw_file": "duduk2_juskiddink_183454.mp3",
            "wav_file": "duduk2_juskiddink_183454.wav",
        },
        {
            "id": "184267",
            "user": "juskiddink",
            "title": "Duduk 3.wav",
            "page_url": "https://freesound.org/people/juskiddink/sounds/184267/",
            "audio_url": "https://cdn.freesound.org/previews/184/184267_649468-hq.mp3",
            "license": "CC BY 4.0",
            "sha256": "60acd325a0ddf3a46265149a3c20b1a005d406ff11a19aae8d0d9a2fee62d108",
            "tag": "duduk_184267",
            "raw_file": "duduk3_juskiddink_184267.mp3",
            "wav_file": "duduk3_juskiddink_184267.wav",
        },
    ],
    "arghul_drone": [
        {
            "id": "260864",
            "user": "luis_audp",
            "title": "mittelalter sackpheife drone.mp3",
            "page_url": "https://freesound.org/people/luis_audp/sounds/260864/",
            "audio_url": "https://cdn.freesound.org/previews/260/260864_3466604-hq.mp3",
            "license": "CC0 1.0",
            "sha256": "67d464b18b3641a04af8e2d368facde6f5434a77d4a97410106b453f5976490d",
            "tag": "drone_sackpfeife",
            "raw_file": "drone_sackpfeife_luis_260864.mp3",
            "wav_file": "drone_sackpfeife_luis_260864.wav",
        },
        {
            "id": "32877",
            "user": "lonemonk",
            "title": "Bagpipe Drone - Solo 1.wav",
            "page_url": "https://freesound.org/people/lonemonk/sounds/32877/",
            "audio_url": "https://cdn.freesound.org/previews/32/32877_230160-hq.mp3",
            "license": "CC BY 4.0",
            "sha256": "44d1718dcb632e049f72c1818f7cbf76c30ccfc1238ac10a80e1f211d961eb46",
            "tag": "drone_solo1",
            "raw_file": "drone_solo1_lonemonk_32877.mp3",
            "wav_file": "drone_solo1_lonemonk_32877.wav",
        },
        {
            "id": "32878",
            "user": "lonemonk",
            "title": "Bagpipe Drone - Solo 2.wav",
            "page_url": "https://freesound.org/people/lonemonk/sounds/32878/",
            "audio_url": "https://cdn.freesound.org/previews/32/32878_230160-hq.mp3",
            "license": "CC BY 4.0",
            "sha256": "e6d571ee62789df5d860105fecefe8264d9d653b461f1cdc50c55d08a13b9557",
            "tag": "drone_solo2",
            "raw_file": "drone_solo2_lonemonk_32878.mp3",
            "wav_file": "drone_solo2_lonemonk_32878.wav",
        },
    ],
}


# ---------------------------------------------------------------------------
# Exact JAX twin of `mizmar._mizmar_reed_kernel` and `apply_radiation_chain`
# ---------------------------------------------------------------------------

def mizmar_reed_scan(
    delay,
    mouth,
    noise,
    turb,
    pole,
    refl_gain,
    zeta,
    cone: bool,
    radiation,
    rad_smooth_pole,
    reed_asym,
    *,
    return_raw_rad: bool = False,
    unroll: int = 1,
):
    """Exact JAX `lax.scan` twin of `mizmar._mizmar_reed_kernel` (<1e-10 RMS in f64)."""
    import jax
    import jax.numpy as jnp
    from soundbench.scripts.models.jax_fit.dsp import read_pow2

    dtype = delay.dtype
    size = 4096
    mask = jnp.int32(size - 1)
    zero = jnp.asarray(0.0, dtype)
    half = jnp.asarray(0.5, dtype)
    one = jnp.asarray(1.0, dtype)
    two = jnp.asarray(2.0, dtype)
    c094 = jnp.asarray(0.94, dtype)
    c072 = jnp.asarray(0.72, dtype)
    c045 = jnp.asarray(0.45, dtype)
    c055 = jnp.asarray(0.55, dtype)
    c025 = jnp.asarray(0.25, dtype)
    c019 = jnp.asarray(0.19, dtype)
    c010 = jnp.asarray(0.1, dtype)
    lo_init = jnp.asarray(-4.0, dtype)
    hi_init = jnp.asarray(4.0, dtype)

    dc_a = jnp.asarray(0.995 if cone else 0.999, dtype)
    dc_b = half * (one + dc_a)
    pole_d = jnp.asarray(pole, dtype)
    one_m_pole = one - pole_d
    refl_d = jnp.asarray(refl_gain, dtype)
    zeta_d = jnp.asarray(zeta, dtype)
    rad_d = jnp.asarray(radiation, dtype)
    rad_sp = jnp.asarray(rad_smooth_pole, dtype)
    one_m_rad = one - rad_sp
    inv_rad_norm = one / (one + c010 * rad_d)
    asym_d = jnp.asarray(reed_asym, dtype)
    sign = jnp.asarray(1.0 if cone else -1.0, dtype)

    def step(carry, inputs):
        bore, lp, hp, dc, prev, flow, i = carry
        d_i, m_i, n_i, t_i = inputs
        pos = i & mask

        returned = read_pow2(bore, pos, d_i, mask)
        lp_n = one_m_pole * returned + pole_d * lp
        incoming = sign * refl_d * lp_n

        m_pos = jnp.maximum(m_i, zero)
        gamma_base = c094 * jnp.tanh(m_pos / c094)
        flow_mod = jnp.minimum(flow, c025)
        gamma = jnp.maximum(gamma_base * (one + n_i + t_i * flow_mod / c019), zero)

        target = gamma - two * incoming
        lo = lo_init
        hi = hi_init
        for _ in range(20):
            dp = half * (lo + hi)
            adp = jnp.abs(dp)
            root = jnp.where(adp > zero, jnp.sqrt(jnp.where(adp > zero, adp, one)), zero)
            fl = jnp.where(
                dp >= zero,
                zeta_d * jnp.maximum(zero, one - dp) * root,
                -zeta_d * (one - dp) * root,
            )
            gt = (dp + fl) > target
            hi = jnp.where(gt, dp, hi)
            lo = jnp.where(gt, lo, dp)
        dp = half * (lo + hi)
        adp = jnp.abs(dp)
        root = jnp.where(adp > zero, jnp.sqrt(jnp.where(adp > zero, adp, one)), zero)
        flow_n = zeta_d * jnp.maximum(zero, one - dp) * root
        wave = gamma - dp - incoming

        dc_n = dc_b * (wave - prev) + dc_a * dc
        bore_n = bore.at[pos].set(dc_n)

        hp_n = one_m_rad * (returned - lp_n) + rad_sp * hp
        bite = gamma_base / c072
        rad_scale = c045 + c055 * (bite * bite)
        raw_rad = (returned + rad_d * rad_scale * hp_n) * inv_rad_norm
        out_i = raw_rad + (asym_d * bite) * (raw_rad * raw_rad)

        carry_n = (bore_n, lp_n, hp_n, dc_n, wave, flow_n, i + jnp.int32(1))
        if return_raw_rad:
            return carry_n, (raw_rad, returned)
        return carry_n, (out_i, returned)

    init = (jnp.zeros(size, dtype=dtype), zero, zero, zero, zero, zero, jnp.int32(0))
    _, (out, internal) = jax.lax.scan(step, init, (delay, mouth, noise, turb), unroll=unroll)
    return out, internal


def apply_radiation_chain_jax(
    raw,
    mouth,
    onset_env,
    air_noise,
    z_fft,
    nfft: int,
    *,
    bell_hp_hz,
    bell_hp_order: int,
    formants,
    lowpass_hz,
    breath_noise,
    p_ref,
    embouchure,
    sr: float = float(SR),
):
    """Differentiable JAX twin of `mizmar.apply_radiation_chain`."""
    import jax.numpy as jnp
    from soundbench.scripts.models import jax_fit as jf

    dtype = raw.dtype
    zero = jnp.asarray(0.0, dtype)
    one = jnp.asarray(1.0, dtype)
    H_pre = jf.butter1_hp_response(z_fft, jnp.minimum(bell_hp_hz, 0.45 * sr), sr) ** int(bell_hp_order)
    for hz, db, q in formants:
        H_pre = H_pre * jf.peaking_eq_response(z_fft, hz, db, q, sr)
    y = jf.apply_freq_response(raw, H_pre, nfft)

    m_pos = jnp.maximum(mouth, zero)
    m_ratio = m_pos / jnp.maximum(p_ref, jnp.asarray(0.1, dtype))
    emb_d = jnp.asarray(embouchure, dtype)
    has_emb = emb_d > jnp.asarray(1e-6, dtype)
    m_emb = jnp.where(
        has_emb,
        jnp.where(m_pos > zero, jnp.power(jnp.maximum(m_ratio, jnp.asarray(1e-12, dtype)), emb_d), zero),
        one,
    )
    y_scaled = y * m_emb
    H_br = jf.butter1_hp_response(z_fft, jnp.asarray(1200.0, dtype), sr)
    y_hi = jf.apply_freq_response(y_scaled, H_br, nfft)
    drive = jnp.clip(m_ratio - jnp.asarray(0.72, dtype), jnp.asarray(-0.45, dtype), jnp.asarray(0.65, dtype))
    y = jnp.where(has_emb, y_scaled + (jnp.asarray(1.35, dtype) * emb_d) * drive * y_hi, y)

    y = y + breath_noise * air_noise * (m_pos * m_emb) * (one + jnp.asarray(2.5, dtype) * onset_env)
    H_lp = jf.butter3_lp_response(z_fft, jnp.minimum(lowpass_hz, 0.45 * sr), sr)
    return jf.apply_freq_response(y, H_lp, nfft)


def verify_numba_jax_parity(cfg: dict[str, Any]) -> dict[str, float]:
    """Verify Numba CPU vs JAX twin parity in float64 (<1e-10 RMS) and float32 spectrum (<0.25 dB)."""
    import jax
    prev_x64 = bool(jax.config.jax_enable_x64)
    jax.config.update("jax_enable_x64", True)
    try:
        return _verify_numba_jax_parity_impl(cfg)
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


def _verify_numba_jax_parity_impl(cfg: dict[str, Any]) -> dict[str, float]:
    import jax.numpy as jnp

    rows = [dict(time=0.05, off=0.45, pitch=64, velocity=82)]
    lanes = mizmar.plan(rows, 0.55, cfg, bends=[dict(time=0.0, cents=-50.0)])
    n = len(lanes["mouth"])
    sr = int(cfg["sample_rate"])

    raw_n = wind_noise(rows, n, sr, int(cfg["seed"]), 0, 0)
    t_alpha = 1.0 - math.exp(-2.0 * math.pi * 600.0 / sr)
    mouth_noise = lfilter([t_alpha], [1.0, t_alpha - 1.0], raw_n) / math.sqrt(t_alpha / (2.0 - t_alpha))
    mel_noise = float(cfg["noise"]) * mouth_noise
    mel_turb = float(cfg["reed_turbulence"]) * wind_noise(rows, n, sr, int(cfg["seed"]), 0, 3)

    cone = cfg["bore_type"] == "conical"
    pole = float(cfg["loss_pole"])
    rad_pole = math.exp(-2.0 * math.pi * float(cfg["rad_smooth_hz"]) / sr)
    delay = mizmar.loop_delay_samples(lanes["sounding_hz"], sr, pole, cone, cfg["bore_correction"])

    arrs = (delay, lanes["mouth"], mel_noise, mel_turb)
    scalars = (pole, float(cfg["refl_gain"]), float(cfg["zeta"]), cone,
               float(cfg["radiation"]), rad_pole, float(cfg["reed_asym"]))

    cpu_raw, _ = mizmar._mizmar_reed_kernel(*arrs, *scalars)
    j64_raw, _ = mizmar_reed_scan(*[jnp.asarray(a, jnp.float64) for a in arrs], *scalars)
    j64_raw = np.asarray(j64_raw)
    f64_rms_rel = float(np.sqrt(np.mean((j64_raw - cpu_raw) ** 2)) / max(np.sqrt(np.mean(cpu_raw ** 2)), 1e-12))

    j32_raw, _ = mizmar_reed_scan(*[jnp.asarray(a, jnp.float32) for a in arrs], *scalars)
    j32_raw = np.asarray(j32_raw)
    seg_c, seg_j = cpu_raw[sr // 5:int(0.42 * sr)], j32_raw[sr // 5:int(0.42 * sr)]
    sc = 20.0 * np.log10(np.abs(np.fft.rfft(seg_c * np.hanning(len(seg_c)))) + 1e-9)
    sj = 20.0 * np.log10(np.abs(np.fft.rfft(seg_j * np.hanning(len(seg_j)))) + 1e-9)
    strong = sc > sc.max() - 40.0
    f32_spec_med_db = float(np.median(np.abs(sc[strong] - sj[strong])))

    air_sos = butter(2, [1400.0, 9500.0], btype="bandpass", fs=sr, output="sos")
    air_noise = sosfilt(air_sos, wind_noise(rows, n, sr, int(cfg["seed"]), 0, 8171, normal=True)) / math.sqrt(0.35)
    cpu_rad = mizmar.apply_radiation_chain(
        cpu_raw, lanes["mouth"], lanes["onset_env"], air_noise, sr,
        bell_hp_hz=float(cfg["bell_hp_hz"]), bell_hp_order=int(cfg["bell_hp_order"]),
        formants=cfg["formants"], lowpass_hz=float(cfg["lowpass_hz"]),
        breath_noise=float(cfg["breath_noise"]), p_ref=float(cfg["pressure"][1]),
        embouchure=float(cfg["embouchure"]),
    )
    nfft = 1 << math.ceil(math.log2(n + 8192))
    freqs_fft = jnp.fft.rfftfreq(nfft, 1.0 / sr).astype(jnp.float64)
    z_fft = jnp.exp(-2j * jnp.pi * freqs_fft / sr)
    jax_rad = np.asarray(apply_radiation_chain_jax(
        jnp.asarray(j64_raw, jnp.float64), jnp.asarray(lanes["mouth"], jnp.float64),
        jnp.asarray(lanes["onset_env"], jnp.float64), jnp.asarray(air_noise, jnp.float64),
        z_fft, nfft,
        bell_hp_hz=jnp.float64(cfg["bell_hp_hz"]), bell_hp_order=int(cfg["bell_hp_order"]),
        formants=[(jnp.float64(h), jnp.float64(d), jnp.float64(q)) for h, d, q in cfg["formants"]],
        lowpass_hz=jnp.float64(cfg["lowpass_hz"]), breath_noise=jnp.float64(cfg["breath_noise"]),
        p_ref=jnp.float64(cfg["pressure"][1]), embouchure=jnp.float64(cfg["embouchure"]), sr=float(sr),
    ))
    rad_rms_rel = float(np.sqrt(np.mean((jax_rad - cpu_rad) ** 2)) / max(np.sqrt(np.mean(cpu_rad ** 2)), 1e-12))

    out = dict(
        f64_rms_rel_err=f64_rms_rel,
        f32_spec_median_db=f32_spec_med_db,
        radiation_f64_rms_rel_err=rad_rms_rel,
    )

    if float(cfg["drone_gain"]) > 0.0:
        d_pole = float(cfg["drone_loss_pole"])
        d_delay = mizmar.loop_delay_samples(lanes["drone_hz"], sr, d_pole, False, cfg["drone_bore_correction"])
        d_noise = float(cfg["noise"]) * lfilter([t_alpha], [1.0, t_alpha - 1.0], wind_noise(rows, n, sr, int(cfg["seed"]), 0, 2)) / math.sqrt(t_alpha / (2.0 - t_alpha))
        d_turb = float(cfg["reed_turbulence"]) * wind_noise(rows, n, sr, int(cfg["seed"]), 0, 4)
        d_arrs = (d_delay, lanes["drone_mouth"], d_noise, d_turb)
        d_scalars = (d_pole, float(cfg["drone_refl_gain"]), float(cfg["drone_zeta"]), False,
                     float(cfg["drone_radiation"]), rad_pole, float(cfg["drone_reed_asym"]))
        cpu_d, _ = mizmar._mizmar_reed_kernel(*d_arrs, *d_scalars)
        j64_d, _ = mizmar_reed_scan(*[jnp.asarray(a, jnp.float64) for a in d_arrs], *d_scalars)
        j64_d = np.asarray(j64_d)
        out["drone_f64_rms_rel_err"] = float(np.sqrt(np.mean((j64_d - cpu_d) ** 2)) / max(np.sqrt(np.mean(cpu_d ** 2)), 1e-12))
    return out


# ---------------------------------------------------------------------------
# Audio sourcing & octave-guarded note/drone dataset extraction
# ---------------------------------------------------------------------------

def third_oct_db(x: np.ndarray, sr: int = SR, *, fmin_norm_hz: float | None = None) -> np.ndarray:
    """Level-normalized 1/3-octave band levels (dB re active band power) from 100 Hz to 10 kHz."""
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
    norm_mask = (THIRD_OCT_HZ >= fmin_norm_hz) if fmin_norm_hz is not None else np.ones(len(arr), dtype=bool)
    tot = 10.0 * math.log10(float(np.sum(10.0 ** (arr[norm_mask] / 10.0))) + 1e-20)
    return arr - tot


def active_third_oct_rmse(real_toct: Sequence[float], model_toct: Sequence[float], f0: float) -> float:
    """1/3-octave RMSE over bands `fc >= 0.85 * f0` (re-normalized above `0.85 * f0`, active `> -48 dB`)."""
    r = np.asarray(real_toct, dtype=np.float64)
    m = np.asarray(model_toct, dtype=np.float64)
    f_ok = THIRD_OCT_HZ >= 0.85 * f0
    if not np.any(f_ok):
        f_ok = np.ones(len(r), dtype=bool)
    r_n = r - 10.0 * math.log10(float(np.sum(10.0 ** (r[f_ok] / 10.0))) + 1e-20)
    m_n = m - 10.0 * math.log10(float(np.sum(10.0 ** (m[f_ok] / 10.0))) + 1e-20)
    act = f_ok & (np.maximum(r_n, m_n) > -48.0)
    use = act if np.any(act) else f_ok
    return float(np.sqrt(np.mean((r_n[use] - m_n[use]) ** 2)))


def measure_acoustic_note(
    seg_y: np.ndarray,
    interior: np.ndarray,
    f0_guess: float,
    sr: int = SR,
    *,
    is_cylindrical: bool = False,
) -> dict[str, Any] | None:
    """Exact pitch (harmonic-comb refined) + harmonic, active 1/3-oct, HNR, and odd/even features."""
    if len(interior) < 2048:
        return None
    nfft = 65536
    spec = np.abs(np.fft.rfft(interior * np.hanning(len(interior)), nfft))
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    df = freqs[1]

    def refine(f_init: float):
        cents = np.arange(-85.0, 85.5, 0.5)
        cands = f_init * (2.0 ** (cents / 1200.0))
        h_wts = np.array([1.2, 0.5, 1.2, 0.5, 1.0, 0.4]) if is_cylindrical else np.array([1.0, 1.0, 1.0, 0.9, 0.8, 0.7])
        score = (np.interp(cands[:, None] * np.arange(1, 7), freqs, spec) * h_wts[None, :]).sum(axis=1)
        f_best = float(cands[int(np.argmax(score))])

        def pk(f_q: float) -> float:
            idx = int(round(f_q / df))
            w = max(3, int(0.036 * f_best / df))
            return float(spec[max(0, idx - w):min(len(spec), idx + w + 1)].max())

        pks = np.array([pk(h * f_best) for h in range(1, 17)], dtype=np.float64)
        return f_best, pks

    f1, p1 = refine(f0_guess)
    if p1[0] < 0.20 * p1[1] and (p1[0] + p1[2]) < 0.22 * (p1[1] + p1[3]):
        f1, p1 = refine(2.0 * f1)

    f0 = f1
    count = min(16, int(10500.0 / f0))
    if count < 4:
        return None
    pks = p1[:count]
    band = (freqs >= 0.75 * f0) & (freqs <= min(6.5 * f0, 12000.0))
    floor_med = float(np.median(spec[band])) + 1e-15
    top_hnr = 20.0 * math.log10((float(pks[:min(6, count)].max()) + 1e-15) / floor_med)
    if top_hnr < 13.0:
        return None

    S = spec * spec
    harm_e = 0.0
    for h in range(1, count + 1):
        fh = h * f0
        bw = max(3, int(0.042 * fh / df))
        ci = int(round(fh / df))
        harm_e += float(S[max(0, ci - bw):min(len(S), ci + bw + 1)].sum())

    tot_e = float(S[(freqs >= 0.80 * f0) & (freqs <= 11000.0)].sum()) + 1e-20
    hnr_db = 10.0 * math.log10(harm_e / max(tot_e - harm_e, 1e-20))

    h_pow_db = 10.0 * math.log10(float(np.sum(pks * pks)) + 1e-30)
    h_db = np.maximum(20.0 * np.log10(pks + 1e-15) - h_pow_db, FLOOR)

    odd_e = float(np.sum(pks[0:min(6, count):2] ** 2)) + 1e-30
    even_e = float(np.sum(pks[1:min(6, count):2] ** 2)) + 1e-30
    odd_even_db = 10.0 * math.log10(odd_e / even_e)
    centroid_hz = float(np.sum(freqs * S) / (np.sum(S) + 1e-20))

    steady_db = 20.0 * math.log10(np.sqrt(np.mean(interior ** 2)) + 1e-12)
    midi_exact = 69.0 + 12.0 * math.log2(f0 / 440.0)
    toct_active = third_oct_db(interior, sr, fmin_norm_hz=0.85 * f0)
    toct_full = third_oct_db(interior, sr, fmin_norm_hz=None)
    return dict(
        f0=round(f0, 2),
        midi_exact=round(midi_exact, 3),
        pitch=int(round(midi_exact)),
        harmonics_db=[round(float(v), 2) for v in h_db],
        third_oct_db=[round(float(v), 2) for v in toct_active],
        third_oct_full_db=[round(float(v), 2) for v in toct_full],
        hnr_db=round(float(hnr_db), 2),
        odd_even_db=round(float(odd_even_db), 2),
        centroid_hz=round(centroid_hz, 1),
        rms_db=round(float(steady_db), 2),
    )


def _load_staged_source(src: dict[str, str], work_dir: Path) -> tuple[np.ndarray, str]:
    """Load staged 48 kHz WAV from `WORK_DIR/wav/` (decoding or fetching `raw/` only if absent)."""
    raw_dir = work_dir / "raw"
    wav_dir = work_dir / "wav"
    raw_dir.mkdir(parents=True, exist_ok=True)
    wav_dir.mkdir(parents=True, exist_ok=True)

    raw_path = raw_dir / src["raw_file"]
    wav_path = wav_dir / src["wav_file"]

    if not raw_path.exists() or raw_path.stat().st_size < 10_000:
        subprocess.run(["curl", "-4", "-sSL", "--max-time", "120", "-o", str(raw_path), src["audio_url"]], check=True)
    digest = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    if src["sha256"] and not digest.startswith(src["sha256"]):
        raise ValueError(f"SHA-256 mismatch for {raw_path.name}: got {digest}, expected {src['sha256']}")

    if not wav_path.exists():
        x, orig_sr = sf.read(raw_path, always_2d=True)
        y = x.mean(axis=1)
        if orig_sr != SR:
            g = math.gcd(orig_sr, SR)
            y = resample_poly(y, SR // g, orig_sr // g)
        sf.write(wav_path, y.astype(np.float32), SR, subtype="FLOAT")
    else:
        x, orig_sr = sf.read(wav_path, always_2d=True)
        y = x.mean(axis=1)
        if orig_sr != SR:
            g = math.gcd(orig_sr, SR)
            y = resample_poly(y, SR // g, orig_sr // g)
    return y.astype(np.float64), digest


def extract_melody_dataset(
    preset_name: str,
    work_dir: Path,
    compass: Sequence[int],
) -> tuple[list[dict], list[dict], dict[str, str]]:
    """Extract clean steady notes from staged recordings with stratified >=30% pitch holdout."""
    sources = SOURCES[preset_name]
    clip_dir = work_dir / f"clips_{preset_name}"
    clip_dir.mkdir(parents=True, exist_ok=True)
    low, high = int(compass[0]), int(compass[1])
    is_cyl = preset_name == "arghul"

    with ThreadPoolExecutor(4) as ex:
        loaded = list(ex.map(lambda s: _load_staged_source(s, work_dir), sources))

    sha_map: dict[str, str] = {}
    all_notes: list[dict[str, Any]] = []

    for src, (y, digest) in zip(sources, loaded):
        sha_map[src["id"]] = digest
        y24 = resample_poly(y, 1, 2)
        fmin_hz = 130.0 if is_cyl else 155.0
        fmax_hz = 950.0 if is_cyl else 1400.0
        f0_tr, voiced, _ = librosa.pyin(y24, fmin=fmin_hz, fmax=fmax_hz, sr=24000, frame_length=2048, hop_length=240)
        hop = 480
        nf = min(len(f0_tr), len(y) // hop)
        f0_tr = f0_tr[:nf]
        voiced = voiced[:nf] & np.isfinite(f0_tr)
        rms_db = np.array([20.0 * math.log10(np.sqrt(np.mean(y[k * hop:(k + 1) * hop] ** 2)) + 1e-12) for k in range(nf)])
        top_db = float(np.percentile(rms_db, 98))
        midi_f = np.where(voiced, 69.0 + 12.0 * np.log2(np.maximum(f0_tr, 1.0) / 440.0), np.nan)

        min_dur = 0.20 if src["tag"] in ("zurna_cdrk", "suona_jiemo") else 0.22
        max_std_c = 48.0 if not is_cyl else 38.0
        i = 0
        count_src = 0
        while i < nf:
            if not voiced[i] or rms_db[i] < top_db - 24.0:
                i += 1
                continue
            j = i + 1
            vals = [midi_f[i]]
            while j < nf and voiced[j] and rms_db[j] > top_db - 26.0:
                if abs(midi_f[j] - np.median(vals[-8:])) > 0.50:
                    break
                vals.append(midi_f[j])
                j += 1
            dur = (j - i) * 0.01
            if dur >= min_dur:
                core = vals[2:-2] if len(vals) > 8 else vals[1:-1]
                if len(core) >= 5 and float(np.std(core)) * 100.0 < max_std_c:
                    s0 = max(0, (i - 10) * hop)
                    s1 = min(len(y), (j + 10) * hop)
                    seg_y = y[s0:s1]
                    a_i = i + max(3, int(0.14 * (j - i)))
                    b_i = j - max(2, int(0.12 * (j - i)))
                    if b_i - a_i >= 12:
                        interior = y[a_i * hop:b_i * hop]
                        f0_g = 440.0 * (2.0 ** ((float(np.median(core)) - 69.0) / 12.0))
                        m = measure_acoustic_note(seg_y, interior, f0_g, SR, is_cylindrical=is_cyl)
                        if m is not None and low <= m["pitch"] <= high and m["hnr_db"] >= 7.0:
                            clip_name = f"{src['tag']}_{count_src:03d}_m{m['pitch']}_{int(round(m['f0']))}hz.wav"
                            sf.write(clip_dir / clip_name, seg_y.astype(np.float32), SR, subtype="FLOAT")
                            m.update(
                                source_id=src["id"], source_tag=src["tag"], clip=str(clip_dir / clip_name),
                                t0=round(i * 0.01, 2), t1=round(j * 0.01, 2), dur_s=round(dur, 2),
                                int_a_s=round((a_i * hop - s0) / SR, 3), int_b_s=round((b_i * hop - s0) / SR, 3),
                            )
                            all_notes.append(m)
                            count_src += 1
            i = j

    by_pitch: dict[int, list[dict]] = {}
    for row in all_notes:
        by_pitch.setdefault(row["pitch"], []).append(row)

    primary_tags = {"mizmar_cairo", "zourna_cormi", "zurna_cdrk", "zurna_alger", "duduk_180004", "duduk_183454", "duduk_184267"}
    curated: list[dict] = []
    for p in sorted(by_pitch):
        pool = [r for r in by_pitch[p] if r["source_tag"] in primary_tags] or by_pitch[p]
        best = sorted(pool, key=lambda r: min(r["dur_s"], 1.4) + 0.08 * r["hnr_db"], reverse=True)[:2]
        curated.extend(best)

    uniq_pitches = sorted({r["pitch"] for r in curated})
    if len(uniq_pitches) < 3:
        raise RuntimeError(f"[{preset_name}] insufficient extracted pitches ({len(uniq_pitches)}); check staged audio")

    # Strictly disjoint pitch holdout: hold out >=33% of unique pitches spanning low/mid/high.
    held_pitches = {p for idx, p in enumerate(uniq_pitches) if idx % 3 == 1}
    if len(held_pitches) < max(2, math.ceil(0.30 * len(uniq_pitches))):
        for p in uniq_pitches[::-1]:
            if p not in held_pitches and len(held_pitches) < len(uniq_pitches) - 2:
                held_pitches.add(p)
            if len(held_pitches) >= math.ceil(0.30 * len(uniq_pitches)):
                break

    train = [r for r in curated if r["pitch"] not in held_pitches]
    held = [r for r in curated if r["pitch"] in held_pitches]

    if len(train) > 20:
        idxs = np.linspace(0, len(train) - 1, 20).round().astype(int)
        train = [train[i] for i in sorted(set(idxs))]

    print(
        f"[{preset_name}] extracted {len(all_notes)} raw -> {len(curated)} curated across "
        f"{len(uniq_pitches)} unique pitches ({min(uniq_pitches)}..{max(uniq_pitches)}); "
        f"train={len(train)} ({len(uniq_pitches)-len(held_pitches)}p), "
        f"held={len(held)} ({len(held_pitches)}p: {sorted(held_pitches)})",
        flush=True,
    )
    return train, held, sha_map


def extract_drone_dataset(work_dir: Path) -> tuple[list[dict], list[dict], dict[str, str]]:
    """Extract steady cylindrical single-reed drone clips (disjoint train vs held-out)."""
    sources = SOURCES["arghul_drone"]
    clip_dir = work_dir / "clips_arghul_drone"
    clip_dir.mkdir(parents=True, exist_ok=True)
    sha_map: dict[str, str] = {}
    train_clips: list[dict] = []
    held_clips: list[dict] = []

    for src in sources:
        y, digest = _load_staged_source(src, work_dir)
        sha_map[src["id"]] = digest
        dur_tot = len(y) / float(SR)

        if src["tag"] == "drone_sackpfeife" and dur_tot > 45.0:
            windows = [(4.0, 5.2, False), (16.0, 17.2, False), (28.0, 29.2, False),
                       (44.0, 45.2, True), (52.0, 53.2, True)]
        elif src["tag"] == "drone_solo1":
            t0 = max(0.25, 0.15 * dur_tot)
            windows = [(t0, min(dur_tot - 0.15, t0 + 1.2), False)]
        else:
            t0 = max(0.25, 0.15 * dur_tot)
            windows = [(t0, min(dur_tot - 0.15, t0 + 1.2), True)]

        for k, (t0, t1, is_held) in enumerate(windows):
            seg = y[round(t0 * SR):round(t1 * SR)]
            if len(seg) < round(0.6 * SR):
                continue
            seg24 = resample_poly(seg, 1, 2)
            f0_tr, voiced, _ = librosa.pyin(seg24, fmin=65.0, fmax=360.0, sr=24000, frame_length=2048, hop_length=240)
            valid = f0_tr[voiced & np.isfinite(f0_tr)]
            f0_g = float(np.median(valid)) if len(valid) else 146.8
            interior = seg[round(0.1 * len(seg)):round(0.9 * len(seg))]
            m = measure_acoustic_note(seg, interior, f0_g, SR, is_cylindrical=True)
            if m is None or not (36 <= m["pitch"] <= 72):
                continue
            clip_name = f"{src['tag']}_{k:02d}_m{m['pitch']}_{int(round(m['f0']))}hz.wav"
            sf.write(clip_dir / clip_name, seg.astype(np.float32), SR, subtype="FLOAT")
            m.update(
                source_id=src["id"], source_tag=src["tag"], clip=str(clip_dir / clip_name),
                dur_s=round(len(seg) / float(SR), 2),
                int_a_s=round(0.1 * len(seg) / float(SR), 3),
                int_b_s=round(0.9 * len(seg) / float(SR), 3),
            )
            (held_clips if is_held else train_clips).append(m)

    print(
        f"[arghul_drone] train={len(train_clips)} clips, held={len(held_clips)} clips "
        f"(pitches: {[r['pitch'] for r in train_clips]} / {[r['pitch'] for r in held_clips]})",
        flush=True,
    )
    return train_clips, held_clips, sha_map


# ---------------------------------------------------------------------------
# GPU acoustic measurement & Stage 1 / Stage 2 fitting
# ---------------------------------------------------------------------------

def _melody_stage1_space(is_cyl: bool) -> list[tuple[str, float, float, bool]]:
    """Physically grounded bounded search space for Stage 1 Sobol/DE/CMA-ES."""
    if is_cyl:
        return [
            ("zeta", 0.24, 0.78, False),
            ("loss_pole", 0.35, 0.84, False),
            ("refl_gain", 0.86, 0.985, False),
            ("radiation", 0.35, 5.5, True),
            ("rad_smooth_hz", 2000.0, 9000.0, True),
            ("reed_asym", 0.04, 0.42, False),
            ("pressure.0", 0.66, 0.92, False),
            ("pressure.1", 1.00, 1.55, False),
            ("pressure_slope", -0.12, 0.12, False),
            ("embouchure", 0.28, 0.90, False),
            ("noise", 0.004, 0.045, True),
            ("reed_turbulence", 0.05, 0.55, True),
            ("breath_noise", 0.001, 0.035, True),
            ("bell_hp_hz", 65.0, 260.0, True),
            ("formants.0.0", 350.0, 1100.0, True),
            ("formants.0.1", -5.0, 9.0, False),
            ("formants.0.2", 0.65, 2.6, False),
            ("formants.1.0", 1050.0, 2500.0, True),
            ("formants.1.1", -5.0, 9.0, False),
            ("formants.1.2", 0.65, 2.6, False),
            ("formants.2.0", 2200.0, 5000.0, True),
            ("formants.2.1", -8.0, 8.0, False),
            ("formants.2.2", 0.65, 2.8, False),
            ("lowpass_hz", 2400.0, 7200.0, True),
        ]
    # Conical double-reed shawm: flared-bell HP cutoff + 3 strictly separated nasal formant bands
    # covering lower body (0.8-1.65 kHz), nasal peak (2.0-3.4 kHz), and upper shimmer (3.6-5.6 kHz).
    return [
        ("zeta", 0.26, 0.76, False),
        ("loss_pole", 0.22, 0.62, False),
        ("refl_gain", 0.88, 0.985, False),
        ("radiation", 1.2, 7.2, True),
        ("rad_smooth_hz", 2600.0, 9500.0, True),
        ("reed_asym", 0.12, 0.72, False),
        ("pressure.0", 0.64, 0.84, False),
        ("pressure.1", 1.12, 1.55, False),
        ("pressure_slope", -0.10, 0.10, False),
        ("embouchure", 0.35, 0.95, False),
        ("noise", 0.004, 0.040, True),
        ("reed_turbulence", 0.05, 0.50, True),
        ("breath_noise", 0.001, 0.030, True),
        ("bell_hp_hz", 450.0, 1450.0, True),
        ("formants.0.0", 800.0, 1650.0, True),
        ("formants.0.1", -6.0, 8.0, False),
        ("formants.0.2", 0.65, 2.4, False),
        ("formants.1.0", 2000.0, 3400.0, True),
        ("formants.1.1", 0.0, 12.0, False),
        ("formants.1.2", 0.65, 2.4, False),
        ("formants.2.0", 3600.0, 5600.0, True),
        ("formants.2.1", 0.0, 11.0, False),
        ("formants.2.2", 0.65, 2.6, False),
        ("lowpass_hz", 6200.0, 12500.0, True),
    ]


def _get_nested(cfg: dict[str, Any], path: str) -> float:
    parts = path.split(".")
    cur: Any = cfg
    for part in parts:
        cur = cur[int(part)] if part.isdigit() else cur[part]
    return float(cur)


def _set_nested(cfg: dict[str, Any], path: str, val: float) -> None:
    parts = path.split(".")
    cur: Any = cfg
    for part in parts[:-1]:
        cur = cur[int(part)] if part.isdigit() else cur[part]
    last = parts[-1]
    if last.isdigit():
        cur[int(last)] = val
    else:
        cur[last] = val


def _encode_space(cfg: dict[str, Any], space: list[tuple[str, float, float, bool]]) -> np.ndarray:
    vals = []
    for name, lo, hi, is_log in space:
        v = float(np.clip(_get_nested(cfg, name), lo, hi))
        vals.append(math.log(v) if is_log else v)
    return np.asarray(vals, dtype=np.float64)


def _decode_space(x: np.ndarray, base: dict[str, Any], space: list[tuple[str, float, float, bool]]) -> dict[str, Any]:
    cfg = copy.deepcopy(base)
    for (name, lo, hi, is_log), v in zip(space, x):
        val = float(np.clip(math.exp(float(v)) if is_log else float(v), lo, hi))
        _set_nested(cfg, name, val)
    min_span = 0.25 if cfg["bore_type"] == "cylindrical" else 0.35
    if cfg["pressure"][1] < cfg["pressure"][0] + min_span:
        cfg["pressure"][1] = min(1.80, cfg["pressure"][0] + min_span)
    return cfg


def _bounds_space(space: list[tuple[str, float, float, bool]]) -> np.ndarray:
    return np.array(
        [[math.log(lo), math.log(hi)] if is_log else [lo, hi] for _, lo, hi, is_log in space],
        dtype=np.float64,
    )


def _gpu_measure_note(audio, expected_hz, on_i: int, off_i: int, toct_masks, toct_hz, is_cyl: bool):
    """Vectorized GPU acoustic measurement matching `measure_acoustic_note` (active `f >= 0.85 * f0`)."""
    import jax.numpy as jnp

    a = on_i + round(0.18 * SR)
    b = off_i - round(0.04 * SR)
    seg = audio[a:b]
    seg_len = seg.shape[0]
    rms = jnp.sqrt(jnp.mean(seg * seg) + 1e-20)
    rms_db = 20.0 * jnp.log10(rms)
    finite_ok = jnp.all(jnp.isfinite(audio)) & (rms_db > -75.0) & (rms_db < 40.0)

    nfft = 32768
    win = jnp.hanning(seg_len).astype(jnp.float32)
    spec = jnp.abs(jnp.fft.rfft(seg * win, n=nfft))
    freqs = jnp.fft.rfftfreq(nfft, 1.0 / SR).astype(jnp.float32)
    bin_hz = SR / float(nfft)
    S = spec * spec

    cents_grid = jnp.linspace(-95.0, 95.0, 191, dtype=jnp.float32)
    cands = expected_hz * jnp.exp2(cents_grid / 1200.0)
    h_idx = jnp.arange(1, 7, dtype=jnp.float32)
    h_wts = jnp.array([1.2, 0.5, 1.2, 0.5, 1.0, 0.4] if is_cyl else [1.0, 1.0, 1.0, 0.9, 0.8, 0.7], jnp.float32)
    bin_pos = jnp.clip(cands[:, None] * h_idx[None, :] / bin_hz, 0.0, nfft // 2 - 2)
    b0 = jnp.floor(bin_pos).astype(jnp.int32)
    bf = bin_pos - b0.astype(jnp.float32)
    vals = (spec[b0] * (1.0 - bf) + spec[b0 + 1] * bf) * h_wts[None, :]
    best_c = jnp.argmax(jnp.sum(vals, axis=-1))
    f0 = cands[best_c]
    cents = cents_grid[best_c]

    h_nums = jnp.arange(1, 17, dtype=jnp.float32)
    h_freqs = h_nums * f0
    h_valid = h_freqs < 10500.0
    offsets = jnp.arange(-16, 17, dtype=jnp.int32)
    half_w = jnp.maximum(2.0, 0.038 * f0 / bin_hz)
    centers = jnp.round(h_freqs / bin_hz).astype(jnp.int32)
    idx_mat = jnp.clip(centers[:, None] + offsets[None, :], 0, nfft // 2)
    in_w = jnp.abs(offsets[None, :].astype(jnp.float32)) <= half_w
    peaks = jnp.where(h_valid, jnp.max(jnp.where(in_w, spec[idx_mat], 0.0), axis=-1), 0.0)

    sub_mask = (freqs >= jnp.maximum(50.0, 0.30 * f0)) & (freqs <= 0.80 * f0)
    sub_max = jnp.max(jnp.where(sub_mask, spec, 0.0))
    top_pk = jnp.max(peaks[:6])
    band_m = (freqs >= 0.75 * f0) & (freqs <= jnp.minimum(6.5 * f0, 12000.0))
    floor_med = jnp.nanmedian(jnp.where(band_m, spec, jnp.nan))
    top_hnr = 20.0 * jnp.log10((top_pk + 1e-15) / (floor_med + 1e-15))
    spoke_ok = finite_ok & (top_hnr >= 13.0) & (sub_max <= 0.85 * top_pk) & (jnp.abs(cents) <= 65.0)

    h_pow_db = 10.0 * jnp.log10(jnp.sum(peaks * peaks) + 1e-30)
    h_db = jnp.maximum(20.0 * jnp.log10(peaks + 1e-15) - h_pow_db, FLOOR)

    odd_e = jnp.sum(peaks[0:6:2] ** 2) + 1e-30
    even_e = jnp.sum(peaks[1:6:2] ** 2) + 1e-30
    odd_even_db = 10.0 * jnp.log10(odd_e / even_e)

    h_energy_per = jnp.sum(jnp.where(in_w & h_valid[:, None], S[idx_mat], 0.0), axis=-1)
    harm_e = jnp.sum(h_energy_per)
    tot_e = jnp.sum(jnp.where((freqs >= 0.80 * f0) & (freqs <= 11000.0), S, 0.0)) + 1e-20
    hnr_db = 10.0 * jnp.log10(harm_e / jnp.maximum(tot_e - harm_e, 1e-20) + 1e-12)

    band_e = toct_masks @ S
    f_ok = toct_hz >= 0.85 * expected_hz
    active_tot = jnp.sum(jnp.where(f_ok, band_e, 0.0)) + 1e-20
    toct_db = 10.0 * jnp.log10(band_e / active_tot + 1e-12)
    centroid = jnp.sum(freqs * S) / (jnp.sum(S) + 1e-20)
    return spoke_ok, cents, h_db, toct_db, hnr_db, odd_even_db, rms_db, centroid


def _build_toct_masks(nfft: int = 32768):
    import jax.numpy as jnp
    f_meas = np.fft.rfftfreq(nfft, 1.0 / SR)
    masks = [((f_meas >= fc / (2.0 ** (1.0 / 6.0))) & (f_meas < fc * (2.0 ** (1.0 / 6.0)))).astype(np.float32)
             for fc in THIRD_OCT_HZ]
    return jnp.asarray(np.stack(masks), jnp.float32)


def _precompute_melody_tensors(train_notes: list[dict], base_cfg: dict[str, Any]):
    """Build fixed per-note tensors for training notes + 18 full-compass dynamic probes."""
    import jax.numpy as jnp

    note_s = 0.62
    n = round(note_s * SR)
    t = np.arange(n, dtype=np.float32) / SR
    on_i = round(0.04 * SR)
    off_i = round(0.54 * SR)
    age = np.maximum(0.0, t - 0.04).astype(np.float32)
    rel_s = float(base_cfg["release_s"])
    fall = np.maximum(0.0, t - 0.54).astype(np.float32)
    active = ((t >= 0.04) & (t < 0.54 + rel_s)).astype(np.float32)
    rel_env = np.where(fall > 0.0, np.exp(-fall / max(rel_s / 4.5, 0.005)), 1.0).astype(np.float32) * active
    atk_env = (1.0 - np.exp(-age / max(float(base_cfg["attack_s"]), 0.005))).astype(np.float32) * rel_env
    onset_env = (np.exp(-age / 0.015) * active).astype(np.float32)

    low, high = int(base_cfg["compass"][0]), int(base_cfg["compass"][1])
    probe_pitches = sorted({int(round(p)) for p in np.linspace(low, high, 6)})
    probes = [dict(pitch=p, f0=440.0 * (2.0 ** ((p - 69.0) / 12.0)), vel=v, is_real=False)
              for p in probe_pitches for v in (32, 76, 112)]

    items = [dict(r, vel=82, is_real=True) for r in train_notes] + probes
    t_alpha = 1.0 - math.exp(-2.0 * math.pi * 600.0 / SR)
    t_norm = math.sqrt(t_alpha / (2.0 - t_alpha))
    air_sos = butter(2, [1400.0, 9500.0], btype="bandpass", fs=SR, output="sos")

    f0s, vels = [], []
    m_noises, t_noises, a_noises = [], [], []
    tgt_h = np.full((len(items), 16), FLOOR, dtype=np.float32)
    tgt_h_mask = np.zeros((len(items), 16), dtype=np.float32)
    tgt_toct = np.full((len(items), len(THIRD_OCT_HZ)), -60.0, dtype=np.float32)
    tgt_hnr = np.zeros(len(items), dtype=np.float32)
    tgt_oe = np.zeros(len(items), dtype=np.float32)

    for idx, it in enumerate(items):
        p = int(it["pitch"])
        rows = [dict(time=0.04, off=0.54, pitch=p, velocity=it["vel"])]
        rn = wind_noise(rows, n, SR, int(base_cfg["seed"]) + idx, 0, 0)
        mn = (lfilter([t_alpha], [1.0, t_alpha - 1.0], rn) / t_norm).astype(np.float32)
        tn = wind_noise(rows, n, SR, int(base_cfg["seed"]) + idx, 0, 3).astype(np.float32)
        an = (sosfilt(air_sos, wind_noise(rows, n, SR, int(base_cfg["seed"]) + idx, 0, 8171, normal=True)) / math.sqrt(0.35)).astype(np.float32)
        f0s.append(float(it["f0"]))
        vels.append(float(it["vel"]) / 127.0)
        m_noises.append(mn)
        t_noises.append(tn)
        a_noises.append(an)
        if it["is_real"]:
            hs = it["harmonics_db"][:16]
            tgt_h[idx, :len(hs)] = np.maximum(np.asarray(hs, np.float32), FLOOR)
            tgt_h_mask[idx, :len(hs)] = 1.0
            tgt_toct[idx] = np.asarray(it["third_oct_db"], np.float32)
            tgt_hnr[idx] = float(it["hnr_db"])
            tgt_oe[idx] = float(it["odd_even_db"])

    f0_arr = np.asarray(f0s, np.float32)
    toct_f_ok = (THIRD_OCT_HZ[None, :] >= 0.85 * f0_arr[:, None]).astype(np.float32)

    return dict(
        n=n, on_i=on_i, off_i=off_i, n_real=len(train_notes), n_probes=len(probes),
        f_low=float(440.0 * (2.0 ** ((low - 69.0) / 12.0))),
        f_high=float(440.0 * (2.0 ** ((high - 69.0) / 12.0))),
        atk_env=jnp.asarray(atk_env), onset_env=jnp.asarray(onset_env),
        f0=jnp.asarray(f0_arr), vel_frac=jnp.asarray(vels, jnp.float32),
        m_noise=jnp.asarray(np.stack(m_noises)), t_noise=jnp.asarray(np.stack(t_noises)),
        a_noise=jnp.asarray(np.stack(a_noises)),
        tgt_h=jnp.asarray(tgt_h), tgt_h_mask=jnp.asarray(tgt_h_mask),
        tgt_toct=jnp.asarray(tgt_toct), toct_f_ok=jnp.asarray(toct_f_ok),
        tgt_hnr=jnp.asarray(tgt_hnr), tgt_oe=jnp.asarray(tgt_oe),
    )


def fit_melody_gpu(
    preset_name: str,
    train_notes: list[dict],
    base_cfg: dict[str, Any],
    *,
    sobol_samples: int = 192,
    de_pop: int = 48,
    de_gens: int = 28,
    cma_pop: int = 32,
    cma_gens: int = 28,
    grad_steps: int = 300,
    seed: int = 7,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Two-stage GPU fit for mizmar/default or mizmar/arghul melody pipe."""
    import jax
    import jax.numpy as jnp
    from soundbench.scripts.models import jax_fit as jf

    cone = base_cfg["bore_type"] == "conical"
    is_cyl = not cone
    space = _melody_stage1_space(is_cyl)
    data = _precompute_melody_tensors(train_notes, base_cfg)
    n = data["n"]
    nfft = 1 << math.ceil(math.log2(n + 4096))
    freqs_fft = jnp.fft.rfftfreq(nfft, 1.0 / SR).astype(jnp.float32)
    z_fft = jnp.exp(-2j * jnp.pi * freqs_fft / SR)
    toct_masks = _build_toct_masks(32768)
    toct_hz = jnp.asarray(THIRD_OCT_HZ, jnp.float32)

    m_alpha = 1.0 - math.exp(-1.0 / (0.0015 * SR))
    H_smooth = m_alpha / (1.0 + (m_alpha - 1.0) * z_fft)
    dc_a = 0.995 if cone else 0.999
    dc_b_arr = jnp.array([1.0, -1.0], dtype=jnp.float32)
    dc_a_arr = jnp.array([1.0, -dc_a], dtype=jnp.float32)
    hp_order = int(base_cfg["bell_hp_order"])

    def eval_one_candidate(x):
        zeta = x[0]
        loss_pole = x[1]
        refl_gain = x[2]
        radiation = jnp.exp(x[3])
        rad_smooth_hz = jnp.exp(x[4])
        reed_asym = x[5]
        p0 = x[6]
        p1 = jnp.maximum(x[7], p0 + (0.25 if is_cyl else 0.35))
        p_slope = x[8]
        embouchure = x[9]
        noise_g = jnp.exp(x[10])
        turb_g = jnp.exp(x[11])
        breath_g = jnp.exp(x[12])
        bell_hp_hz = jnp.exp(x[13])
        f0_hz, f0_db, f0_q = jnp.exp(x[14]), x[15], x[16]
        f1_hz, f1_db, f1_q = jnp.exp(x[17]), x[18], x[19]
        f2_hz, f2_db, f2_q = jnp.exp(x[20]), x[21], x[22]
        lowpass_hz = jnp.exp(x[23])

        rad_pole = jnp.exp(jnp.float32(-2.0 * math.pi / SR) * rad_smooth_hz)
        formants = ((f0_hz, f0_db, f0_q), (f1_hz, f1_db, f1_q), (f2_hz, f2_db, f2_q))

        def render_note(f0, vel_f, mn, tn, an):
            level = p0 * jnp.power(p1 / jnp.maximum(p0, 1e-4), vel_f) * jnp.power(f0 / 440.0, p_slope)
            mouth = jnp.maximum(jf.apply_freq_response(level * data["atk_env"], H_smooth, nfft), 0.0)
            w0 = jnp.float32(2.0 * math.pi / SR) * f0
            pd_lp = jnp.arctan2(loss_pole * jnp.sin(w0), 1.0 - loss_pole * jnp.cos(w0)) / jnp.maximum(w0, 1e-7)
            pd_dc = jf.phase_delay_jax(dc_b_arr, dc_a_arr, f0, SR)
            period = (jnp.float32(SR) / f0) * jnp.float32(1.0 if cone else 0.5)
            d_val = jnp.clip(period - pd_lp - pd_dc, 3.0, 4090.0)

            raw, _ = mizmar_reed_scan(
                jnp.full((n,), d_val, jnp.float32),
                mouth,
                noise_g * mn,
                turb_g * tn,
                loss_pole,
                refl_gain,
                zeta,
                cone,
                radiation,
                rad_pole,
                reed_asym,
                unroll=4,
            )
            y = apply_radiation_chain_jax(
                raw, mouth, data["onset_env"], an, z_fft, nfft,
                bell_hp_hz=bell_hp_hz, bell_hp_order=hp_order,
                formants=formants, lowpass_hz=lowpass_hz,
                breath_noise=breath_g, p_ref=p1, embouchure=embouchure,
            )
            return _gpu_measure_note(y, f0, data["on_i"], data["off_i"], toct_masks, toct_hz, is_cyl)

        spoke, cents, h_mod, toct_mod, hnr_mod, oe_mod, rms_mod, cent_mod = jax.vmap(render_note)(
            data["f0"], data["vel_frac"], data["m_noise"], data["t_noise"], data["a_noise"],
        )

        nr = data["n_real"]
        mh = data["tgt_h_mask"][:nr]
        th = data["tgt_h"][:nr]
        hw = jnp.clip((jnp.maximum(th, h_mod[:nr]) - FLOOR) / 32.0, 0.08, 1.0) * mh
        h_diff = jnp.abs(th - h_mod[:nr])
        harm_loss = jnp.sum(hw * jnp.where(h_diff < 8.0, h_diff * h_diff, 16.0 * h_diff - 64.0), axis=-1) / jnp.maximum(jnp.sum(hw, axis=-1), 1e-6)

        # Strictly active-band (fc >= 0.85 * f0) 1/3-octave loss
        f_ok = data["toct_f_ok"][:nr]
        t_toct = jnp.maximum(data["tgt_toct"][:nr], -56.0)
        m_toct = jnp.maximum(toct_mod[:nr], -56.0)
        bw_w = f_ok * jnp.where(jnp.maximum(t_toct, m_toct) > -48.0, 1.0, 0.15)
        toct_loss = jnp.sum(bw_w * (t_toct - m_toct) ** 2, axis=-1) / jnp.maximum(jnp.sum(bw_w, axis=-1), 1.0)

        hnr_err = hnr_mod[:nr] - data["tgt_hnr"][:nr]
        hnr_loss = jnp.where(hnr_err < 0.0, 0.45 * hnr_err * hnr_err, 0.18 * hnr_err * hnr_err)
        oe_loss = 0.07 * (oe_mod[:nr] - data["tgt_oe"][:nr]) ** 2
        pitch_pen = 0.025 * jnp.maximum(0.0, jnp.abs(cents[:nr]) - 24.0) ** 2
        real_total = jnp.where(
            spoke[:nr],
            1.20 * harm_loss + 1.50 * toct_loss + hnr_loss + oe_loss + pitch_pen,
            jnp.float32(380.0),
        )

        # Full-compass probes (6 pitches x 3 dynamics: pp=32, mf=76, ff=112) + threshold safety margin
        p_spoke = spoke[nr:]
        p_cents = cents[nr:]
        p_cents_m = p_cents.reshape(-1, 3)
        p_rms = rms_mod[nr:].reshape(-1, 3)
        p_cent = cent_mod[nr:].reshape(-1, 3)
        probe_speak = jnp.mean(jnp.where(p_spoke, 0.015 * jnp.maximum(0.0, jnp.abs(p_cents) - 24.0) ** 2, jnp.float32(260.0)))
        dyn_pitch_spread = jnp.maximum(0.0, jnp.abs(p_cents_m[:, 2] - p_cents_m[:, 0]) - (12.0 if is_cyl else 8.0))
        dyn_rms_gap = jnp.maximum(0.0, 5.5 - (p_rms[:, 2] - p_rms[:, 0]))
        dyn_bright_gap = jnp.maximum(0.0, 1.06 - (p_cent[:, 2] / jnp.maximum(p_cent[:, 0], 100.0)))

        # Analytical Bernoulli speaking margin at compass extremes & vel=32 (pp)
        vel_pp = jnp.float32(32.0 / 127.0)
        m_low_pp = p0 * jnp.power(p1 / jnp.maximum(p0, 1e-4), vel_pp) * jnp.minimum(
            jnp.power(jnp.float32(data["f_low"] / 440.0), p_slope),
            jnp.power(jnp.float32(data["f_high"] / 440.0), p_slope),
        )
        gamma_min_pp = jnp.float32(0.94) * jnp.tanh(m_low_pp / jnp.float32(0.94))
        gamma_th = jnp.float32(0.3333) + jnp.float32(0.3849) * zeta
        thresh_pen = jnp.float32(500.0) * jnp.maximum(0.0, (gamma_th + jnp.float32(0.085)) - gamma_min_pp) ** 2

        dyn_pen = (
            10.0 * jnp.mean(dyn_rms_gap ** 2)
            + 120.0 * jnp.mean(dyn_bright_gap ** 2)
            + 0.12 * jnp.mean(dyn_pitch_spread ** 2)
            + thresh_pen
        )
        return jnp.mean(real_total) + 0.95 * probe_speak + dyn_pen

    batched_fn = jax.jit(jax.vmap(eval_one_candidate))
    bounds = _bounds_space(space)
    x0 = _encode_space(base_cfg, space)

    def eval_batch(X_np):
        return np.asarray(batched_fn(jnp.asarray(X_np, jnp.float32)), dtype=np.float64)

    res1 = jf.run_gpu_global_fit(
        eval_batch, bounds, x0=x0,
        sobol_samples=sobol_samples, de_popsize=de_pop, de_generations=de_gens,
        cma_popsize=cma_pop, cma_generations=cma_gens, cma_sigma0=0.09,
        batch_size=16, seed=seed, verbose=True,
    )
    cfg1 = _decode_space(res1.x, base_cfg, space)
    print(f"[{preset_name}] Stage 1 done: best={res1.fun:.2f} in {res1.wall_s:.1f}s ({res1.nfev} evals)", flush=True)

    # --- Stage 2: Optax Adam autodiff polish on reed_asym + smooth radiation/formant chain ---
    nr = data["n_real"]
    seg_a = data["on_i"] + round(0.18 * SR)
    seg_b = data["off_i"] - round(0.04 * SR)
    seg_len = seg_b - seg_a
    nfft_seg = 1 << math.ceil(math.log2(seg_len + 2048))
    freqs_seg = jnp.fft.rfftfreq(nfft_seg, 1.0 / SR).astype(jnp.float32)
    z_seg = jnp.exp(-2j * jnp.pi * freqs_seg / SR)

    f0_r = data["f0"][:nr]
    # Per-note 2nd-order Butterworth high-pass at 0.78 * f0 applied identically to real and model
    # so sub-fundamental outdoor wind/traffic rumble cannot bias STFT gradients.
    hp_note_fc = jnp.maximum(jnp.float32(60.0), jnp.float32(0.78) * f0_r)[:, None]
    H_sub_hp = jf.butter1_hp_response(z_seg[None, :], hp_note_fc, SR) ** 2

    real_segs = []
    for r in train_notes:
        y_r, _ = sf.read(r["clip"])
        ia, ib = int(round(r["int_a_s"] * SR)), int(round(r["int_b_s"] * SR))
        seg = y_r[ia:ib]
        if len(seg) < seg_len:
            seg = np.pad(seg, (0, seg_len - len(seg)), mode="reflect")
        else:
            seg = seg[:seg_len]
        real_segs.append(seg.astype(np.float32))
    real_segs_raw = jnp.asarray(np.stack(real_segs), jnp.float32)
    real_segs_hp = jf.apply_freq_response(real_segs_raw, H_sub_hp, nfft_seg)
    real_segs_j = real_segs_hp / (jnp.sqrt(jnp.mean(real_segs_hp * real_segs_hp, axis=-1, keepdims=True)) + 1e-8)

    rad_pole1 = math.exp(-2.0 * math.pi * float(cfg1["rad_smooth_hz"]) / SR)
    pole1 = float(cfg1["loss_pole"])
    p0_1, p1_1, psl_1 = float(cfg1["pressure"][0]), float(cfg1["pressure"][1]), float(cfg1["pressure_slope"])

    def precompute_raw(f0, vel_f, mn, tn):
        level = p0_1 * jnp.power(p1_1 / p0_1, vel_f) * jnp.power(f0 / 440.0, psl_1)
        mouth = jnp.maximum(jf.apply_freq_response(level * data["atk_env"], H_smooth, nfft), 0.0)
        w0 = jnp.float32(2.0 * math.pi / SR) * f0
        pd_lp = jnp.arctan2(pole1 * jnp.sin(w0), 1.0 - pole1 * jnp.cos(w0)) / jnp.maximum(w0, 1e-7)
        pd_dc = jf.phase_delay_jax(dc_b_arr, dc_a_arr, f0, SR)
        period = (jnp.float32(SR) / f0) * jnp.float32(1.0 if cone else 0.5)
        d_val = jnp.clip(period - pd_lp - pd_dc, 3.0, 4090.0)
        raw_rad, _ = mizmar_reed_scan(
            jnp.full((n,), d_val, jnp.float32), mouth,
            float(cfg1["noise"]) * mn, float(cfg1["reed_turbulence"]) * tn,
            pole1, float(cfg1["refl_gain"]), float(cfg1["zeta"]), cone,
            float(cfg1["radiation"]), rad_pole1, 0.0,
            return_raw_rad=True, unroll=4,
        )
        return raw_rad, mouth

    raw_rad_c, mouth_c = jax.jit(jax.vmap(precompute_raw))(
        data["f0"][:nr], data["vel_frac"][:nr], data["m_noise"][:nr], data["t_noise"][:nr],
    )
    bite_c = (jnp.float32(0.94) * jnp.tanh(jnp.maximum(mouth_c, 0.0) / jnp.float32(0.94))) / jnp.float32(0.72)
    an_r = data["a_noise"][:nr]
    tgt_toct_r = jnp.maximum(data["tgt_toct"][:nr], -56.0)
    f_ok_r = data["toct_f_ok"][:nr]
    tgt_hnr_r = data["tgt_hnr"][:nr]

    def _inv_sig(v, lo, hi):
        u = float(np.clip((v - lo) / max(hi - lo, 1e-9), 0.02, 0.98))
        return math.log(u / (1.0 - u))

    if is_cyl:
        s2_bounds = dict(
            reed_asym=(0.04, 0.45, False),
            bell_hp_hz=(60.0, 280.0, True),
            f0_hz=(320.0, 1150.0, True),
            f0_db=(-6.0, 10.0, False),
            f0_q=(0.65, 2.8, False),
            f1_hz=(1050.0, 2600.0, True),
            f1_db=(-6.0, 10.0, False),
            f1_q=(0.65, 2.8, False),
            f2_hz=(2200.0, 5200.0, True),
            f2_db=(-8.0, 9.0, False),
            f2_q=(0.65, 3.0, False),
            lowpass_hz=(2200.0, 7500.0, True),
            breath_noise=(0.0008, 0.035, True),
        )
    else:
        s2_bounds = dict(
            reed_asym=(0.12, 0.75, False),
            bell_hp_hz=(420.0, 1500.0, True),
            f0_hz=(780.0, 1680.0, True),
            f0_db=(-6.0, 8.0, False),
            f0_q=(0.65, 2.4, False),
            f1_hz=(1980.0, 3450.0, True),
            f1_db=(0.0, 12.0, False),
            f1_q=(0.65, 2.4, False),
            f2_hz=(3550.0, 5700.0, True),
            f2_db=(0.0, 11.0, False),
            f2_q=(0.65, 2.6, False),
            lowpass_hz=(6000.0, 12800.0, True),
            breath_noise=(0.0008, 0.030, True),
        )
    init_vals = dict(
        reed_asym=cfg1["reed_asym"], bell_hp_hz=cfg1["bell_hp_hz"],
        f0_hz=cfg1["formants"][0][0], f0_db=cfg1["formants"][0][1], f0_q=cfg1["formants"][0][2],
        f1_hz=cfg1["formants"][1][0], f1_db=cfg1["formants"][1][1], f1_q=cfg1["formants"][1][2],
        f2_hz=cfg1["formants"][2][0], f2_db=cfg1["formants"][2][1], f2_q=cfg1["formants"][2][2],
        lowpass_hz=cfg1["lowpass_hz"], breath_noise=cfg1["breath_noise"],
    )
    init_s2 = {
        k: jnp.float32(_inv_sig(math.log(init_vals[k]) if lg else init_vals[k],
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

    f_grid = jnp.fft.rfftfreq(32768, 1.0 / SR).astype(jnp.float32)
    h_idx_m = jnp.arange(1, 13, dtype=jnp.float32)[None, :, None]
    h_f_m = f0_r[:, None, None] * h_idx_m
    h_mask_m = jnp.any(jnp.abs(f_grid[None, None, :] - h_f_m) <= 0.042 * h_f_m, axis=1) & (f_grid[None, :] <= 10500.0)
    band_all_m = (f_grid[None, :] >= 0.80 * f0_r[:, None]) & (f_grid[None, :] <= 11000.0)
    win_seg = jnp.hanning(seg_len).astype(jnp.float32)[None, :]
    emb1 = jnp.float32(cfg1["embouchure"])
    p1_j = jnp.float32(p1_1)

    def s2_loss(raw_p):
        p = _unpack_s2(raw_p)
        raw_nl = raw_rad_c + (p["reed_asym"] * bite_c) * (raw_rad_c * raw_rad_c)
        formants = ((p["f0_hz"], p["f0_db"], p["f0_q"]),
                    (p["f1_hz"], p["f1_db"], p["f1_q"]),
                    (p["f2_hz"], p["f2_db"], p["f2_q"]))
        y_full = apply_radiation_chain_jax(
            raw_nl, mouth_c, data["onset_env"][None, :], an_r, z_fft[None, :], nfft,
            bell_hp_hz=p["bell_hp_hz"], bell_hp_order=hp_order,
            formants=formants, lowpass_hz=p["lowpass_hz"],
            breath_noise=p["breath_noise"], p_ref=p1_j, embouchure=emb1,
        )
        y_seg = y_full[:, seg_a:seg_b]
        y_seg_hp = jf.apply_freq_response(y_seg, H_sub_hp, nfft_seg)
        y_norm = y_seg_hp / (jnp.sqrt(jnp.mean(y_seg_hp * y_seg_hp, axis=-1, keepdims=True)) + 1e-8)

        stft_l = jnp.mean(jf.multi_scale_stft_loss(
            y_norm, real_segs_j, fft_sizes=(512, 1024, 2048, 4096), sr=float(SR), a_weighted=True,
            fmin=110.0, fmax=11000.0,
        ))
        S = jnp.abs(jnp.fft.rfft(y_seg * win_seg, n=32768, axis=-1)) ** 2
        band_e = S @ toct_masks.T
        act_tot = jnp.sum(jnp.where(f_ok_r > 0.5, band_e, 0.0), axis=-1, keepdims=True) + 1e-20
        toct_pred = jnp.maximum(10.0 * jnp.log10(band_e / act_tot + 1e-12), -56.0)
        bw_w = f_ok_r * jnp.where(jnp.maximum(tgt_toct_r, toct_pred) > -48.0, 1.0, 0.15)
        toct_rmse = jnp.sqrt(jnp.sum(bw_w * (toct_pred - tgt_toct_r) ** 2) / jnp.maximum(jnp.sum(bw_w), 1.0) + 1e-6)

        he = jnp.sum(jnp.where(h_mask_m, S, 0.0), axis=-1)
        te = jnp.sum(jnp.where(band_all_m, S, 0.0), axis=-1) + 1e-20
        hnr_p = 10.0 * jnp.log10(he / jnp.maximum(te - he, 1e-20) + 1e-12)
        hnr_l = jnp.mean(jnp.where(hnr_p < tgt_hnr_r, 0.06 * (hnr_p - tgt_hnr_r) ** 2, 0.02 * (hnr_p - tgt_hnr_r) ** 2))

        # Smoothness regularization prevents narrow unphysical EQ spikes or notches
        q_reg = 0.04 * ((p["f0_q"] - 1.5) ** 2 + (p["f1_q"] - 1.5) ** 2 + (p["f2_q"] - 1.6) ** 2)
        db_reg = 0.004 * (p["f0_db"] ** 2 + p["f1_db"] ** 2 + p["f2_db"] ** 2)
        return 1.2 * stft_l + 0.55 * toct_rmse + hnr_l + q_reg + db_reg

    res2 = jf.run_gradient_fit(
        s2_loss, init_s2, steps=grad_steps, lr=0.04, grad_clip=3.0, log_every=100, label=f"mizmar_s2_{preset_name}",
    )
    p2 = {k: float(v) for k, v in _unpack_s2(res2.params).items()}
    cfg2 = copy.deepcopy(cfg1)
    cfg2["reed_asym"] = round(p2["reed_asym"], 5)
    cfg2["bell_hp_hz"] = round(p2["bell_hp_hz"], 2)
    cfg2["formants"] = [
        [round(p2["f0_hz"], 2), round(p2["f0_db"], 3), round(p2["f0_q"], 3)],
        [round(p2["f1_hz"], 2), round(p2["f1_db"], 3), round(p2["f1_q"], 3)],
        [round(p2["f2_hz"], 2), round(p2["f2_db"], 3), round(p2["f2_q"], 3)],
    ]
    cfg2["lowpass_hz"] = round(p2["lowpass_hz"], 2)
    cfg2["breath_noise"] = round(p2["breath_noise"], 5)

    fit_log = dict(
        stage1_fun=round(float(res1.fun), 3),
        stage1_nfev=int(res1.nfev),
        stage1_wall_s=float(res1.wall_s),
        stage2_fun=round(float(res2.fun), 4),
        stage2_steps=int(res2.steps),
        stage2_wall_s=float(res2.wall_s),
    )
    return cfg2, fit_log


def fit_arghul_drone_gpu(
    train_drones: list[dict],
    cfg: dict[str, Any],
    *,
    sobol_samples: int = 128,
    de_pop: int = 32,
    de_gens: int = 24,
    cma_pop: int = 24,
    cma_gens: int = 24,
    grad_steps: int = 240,
    seed: int = 31,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Two-stage GPU fit for the cylindrical single-reed bass drone pipe of `mizmar/arghul`."""
    import jax
    import jax.numpy as jnp
    from soundbench.scripts.models import jax_fit as jf

    drone_space: list[tuple[str, float, float, bool]] = [
        ("drone_zeta", 0.26, 0.78, False),
        ("drone_loss_pole", 0.35, 0.84, False),
        ("drone_refl_gain", 0.86, 0.985, False),
        ("drone_radiation", 0.30, 5.5, True),
        ("drone_reed_asym", 0.12, 0.72, False),
        ("drone_bell_hp_hz", 80.0, 380.0, True),
        ("drone_formants.0.0", 180.0, 680.0, True),
        ("drone_formants.0.1", -5.0, 10.0, False),
        ("drone_formants.0.2", 0.65, 2.6, False),
        ("drone_formants.1.0", 680.0, 2200.0, True),
        ("drone_formants.1.1", -5.0, 10.0, False),
        ("drone_formants.1.2", 0.65, 2.6, False),
        ("drone_lowpass_hz", 1600.0, 5800.0, True),
    ]

    note_s = 0.65
    n = round(note_s * SR)
    t = np.arange(n, dtype=np.float32) / SR
    on_i = round(0.04 * SR)
    off_i = round(0.56 * SR)
    age = np.maximum(0.0, t - 0.04).astype(np.float32)
    d_nom = 0.5 * (float(cfg["pressure"][0]) + float(cfg["pressure"][1]))
    active = ((t >= 0.04) & (t < 0.62)).astype(np.float32)
    fall = np.maximum(0.0, t - 0.56).astype(np.float32)
    d_env = d_nom * (1.0 - np.exp(-age / 0.035)) * np.where(fall > 0.0, np.exp(-fall / 0.025), 1.0) * active

    probe_midis = [38, 43, 48, 50, 55]
    items = [dict(r, is_real=True) for r in train_drones] + [
        dict(pitch=m, f0=440.0 * (2.0 ** ((m - 69.0) / 12.0)), is_real=False) for m in probe_midis
    ]

    t_alpha = 1.0 - math.exp(-2.0 * math.pi * 600.0 / SR)
    t_norm = math.sqrt(t_alpha / (2.0 - t_alpha))
    air_sos = butter(2, [1400.0, 9500.0], btype="bandpass", fs=SR, output="sos")

    f0s, d_noises, d_turbs, a_noises = [], [], [], []
    tgt_h = np.full((len(items), 16), FLOOR, dtype=np.float32)
    tgt_h_mask = np.zeros((len(items), 16), dtype=np.float32)
    tgt_toct = np.full((len(items), len(THIRD_OCT_HZ)), -60.0, dtype=np.float32)

    for idx, it in enumerate(items):
        rows = [dict(time=0.04, off=0.56, pitch=int(it["pitch"]), velocity=82)]
        rn = wind_noise(rows, n, SR, int(cfg["seed"]) + idx, 0, 2)
        dn = (float(cfg["noise"]) * lfilter([t_alpha], [1.0, t_alpha - 1.0], rn) / t_norm).astype(np.float32)
        dt = (float(cfg["reed_turbulence"]) * wind_noise(rows, n, SR, int(cfg["seed"]) + idx, 0, 4)).astype(np.float32)
        an = (0.35 * sosfilt(air_sos, wind_noise(rows, n, SR, int(cfg["seed"]) + idx, 0, 8171, normal=True)) / math.sqrt(0.35)).astype(np.float32)
        f0s.append(float(it["f0"]))
        d_noises.append(dn)
        d_turbs.append(dt)
        a_noises.append(an)
        if it["is_real"]:
            hs = it["harmonics_db"][:16]
            tgt_h[idx, :len(hs)] = np.maximum(np.asarray(hs, np.float32), FLOOR)
            tgt_h_mask[idx, :len(hs)] = 1.0
            tgt_toct[idx] = np.asarray(it["third_oct_db"], np.float32)

    nfft = 1 << math.ceil(math.log2(n + 4096))
    freqs_fft = jnp.fft.rfftfreq(nfft, 1.0 / SR).astype(jnp.float32)
    z_fft = jnp.exp(-2j * jnp.pi * freqs_fft / SR)
    toct_masks = _build_toct_masks(32768)
    toct_hz = jnp.asarray(THIRD_OCT_HZ, jnp.float32)
    dc_b_arr = jnp.array([1.0, -1.0], dtype=jnp.float32)
    dc_a_arr = jnp.array([1.0, -0.999], dtype=jnp.float32)
    rad_pole = jnp.float32(math.exp(-2.0 * math.pi * float(cfg["rad_smooth_hz"]) / SR))
    mouth_j = jnp.asarray(d_env, jnp.float32)
    bite_d = (jnp.float32(0.94) * jnp.tanh(jnp.maximum(mouth_j, 0.0) / jnp.float32(0.94))) / jnp.float32(0.72)
    zero_onset = jnp.zeros((n,), jnp.float32)
    f0_arr = np.asarray(f0s, np.float32)
    f0_j = jnp.asarray(f0_arr)
    f_ok_d = jnp.asarray((THIRD_OCT_HZ[None, :] >= 0.85 * f0_arr[:, None]).astype(np.float32))
    dn_j = jnp.asarray(np.stack(d_noises))
    dt_j = jnp.asarray(np.stack(d_turbs))
    an_j = jnp.asarray(np.stack(a_noises))
    tgt_h_j = jnp.asarray(tgt_h)
    tgt_hm_j = jnp.asarray(tgt_h_mask)
    tgt_t_j = jnp.asarray(tgt_toct)
    nr = len(train_drones)
    d_breath = jnp.float32(float(cfg["breath_noise"]) * 0.4)
    p_ref_j = jnp.float32(cfg["pressure"][1])

    def eval_one(x):
        dzeta, dpole, drefl = x[0], x[1], x[2]
        drad, dasym = jnp.exp(x[3]), x[4]
        dhp = jnp.exp(x[5])
        df0_hz, df0_db, df0_q = jnp.exp(x[6]), x[7], x[8]
        df1_hz, df1_db, df1_q = jnp.exp(x[9]), x[10], x[11]
        dlp = jnp.exp(x[12])
        dforms = ((df0_hz, df0_db, df0_q), (df1_hz, df1_db, df1_q))

        def run_d(f0, dn, dt, an):
            w0 = jnp.float32(2.0 * math.pi / SR) * f0
            pd_lp = jnp.arctan2(dpole * jnp.sin(w0), 1.0 - dpole * jnp.cos(w0)) / jnp.maximum(w0, 1e-7)
            pd_dc = jf.phase_delay_jax(dc_b_arr, dc_a_arr, f0, SR)
            d_val = jnp.clip(0.5 * jnp.float32(SR) / f0 - pd_lp - pd_dc, 3.0, 4090.0)
            raw, _ = mizmar_reed_scan(
                jnp.full((n,), d_val, jnp.float32), mouth_j, dn, dt,
                dpole, drefl, dzeta, False, drad, rad_pole, dasym, unroll=4,
            )
            y = apply_radiation_chain_jax(
                raw, mouth_j, zero_onset, an, z_fft, nfft,
                bell_hp_hz=dhp, bell_hp_order=1, formants=dforms,
                lowpass_hz=dlp, breath_noise=d_breath, p_ref=p_ref_j, embouchure=jnp.float32(0.0),
            )
            return _gpu_measure_note(y, f0, on_i, off_i, toct_masks, toct_hz, True)

        spoke, cents, h_mod, toct_mod, _, _, _, _ = jax.vmap(run_d)(f0_j, dn_j, dt_j, an_j)
        mh = tgt_hm_j[:nr]
        th = tgt_h_j[:nr]
        hw = jnp.clip((jnp.maximum(th, h_mod[:nr]) - FLOOR) / 32.0, 0.08, 1.0) * mh
        h_diff = jnp.abs(th - h_mod[:nr])
        harm_l = jnp.sum(hw * jnp.where(h_diff < 8.0, h_diff * h_diff, 16.0 * h_diff - 64.0), axis=-1) / jnp.maximum(jnp.sum(hw, axis=-1), 1e-6)
        tt = jnp.maximum(tgt_t_j[:nr], -56.0)
        mt = jnp.maximum(toct_mod[:nr], -56.0)
        bw = f_ok_d[:nr] * jnp.where(jnp.maximum(tt, mt) > -48.0, 1.0, 0.15)
        toct_l = jnp.sum(bw * (tt - mt) ** 2, axis=-1) / jnp.maximum(jnp.sum(bw, axis=-1), 1.0)
        real_l = jnp.where(spoke[:nr], 1.1 * harm_l + 1.5 * toct_l + 0.02 * jnp.maximum(0.0, jnp.abs(cents[:nr]) - 25.0) ** 2, jnp.float32(340.0))
        probe_l = jnp.mean(jnp.where(spoke[nr:], 0.01 * jnp.maximum(0.0, jnp.abs(cents[nr:]) - 30.0) ** 2, jnp.float32(220.0)))
        return jnp.mean(real_l) + 0.85 * probe_l

    batched = jax.jit(jax.vmap(eval_one))
    res1 = jf.run_gpu_global_fit(
        lambda X: np.asarray(batched(jnp.asarray(X, jnp.float32)), dtype=np.float64),
        _bounds_space(drone_space), x0=_encode_space(cfg, drone_space),
        sobol_samples=sobol_samples, de_popsize=de_pop, de_generations=de_gens,
        cma_popsize=cma_pop, cma_generations=cma_gens, cma_sigma0=0.09,
        batch_size=16, seed=seed, verbose=True,
    )
    cfg1 = _decode_space(res1.x, cfg, drone_space)
    print(f"[arghul_drone] Stage 1 done: best={res1.fun:.2f} in {res1.wall_s:.1f}s ({res1.nfev} evals)", flush=True)

    # Stage 2 Optax Adam polish on drone radiation chain
    seg_a, seg_b = on_i + round(0.18 * SR), off_i - round(0.04 * SR)
    seg_len = seg_b - seg_a
    nfft_seg = 1 << math.ceil(math.log2(seg_len + 2048))
    z_seg = jnp.exp(-2j * jnp.pi * jnp.fft.rfftfreq(nfft_seg, 1.0 / SR).astype(jnp.float32) / SR)
    hp_fc_d = jnp.maximum(jnp.float32(55.0), jnp.float32(0.78) * f0_j[:nr])[:, None]
    H_sub_d = jf.butter1_hp_response(z_seg[None, :], hp_fc_d, SR) ** 2

    real_segs = []
    for r in train_drones:
        yr, _ = sf.read(r["clip"])
        ia, ib = int(round(r["int_a_s"] * SR)), int(round(r["int_b_s"] * SR))
        s = yr[ia:ib]
        s = np.pad(s, (0, max(0, seg_len - len(s))), mode="reflect")[:seg_len]
        real_segs.append(s.astype(np.float32))
    real_hp = jf.apply_freq_response(jnp.asarray(np.stack(real_segs), jnp.float32), H_sub_d, nfft_seg)
    real_segs_j = real_hp / (jnp.sqrt(jnp.mean(real_hp * real_hp, axis=-1, keepdims=True)) + 1e-8)

    dpole1 = float(cfg1["drone_loss_pole"])

    def precomp_d(f0, dn, dt):
        w0 = jnp.float32(2.0 * math.pi / SR) * f0
        pd_lp = jnp.arctan2(dpole1 * jnp.sin(w0), 1.0 - dpole1 * jnp.cos(w0)) / jnp.maximum(w0, 1e-7)
        pd_dc = jf.phase_delay_jax(dc_b_arr, dc_a_arr, f0, SR)
        d_val = jnp.clip(0.5 * jnp.float32(SR) / f0 - pd_lp - pd_dc, 3.0, 4090.0)
        raw_r, _ = mizmar_reed_scan(
            jnp.full((n,), d_val, jnp.float32), mouth_j, dn, dt,
            dpole1, float(cfg1["drone_refl_gain"]), float(cfg1["drone_zeta"]), False,
            float(cfg1["drone_radiation"]), rad_pole, 0.0, return_raw_rad=True, unroll=4,
        )
        return raw_r

    raw_d_c = jax.jit(jax.vmap(precomp_d))(f0_j[:nr], dn_j[:nr], dt_j[:nr])
    tgt_td = jnp.maximum(tgt_t_j[:nr], -56.0)
    f_ok_dr = f_ok_d[:nr]
    win_seg = jnp.hanning(seg_len).astype(jnp.float32)[None, :]

    def _inv_sig(v, lo, hi):
        u = float(np.clip((v - lo) / max(hi - lo, 1e-9), 0.02, 0.98))
        return math.log(u / (1.0 - u))

    s2_b = dict(
        drone_reed_asym=(0.10, 0.74, False),
        drone_bell_hp_hz=(75.0, 400.0, True),
        f0_hz=(180.0, 700.0, True), f0_db=(-6.0, 10.0, False), f0_q=(0.65, 2.8, False),
        f1_hz=(650.0, 2400.0, True), f1_db=(-6.0, 10.0, False), f1_q=(0.65, 2.8, False),
        drone_lowpass_hz=(1500.0, 6200.0, True),
    )
    init_v = dict(
        drone_reed_asym=cfg1["drone_reed_asym"], drone_bell_hp_hz=cfg1["drone_bell_hp_hz"],
        f0_hz=cfg1["drone_formants"][0][0], f0_db=cfg1["drone_formants"][0][1], f0_q=cfg1["drone_formants"][0][2],
        f1_hz=cfg1["drone_formants"][1][0], f1_db=cfg1["drone_formants"][1][1], f1_q=cfg1["drone_formants"][1][2],
        drone_lowpass_hz=cfg1["drone_lowpass_hz"],
    )
    init_p = {
        k: jnp.float32(_inv_sig(math.log(init_v[k]) if lg else init_v[k],
                                math.log(lo) if lg else lo, math.log(hi) if lg else hi))
        for k, (lo, hi, lg) in s2_b.items()
    }

    def _unpack(rp):
        out = {}
        for k, (lo, hi, lg) in s2_b.items():
            a_b, b_b = (math.log(lo), math.log(hi)) if lg else (lo, hi)
            v = a_b + (b_b - a_b) * jax.nn.sigmoid(rp[k])
            out[k] = jnp.exp(v) if lg else v
        return out

    def s2_loss_d(rp):
        p = _unpack(rp)
        raw_nl = raw_d_c + (p["drone_reed_asym"] * bite_d[None, :]) * (raw_d_c * raw_d_c)
        y = apply_radiation_chain_jax(
            raw_nl, mouth_j[None, :], zero_onset[None, :], an_j[:nr], z_fft[None, :], nfft,
            bell_hp_hz=p["drone_bell_hp_hz"], bell_hp_order=1,
            formants=((p["f0_hz"], p["f0_db"], p["f0_q"]), (p["f1_hz"], p["f1_db"], p["f1_q"])),
            lowpass_hz=p["drone_lowpass_hz"], breath_noise=d_breath, p_ref=p_ref_j, embouchure=jnp.float32(0.0),
        )
        ys = y[:, seg_a:seg_b]
        ys_hp = jf.apply_freq_response(ys, H_sub_d, nfft_seg)
        yn = ys_hp / (jnp.sqrt(jnp.mean(ys_hp * ys_hp, axis=-1, keepdims=True)) + 1e-8)
        stft_l = jnp.mean(jf.multi_scale_stft_loss(
            yn, real_segs_j, fft_sizes=(512, 1024, 2048, 4096), sr=float(SR), a_weighted=True, fmin=80.0, fmax=9000.0,
        ))
        S = jnp.abs(jnp.fft.rfft(ys * win_seg, n=32768, axis=-1)) ** 2
        be = S @ toct_masks.T
        act_tot = jnp.sum(jnp.where(f_ok_dr > 0.5, be, 0.0), axis=-1, keepdims=True) + 1e-20
        tp = jnp.maximum(10.0 * jnp.log10(be / act_tot + 1e-12), -56.0)
        bw = f_ok_dr * jnp.where(jnp.maximum(tgt_td, tp) > -48.0, 1.0, 0.15)
        toct_r = jnp.sqrt(jnp.sum(bw * (tp - tgt_td) ** 2) / jnp.maximum(jnp.sum(bw), 1.0) + 1e-6)
        q_reg = 0.04 * ((p["f0_q"] - 1.5) ** 2 + (p["f1_q"] - 1.5) ** 2)
        return 1.2 * stft_l + 0.55 * toct_r + q_reg

    res2 = jf.run_gradient_fit(s2_loss_d, init_p, steps=grad_steps, lr=0.04, grad_clip=3.0, log_every=120, label="arghul_drone_s2")
    p2 = {k: float(v) for k, v in _unpack(res2.params).items()}
    cfg2 = copy.deepcopy(cfg1)
    cfg2["drone_reed_asym"] = round(p2["drone_reed_asym"], 5)
    cfg2["drone_bell_hp_hz"] = round(p2["drone_bell_hp_hz"], 2)
    cfg2["drone_formants"] = [
        [round(p2["f0_hz"], 2), round(p2["f0_db"], 3), round(p2["f0_q"], 3)],
        [round(p2["f1_hz"], 2), round(p2["f1_db"], 3), round(p2["f1_q"], 3)],
    ]
    cfg2["drone_lowpass_hz"] = round(p2["drone_lowpass_hz"], 2)
    log = dict(
        stage1_fun=round(float(res1.fun), 3), stage1_nfev=int(res1.nfev), stage1_wall_s=float(res1.wall_s),
        stage2_fun=round(float(res2.fun), 4), stage2_steps=int(res2.steps), stage2_wall_s=float(res2.wall_s),
    )
    return cfg2, log


# ---------------------------------------------------------------------------
# Multi-Dynamic Calibration & Held-Out Evaluation on 48 kHz Numba Renderer
# ---------------------------------------------------------------------------

def calibrate_compass_and_gain(cfg: dict[str, Any], target_peak: float = 0.55) -> dict[str, Any]:
    """Fit multi-dynamic quadratic bore_correction (and drone_bore_correction) and calibrate output_gain."""
    c = copy.deepcopy(cfg)
    low, high = int(c["compass"][0]), int(c["compass"][1])
    c["bore_correction"] = [0.0, 0.0, 0.0]

    c_cal = copy.deepcopy(c)
    c_cal["wobble_cents"] = 0.0
    c_cal["tremor_cents"] = 0.0
    c_cal["scoop_cents"] = 0.0
    c_cal["drone_gain"] = 0.0
    c_cal["output_gain"] = 0.35

    for it in range(3):
        f_khz, errs = [], []
        vels = (76,) if it == 0 else (32, 76, 112)
        for p in range(low, high + 1):
            f0_t = 440.0 * (2.0 ** ((p - 69.0) / 12.0))
            p_errs = []
            for v in vels:
                y = mizmar.render([dict(time=0.05, off=0.75, pitch=p, velocity=v)], 0.90, c_cal)
                m = measure_acoustic_note(y, y[round(0.24 * SR):round(0.68 * SR)], f0_t, SR,
                                          is_cylindrical=(c["bore_type"] == "cylindrical"))
                if m is not None:
                    e = 1200.0 * math.log2(m["f0"] / f0_t)
                    if abs(e) < 120.0:
                        p_errs.append(e)
            if p_errs:
                f_khz.append(f0_t * 1e-3)
                errs.append(float(np.mean(p_errs)))
        if len(f_khz) >= 4:
            p2, p1, p0 = np.polyfit(np.asarray(f_khz), np.asarray(errs), 2)
            c_cal["bore_correction"] = [
                round(float(c_cal["bore_correction"][0] + p0), 4),
                round(float(c_cal["bore_correction"][1] + p1 * 1e-3), 6),
                round(float(c_cal["bore_correction"][2] + p2), 4),
            ]
    c["bore_correction"] = c_cal["bore_correction"]

    if float(c["drone_gain"]) > 0.0:
        c["drone_bore_correction"] = [0.0, 0.0, 0.0]
        c_d = copy.deepcopy(c)
        c_d["wobble_cents"] = 0.0
        c_d["tremor_cents"] = 0.0
        c_d["drone_beating_hz"] = 0.0
        c_d["output_gain"] = 0.35
        for _ in range(3):
            f_khz, errs = [], []
            for dp in range(38, 68, 2):
                c_d["drone_midi"] = dp
                _, det = mizmar.render([dict(time=0.05, off=0.75, pitch=62, velocity=78)], 0.90, c_d, details=True)
                dy = det["drone"]
                f0_t = 440.0 * (2.0 ** ((dp - 69.0) / 12.0))
                m = measure_acoustic_note(dy, dy[round(0.24 * SR):round(0.68 * SR)], f0_t, SR, is_cylindrical=True)
                if m is not None and abs(1200.0 * math.log2(m["f0"] / f0_t)) < 120.0:
                    f_khz.append(f0_t * 1e-3)
                    errs.append(1200.0 * math.log2(m["f0"] / f0_t))
            if len(f_khz) >= 4:
                p2, p1, p0 = np.polyfit(np.asarray(f_khz), np.asarray(errs), 2)
                c_d["drone_bore_correction"] = [
                    round(float(c_d["drone_bore_correction"][0] + p0), 4),
                    round(float(c_d["drone_bore_correction"][1] + p1 * 1e-3), 6),
                    round(float(c_d["drone_bore_correction"][2] + p2), 4),
                ]
        c["drone_bore_correction"] = c_d["drone_bore_correction"]

    # Measure true unclipped peaks via an attenuated probe gain so the 0.98 safety limiter never biases calibration.
    c_g = copy.deepcopy(c)
    probe_gain = 0.05
    c_g["output_gain"] = probe_gain
    peaks_nom, peaks_cc2 = [], []
    for p in range(low, high + 1, 2):
        y = mizmar.render([dict(time=0.05, off=0.60, pitch=p, velocity=127)], 0.80, c_g)
        peaks_nom.append(float(np.max(np.abs(y))) / probe_gain)
        y2 = mizmar.render(
            [dict(time=0.05, off=0.60, pitch=p, velocity=127)],
            0.80, c_g, controls=[dict(time=0.0, control=2, value=127)],
        )
        peaks_cc2.append(float(np.max(np.abs(y2))) / probe_gain)
    loudest_nom = max(peaks_nom) if peaks_nom else 1.0
    loudest_cc2 = max(peaks_cc2) if peaks_cc2 else loudest_nom
    gain = min(target_peak / max(loudest_nom, 1e-6), 0.72 / max(loudest_cc2, 1e-6))
    c["output_gain"] = round(float(gain), 4)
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


def evaluate_heldout(
    preset_name: str,
    cfg: dict[str, Any],
    held_notes: list[dict],
    out_dir: Path,
    *,
    held_drones: list[dict] = (),
) -> dict[str, Any]:
    """Loudness-matched (-23 LUFS) held-out Real vs Model evaluation + compass & maqam audit."""
    is_cyl = cfg["bore_type"] == "cylindrical"
    c_mel = copy.deepcopy(cfg)
    c_mel["drone_gain"] = 0.0

    per_note = []
    real_seq, model_seq, pair_seq = [], [], []
    gap = np.zeros(round(0.40 * SR), dtype=np.float64)
    big_gap = np.zeros(round(0.55 * SR), dtype=np.float64)

    by_p: dict[int, dict] = {}
    for r in sorted(held_notes, key=lambda x: x["midi_exact"]):
        by_p.setdefault(r["pitch"], r)
    eval_list = [by_p[p] for p in sorted(by_p)]

    best_pair_for_plot = None
    for idx, r in enumerate(eval_list):
        real_raw, _ = sf.read(r["clip"])
        ia, ib = int(round(r["int_a_s"] * SR)), int(round(r["int_b_s"] * SR))
        dur = float(np.clip(r["dur_s"], 0.45, 1.4))
        cents_off = (float(r["midi_exact"]) - float(r["pitch"])) * 100.0
        bends = [dict(time=0.0, cents=cents_off)] if abs(cents_off) > 0.5 else ()
        mod_raw = mizmar.render([dict(time=0.05, off=0.05 + dur, pitch=r["pitch"], velocity=82)],
                                dur + 0.30, c_mel, bends=bends)

        r_trim = real_raw[:min(len(real_raw), len(mod_raw))]
        r_norm, r_lufs = _match_lufs(r_trim, -23.0)
        m_norm, m_lufs = _match_lufs(mod_raw, -23.0)

        r_int = r_norm[ia:min(ib, len(r_norm))]
        m_int = m_norm[round((0.05 + 0.22 * dur) * SR):round((0.05 + 0.85 * dur) * SR)]
        fr = measure_acoustic_note(r_norm, r_int, float(r["f0"]), SR, is_cylindrical=is_cyl)
        fm = measure_acoustic_note(m_norm, m_int, float(r["f0"]), SR, is_cylindrical=is_cyl)
        if fr is None or fm is None:
            continue

        toct_active = active_third_oct_rmse(fr["third_oct_db"], fm["third_oct_db"], float(fr["f0"]))
        tr_full, tm_full = np.asarray(fr["third_oct_full_db"]), np.asarray(fm["third_oct_full_db"])
        act_full = np.maximum(tr_full, tm_full) > -48.0
        toct_full = float(np.sqrt(np.mean((tr_full[act_full] - tm_full[act_full]) ** 2))) if np.any(act_full) else float(np.sqrt(np.mean((tr_full - tm_full) ** 2)))
        k_h = min(len(fr["harmonics_db"]), len(fm["harmonics_db"]), 10)
        harm_rmse = float(np.sqrt(np.mean((np.asarray(fr["harmonics_db"][:k_h]) - np.asarray(fm["harmonics_db"][:k_h])) ** 2)))
        pitch_err_c = float(1200.0 * math.log2(fm["f0"] / fr["f0"]))

        per_note.append(dict(
            pitch=r["pitch"], midi_exact=r["midi_exact"], f0_real=fr["f0"], f0_model=fm["f0"],
            pitch_err_cents=round(pitch_err_c, 2),
            third_oct_rmse_active_db=round(toct_active, 2),
            third_oct_rmse_full_db=round(toct_full, 2),
            harm_rmse_db=round(harm_rmse, 2),
            hnr_real_db=fr["hnr_db"], hnr_model_db=fm["hnr_db"],
            odd_even_real_db=fr["odd_even_db"], odd_even_model_db=fm["odd_even_db"],
            lufs_real=round(r_lufs, 2), lufs_model=round(m_lufs, 2),
            real_toct=fr["third_oct_db"], model_toct=fm["third_oct_db"],
        ))
        real_seq.extend([r_norm, gap])
        model_seq.extend([m_norm, gap])
        pair_seq.extend([r_norm, gap, m_norm, big_gap])
        if best_pair_for_plot is None or idx == len(eval_list) // 2:
            best_pair_for_plot = (r_norm, m_norm, per_note[-1])

    out_dir.mkdir(parents=True, exist_ok=True)
    if preset_name == "default" and real_seq:
        r_all, _ = _match_lufs(np.concatenate(real_seq), -23.0)
        m_all, _ = _match_lufs(np.concatenate(model_seq), -23.0)
        p_all = np.concatenate(pair_seq)
        pk = max(float(np.max(np.abs(r_all))), float(np.max(np.abs(m_all))), float(np.max(np.abs(p_all))))
        scale = 0.92 / pk if pk > 0.92 else 1.0
        sf.write(out_dir / "real.wav", (r_all * scale).astype(np.float32), SR, subtype="FLOAT")
        sf.write(out_dir / "model.wav", (m_all * scale).astype(np.float32), SR, subtype="FLOAT")
        sf.write(out_dir / "real-vs-model-heldout.wav", (p_all * scale).astype(np.float32), SR, subtype="FLOAT")
    elif preset_name == "arghul" and pair_seq:
        p_all = np.concatenate(pair_seq)
        pk = float(np.max(np.abs(p_all)))
        scale = 0.92 / pk if pk > 0.92 else 1.0
        sf.write(out_dir / "arghul-real-vs-model.wav", (p_all * scale).astype(np.float32), SR, subtype="FLOAT")

    # Held-out evaluation for arghul drone pipe
    drone_eval = None
    if held_drones and float(cfg["drone_gain"]) > 0.0:
        d_rows, d_pairs = [], []
        for r in held_drones:
            real_raw, _ = sf.read(r["clip"])
            c_d = copy.deepcopy(cfg)
            c_d["drone_midi"] = int(np.clip(r["pitch"], 36, 72))
            cents_off = float(np.clip((float(r["midi_exact"]) - float(c_d["drone_midi"])) * 100.0, -195.0, 195.0))
            c_d["tuning_cents"] = [cents_off] * 12
            _, det = mizmar.render([dict(time=0.05, off=1.05, pitch=62, velocity=82)], 1.25, c_d, details=True)
            mod_d = det["drone"]
            r_norm, _ = _match_lufs(real_raw[:min(len(real_raw), len(mod_d))], -23.0)
            m_norm, _ = _match_lufs(mod_d, -23.0)
            fr = measure_acoustic_note(r_norm, r_norm[round(0.15 * len(r_norm)):round(0.85 * len(r_norm))], float(r["f0"]), SR, is_cylindrical=True)
            fm = measure_acoustic_note(m_norm, m_norm[round(0.25 * SR):round(0.95 * SR)], float(r["f0"]), SR, is_cylindrical=True)
            if fr is None or fm is None:
                continue
            d_rows.append(dict(
                pitch=r["pitch"], f0_real=fr["f0"], f0_model=fm["f0"],
                pitch_err_cents=round(1200.0 * math.log2(fm["f0"] / fr["f0"]), 2),
                third_oct_rmse_active_db=round(active_third_oct_rmse(fr["third_oct_db"], fm["third_oct_db"], float(fr["f0"])), 2),
                hnr_real_db=fr["hnr_db"], hnr_model_db=fm["hnr_db"],
                real_toct=fr["third_oct_db"], model_toct=fm["third_oct_db"],
            ))
            d_pairs.extend([r_norm, gap, m_norm, big_gap])
        if d_pairs:
            dp_all = np.concatenate(d_pairs)
            pk = float(np.max(np.abs(dp_all)))
            sf.write(out_dir / "arghul-drone-real-vs-model.wav", (dp_all * (0.92 / pk if pk > 0.92 else 1.0)).astype(np.float32), SR, subtype="FLOAT")
        if d_rows:
            drone_eval = dict(
                n_heldout=len(d_rows),
                third_oct_rmse_active_db=round(float(np.mean([x["third_oct_rmse_active_db"] for x in d_rows])), 2),
                pitch_mae_cents=round(float(np.mean([abs(x["pitch_err_cents"]) for x in d_rows])), 2),
                per_clip=d_rows,
            )

    # Quarter-tone maqam & pitchwheel verification
    bayati = maqam.parse_tuning({"maqam": "bayati", "tonic": "D"})
    hijaz = maqam.parse_tuning({"maqam": "hijaz", "tonic": "D"})
    y_bay = mizmar.render([dict(time=0.05, off=0.85, pitch=64, velocity=82)], 1.05, c_mel, tuning=bayati)
    y_hij = mizmar.render([dict(time=0.05, off=0.85, pitch=71, velocity=82)], 1.05, c_mel, tuning=hijaz)
    y_pw = mizmar.render([dict(time=0.05, off=0.85, pitch=64, velocity=82)], 1.05, c_mel, bends=[dict(time=0.0, cents=-50.0)])
    ehf_hz = 440.0 * (2.0 ** ((63.5 - 69.0) / 12.0))
    bhf_hz = 440.0 * (2.0 ** ((70.5 - 69.0) / 12.0))
    m_bay = measure_acoustic_note(y_bay, y_bay[round(0.24 * SR):round(0.78 * SR)], ehf_hz, SR, is_cylindrical=is_cyl)
    m_hij = measure_acoustic_note(y_hij, y_hij[round(0.24 * SR):round(0.78 * SR)], bhf_hz, SR, is_cylindrical=is_cyl)
    m_pw = measure_acoustic_note(y_pw, y_pw[round(0.24 * SR):round(0.78 * SR)], ehf_hz, SR, is_cylindrical=is_cyl)
    qt_audit = dict(
        bayati_e_half_flat_err_cents=round(1200.0 * math.log2(m_bay["f0"] / ehf_hz), 2) if m_bay else None,
        hijaz_b_half_flat_err_cents=round(1200.0 * math.log2(m_hij["f0"] / bhf_hz), 2) if m_hij else None,
        pitchwheel_m2048_err_cents=round(1200.0 * math.log2(m_pw["f0"] / ehf_hz), 2) if m_pw else None,
    )

    # Full-compass speaking & pitch audit across all semitones at pp, mf, ff
    low, high = int(cfg["compass"][0]), int(cfg["compass"][1])
    max_abs_cents = 0.0
    non_speaking = []
    for p in range(low, high + 1):
        for v in (32, 76, 112):
            y_t = mizmar.render([dict(time=0.05, off=0.80, pitch=p, velocity=v)], 1.0, c_mel)
            ft = note_features(y_t, SR, 440.0 * (2.0 ** ((p - 69.0) / 12.0)))
            if ft is None or abs(ft["cents"]) > 20.0 or float(np.max(np.abs(y_t))) >= 1.0:
                non_speaking.append((p, v, ft and round(ft["cents"], 1)))
            else:
                max_abs_cents = max(max_abs_cents, abs(ft["cents"]))

    active_mean = round(float(np.mean([r["third_oct_rmse_active_db"] for r in per_note])), 2) if per_note else None
    full_mean = round(float(np.mean([r["third_oct_rmse_full_db"] for r in per_note])), 2) if per_note else None
    return dict(
        preset=preset_name,
        n_heldout_evaluated=len(per_note),
        third_oct_rmse_active_db=active_mean,
        third_oct_rmse_full_db=full_mean,
        third_oct_rmse_db=active_mean,
        harm_rmse_db=round(float(np.mean([r["harm_rmse_db"] for r in per_note])), 2) if per_note else None,
        hnr_real_median_db=round(float(np.median([r["hnr_real_db"] for r in per_note])), 2) if per_note else None,
        hnr_model_median_db=round(float(np.median([r["hnr_model_db"] for r in per_note])), 2) if per_note else None,
        odd_even_real_median_db=round(float(np.median([r["odd_even_db"] if "odd_even_db" in r else r["odd_even_real_db"] for r in per_note])), 2) if per_note else None,
        odd_even_model_median_db=round(float(np.median([r["odd_even_model_db"] for r in per_note])), 2) if per_note else None,
        pitch_mae_cents=round(float(np.mean([abs(r["pitch_err_cents"]) for r in per_note])), 2) if per_note else None,
        lufs_max_diff_lu=round(float(max(abs(r["lufs_real"] - r["lufs_model"]) for r in per_note)), 3) if per_note else None,
        compass_max_abs_cents=round(max_abs_cents, 2),
        compass_non_speaking=non_speaking,
        quarter_tone_and_pitchwheel=qt_audit,
        drone_heldout=drone_eval,
        per_note=per_note,
        _plot_pair=best_pair_for_plot,
    )


def plot_diagnostic_4panel(miz_eval: dict[str, Any], arg_eval: dict[str, Any], out_png: Path) -> None:
    """Create 4-panel held-out diagnostic figure: spectrograms, active 1/3-oct spectrum, and envelope."""
    plot_pair = miz_eval.get("_plot_pair") or arg_eval.get("_plot_pair")
    if plot_pair is None:
        return
    r_sig, m_sig, row = plot_pair

    def _a_weight_db(f):
        f2 = np.asarray(f, dtype=np.float64) ** 2
        ra = (12194 ** 2) * (f2 ** 2) / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194 ** 2))
        return 20.0 * np.log10(np.maximum(ra, 1e-12)) + 2.0

    def _mean_active_spectrum(rows_list):
        r_mat, m_mat = [], []
        for x in rows_list:
            f0 = float(x["f0_real"])
            ok = THIRD_OCT_HZ >= 0.85 * f0
            r_v = np.where(ok, np.asarray(x["real_toct"], dtype=np.float64), np.nan)
            m_v = np.where(ok, np.asarray(x["model_toct"], dtype=np.float64), np.nan)
            r_mat.append(r_v)
            m_mat.append(m_v)
        return np.nanmean(np.stack(r_mat), axis=0), np.nanmean(np.stack(m_mat), axis=0)

    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.1))
    n, hop = 2048, 256
    f_spec = np.fft.rfftfreq(n, 1.0 / SR)
    aw = _a_weight_db(f_spec)

    for ax, sig, ttl in (
        (axes[0], r_sig, f"Held-out Real Mizmar (MIDI {row['pitch']}, {row['f0_real']:.0f} Hz)"),
        (axes[1], m_sig, f"Fitted Model Mizmar ({row['f0_model']:.0f} Hz, {row['pitch_err_cents']:+.1f}c)"),
    ):
        frames = np.lib.stride_tricks.sliding_window_view(sig, n)[::hop] * np.hanning(n)
        S = 20.0 * np.log10(np.abs(np.fft.rfft(frames, axis=1)) + 1e-9) + aw
        S -= S.max()
        ax.imshow(S.T, origin="lower", aspect="auto", vmin=-75, vmax=0, cmap="magma",
                  extent=[0, len(sig) / SR, 0, SR / 2])
        ax.set_ylim(0, 9000)
        ax.set_title(ttl, fontsize=9)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Hz (A-weighted)")

    ax = axes[2]
    if miz_eval["per_note"]:
        r_m, m_m = _mean_active_spectrum(miz_eval["per_note"])
        ax.semilogx(THIRD_OCT_HZ, r_m, "o-", color="#111111", lw=1.6, ms=3.5, label="Mizmar real (f >= 0.85 f0)")
        ax.semilogx(THIRD_OCT_HZ, m_m, "s-", color="#d95f02", lw=1.6, ms=3.5,
                    label=f"Mizmar model ({miz_eval['third_oct_rmse_active_db']:.1f} dB)")
    if arg_eval["per_note"]:
        ar, am = _mean_active_spectrum(arg_eval["per_note"])
        ax.semilogx(THIRD_OCT_HZ, ar, "--", color="#7570b3", lw=1.2, alpha=0.85, label="Arghul cyl. real")
        ax.semilogx(THIRD_OCT_HZ, am, ":", color="#1b9e77", lw=1.6,
                    label=f"Arghul cyl. model ({arg_eval['third_oct_rmse_active_db']:.1f} dB)")
    ax.set_xlim(150, 10500)
    ax.set_ylim(-54, 2)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("1/3-oct level (dB re active)")
    ax.set_title("Held-out Active 1/3-Oct Spectrum", fontsize=9)
    ax.legend(fontsize=7.0, loc="lower left")
    ax.grid(True, which="both", alpha=0.25)

    ax = axes[3]
    for sig, lbl, col in ((r_sig, f"Real (HNR {row['hnr_real_db']:.1f} dB)", "#111111"),
                          (m_sig, f"Model (HNR {row['hnr_model_db']:.1f} dB)", "#d95f02")):
        e = envelope_db(sig)
        ax.plot(np.arange(len(e)) * 0.01, e - e.max(), color=col, lw=1.5, label=lbl)
    ax.set_ylim(-55, 3)
    ax.set_xlim(0, min(1.5, len(m_sig) / SR))
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Envelope (dB re peak)")
    qt = miz_eval["quarter_tone_and_pitchwheel"]
    ax.set_title(
        f"Envelope & Maqam (Bayati {qt['bayati_e_half_flat_err_cents']}c, Hijaz {qt['hijaz_b_half_flat_err_cents']}c)",
        fontsize=8.3,
    )
    ax.legend(fontsize=7.8)
    ax.grid(alpha=0.25)

    d_rmse = arg_eval["drone_heldout"]["third_oct_rmse_active_db"] if arg_eval.get("drone_heldout") else None
    fig.suptitle(
        f"Soundbench Mizmar & Arghul — Held-Out Evaluation (-23 LUFS, active f >= 0.85 f0) | "
        f"Mizmar RMSE={miz_eval['third_oct_rmse_active_db']} dB (pitch MAE {miz_eval['pitch_mae_cents']}c) | "
        f"Arghul cyl={arg_eval['third_oct_rmse_active_db']} dB, drone={d_rmse} dB",
        fontsize=9.8, y=1.02,
    )
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)


def render_etude(miz_cfg: dict[str, Any], arg_cfg: dict[str, Any], out_wav: Path) -> None:
    """Render a 14.6s Sa'idi Egyptian Hijaz mizmar + Bayati drone-arghul showcase."""
    hijaz = maqam.parse_tuning({"maqam": "hijaz", "tonic": "D", "nuance": "traditional"})
    miz_notes = [
        dict(time=0.08, off=0.82, pitch=62, velocity=92),
        dict(time=0.84, off=1.22, pitch=63, velocity=86),
        dict(time=1.24, off=1.88, pitch=66, velocity=98),
        dict(time=1.90, off=2.36, pitch=67, velocity=102),
        dict(time=2.38, off=2.92, pitch=69, velocity=106),
        dict(time=2.94, off=3.34, pitch=69, velocity=104),
        dict(time=3.36, off=3.86, pitch=71, velocity=100),
        dict(time=3.88, off=4.34, pitch=72, velocity=108),
        dict(time=4.36, off=5.02, pitch=74, velocity=114),
        dict(time=5.04, off=5.42, pitch=72, velocity=102),
        dict(time=5.44, off=5.84, pitch=69, velocity=96),
        dict(time=5.86, off=6.28, pitch=66, velocity=92),
        dict(time=6.30, off=6.68, pitch=63, velocity=88),
        dict(time=6.70, off=7.30, pitch=62, velocity=90),
    ]
    miz_ccs = [
        dict(time=0.0, control=2, value=98),
        dict(time=1.2, control=1, value=55),
        dict(time=2.4, control=2, value=108),
        dict(time=4.3, control=1, value=82),
        dict(time=6.6, control=1, value=45),
        dict(time=6.8, control=2, value=88),
    ]
    miz_bends = [
        dict(time=0.0, cents=0.0),
        dict(time=4.60, cents=28.0),
        dict(time=4.85, cents=0.0),
    ]

    bayati = maqam.parse_tuning({"maqam": "bayati", "tonic": "D"})
    arg_notes = [
        dict(time=7.75, off=8.55, pitch=62, velocity=86),
        dict(time=8.57, off=9.12, pitch=64, velocity=90),
        dict(time=9.14, off=9.65, pitch=65, velocity=94),
        dict(time=9.67, off=10.30, pitch=67, velocity=98),
        dict(time=10.32, off=10.85, pitch=69, velocity=100),
        dict(time=11.05, off=11.55, pitch=67, velocity=92),
        dict(time=11.57, off=12.05, pitch=65, velocity=90),
        dict(time=12.07, off=12.60, pitch=64, velocity=88),
        dict(time=12.62, off=13.00, pitch=64, velocity=86),
        dict(time=13.02, off=13.95, pitch=62, velocity=84),
    ]
    arg_ccs = [
        dict(time=7.7, control=2, value=96),
        dict(time=7.7, control=20, value=127),
        dict(time=7.7, control=21, value=50),
        dict(time=9.6, control=1, value=50),
        dict(time=13.2, control=2, value=84),
    ]

    total_s = 14.6
    y_miz = mizmar.render(miz_notes, total_s, miz_cfg, controls=miz_ccs, bends=miz_bends, tuning=hijaz, track_id=0)
    y_arg = mizmar.render(arg_notes, total_s, arg_cfg, controls=arg_ccs, tuning=bayati, track_id=1)
    mix = y_miz + y_arg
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
    ap.add_argument("--presets-dir", type=Path, default=preset_path("mizmar").parent)
    ap.add_argument("--sobol", type=int, default=192)
    ap.add_argument("--de-pop", type=int, default=48)
    ap.add_argument("--de-gens", type=int, default=28)
    ap.add_argument("--cma-pop", type=int, default=32)
    ap.add_argument("--cma-gens", type=int, default=28)
    ap.add_argument("--grad-steps", type=int, default=300)
    ap.add_argument("--default-only", action="store_true",
                    help="Preserve saved arghul.toml bit-for-bit and refit only mizmar/default.toml")
    args = ap.parse_args()

    t_start = time.perf_counter()
    results: dict[str, Any] = {}
    fitted_cfgs: dict[str, dict[str, Any]] = {}
    evals: dict[str, dict[str, Any]] = {}

    aud_presets = args.auditions_dir / "presets"
    aud_presets.mkdir(parents=True, exist_ok=True)
    args.presets_dir.mkdir(parents=True, exist_ok=True)

    for preset_name in ("default", "arghul"):
        preset_toml = args.presets_dir / f"{preset_name}.toml"
        base_cfg = mizmar.load_config(path=preset_toml)
        train, held, shas = extract_melody_dataset(preset_name, args.work_dir, base_cfg["compass"])

        held_drones: list[dict] = []
        drone_fit_log = None
        if args.default_only and preset_name == "arghul":
            print("[arghul] --default-only: preserving saved arghul.toml bit-for-bit", flush=True)
            _, held_drones, drone_shas = extract_drone_dataset(args.work_dir)
            shas.update(drone_shas)
            cfg_cal = base_cfg
            fit_log = dict(preserved=True)
            shutil.copy2(preset_toml, aud_presets / "arghul.toml")
        else:
            cfg_fit, fit_log = fit_melody_gpu(
                preset_name, train, base_cfg,
                sobol_samples=args.sobol, de_pop=args.de_pop, de_gens=args.de_gens,
                cma_pop=args.cma_pop, cma_gens=args.cma_gens, grad_steps=args.grad_steps,
                seed=7 if preset_name == "default" else 19,
            )
            if preset_name == "arghul":
                train_d, held_drones, drone_shas = extract_drone_dataset(args.work_dir)
                shas.update(drone_shas)
                cfg_fit, drone_fit_log = fit_arghul_drone_gpu(
                    train_d, cfg_fit,
                    sobol_samples=max(96, args.sobol // 2),
                    de_pop=max(24, args.de_pop // 2), de_gens=max(20, args.de_gens - 4),
                    cma_pop=max(20, args.cma_pop // 2), cma_gens=max(20, args.cma_gens - 4),
                    grad_steps=max(200, args.grad_steps - 60),
                    seed=31,
                )
            cfg_cal = calibrate_compass_and_gain(cfg_fit, target_peak=0.50)
            mizmar.validate_config(cfg_cal)
            toml_text = tomli_w.dumps(cfg_cal)
            preset_toml.write_text(toml_text)
            (aud_presets / f"{preset_name}.toml").write_text(toml_text)

        parity = verify_numba_jax_parity(cfg_cal)
        print(
            f"[{preset_name}] Numba-vs-JAX parity: f64_rms_rel={parity['f64_rms_rel_err']:.2e}, "
            f"f32_spec_med={parity['f32_spec_median_db']:.3f} dB, rad_f64={parity['radiation_f64_rms_rel_err']:.2e}",
            flush=True,
        )
        if parity["f64_rms_rel_err"] >= 1e-9 or parity["radiation_f64_rms_rel_err"] >= 1e-9:
            raise RuntimeError(f"Numba-vs-JAX float64 parity failed: {parity}")

        fitted_cfgs[preset_name] = cfg_cal

        ev = evaluate_heldout(preset_name, cfg_cal, held, args.auditions_dir, held_drones=held_drones)
        evals[preset_name] = ev
        ev_clean = {k: v for k, v in ev.items() if not k.startswith("_")}
        entry = dict(fit=fit_log, parity=parity, heldout=ev_clean, source_sha256=shas)
        if drone_fit_log is not None:
            entry["drone_fit"] = drone_fit_log
        results[preset_name] = entry
        print(
            f"[{preset_name}] HELD-OUT: active 1/3-oct RMSE={ev['third_oct_rmse_active_db']} dB "
            f"(full={ev['third_oct_rmse_full_db']} dB), harm RMSE={ev['harm_rmse_db']} dB, "
            f"odd/even {ev['odd_even_real_median_db']} vs {ev['odd_even_model_median_db']} dB, "
            f"pitch MAE={ev['pitch_mae_cents']}c, compass non-speaking={len(ev['compass_non_speaking'])}",
            flush=True,
        )

    plot_diagnostic_4panel(evals["default"], evals["arghul"], args.auditions_dir / "diagnostic.png")
    render_etude(fitted_cfgs["default"], fitted_cfgs["arghul"], args.auditions_dir / "etude.wav")

    results["wall_seconds"] = round(time.perf_counter() - t_start, 1)
    (args.auditions_dir / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"ALL DONE in {results['wall_seconds']}s -> {args.auditions_dir}", flush=True)


if __name__ == "__main__":
    main()
