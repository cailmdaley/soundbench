"""Acoustic evaluation harness for real and synthesized singing voices.

Draws directly from the proven measurements in `folk-variations/scripts/models/voice4/`
(`thin.py`, `beauty.py`, `natural.py`, `repeat.py`), `measure_real_singing.py`, and
`soundbench/scripts/voice_harshness.py`.

Every physical sub-metric is extracted per take and compared explicitly between takes
(never hidden inside an opaque scalar):
  1. Multi-resolution log-STFT (1/6-oct) & log-mel spectral envelope (0.08-8 kHz, loudness-normed)
  2. 6-band perceptual balance (dB re total 0.08-10 kHz):
     80-500, 500-1000, 1000-2000, 2000-3500 (singer's formant), 3500-6000, 6000-10000 Hz
  3. Harmonic envelope up to 6 kHz, H1-H2 (dB), alpha_ratio (1-5 kHz vs 0.05-1 kHz, dB),
     singer's formant peak above flanks, and harmonic unevenness (`thin.py`)
  4. Inter-partial noise floor / valley-to-harmonic SNR by band (`thin.py` + `natural.py`),
     plus Praat HNR / jitter / shimmer on stable plateaus
  5. Dynamic messa di voce coupling: delta(alpha)/delta(L) (dB/dB), delta(H1-H2)/delta(L),
     ring-follows-level slope, and dynamic range (dB)
  6. Vibrato & temporal dynamics: pitch vibrato rate & extent (cents), pitch wander & jitter,
     AM depth (4-8 Hz & 0.5-3.5 Hz, dB), per-partial level modulation (dB), onset attack/swell/
     fall & scoop (`beauty.py`), and 16-cycle phase-warped waveform decorrelation under pitch
     motion (`repeat.py`)
  7. Pitch accuracy (median |f0 error| in cents via Parselmouth) & harshness (DIN 45692
     sharpness p95 via mosqito, plus presence/glare/purity p95 and whistle fraction)
"""
from __future__ import annotations

import argparse
import json
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import parselmouth
import soundfile as sf
from parselmouth.praat import call as praat_call
from scipy.ndimage import median_filter
from scipy.signal import butter, resample_poly, sosfiltfilt, welch

ANALYSIS_SR = 44100
FPS = 200  # 5 ms hop for pitch and dynamic tracks
HOP_S = 1.0 / FPS

PERCEPTUAL_BANDS: tuple[tuple[int, int], ...] = (
    (80, 500),
    (500, 1000),
    (1000, 2000),
    (2000, 3500),
    (3500, 6000),
    (6000, 10000),
)
BAND_NAMES: tuple[str, ...] = (
    "80_500",
    "500_1000",
    "1000_2000",
    "2000_3500",
    "3500_6000",
    "6000_10000",
)

REPEAT_BANDS: tuple[tuple[int, int], ...] = (
    (150, 700),
    (700, 1500),
    (1500, 2800),
    (2800, 4500),
    (4500, 7000),
    (7000, 11000),
)
REPEAT_LAGS: tuple[int, ...] = (1, 4, 16)
REPEAT_MOVE_BINS: tuple[tuple[int, int], ...] = ((0, 5), (5, 15), (15, 35), (35, 70))

# Fixed log-frequency grids for comparing spectral and harmonic envelopes across singers/f0s
ENV_MEL_N = 64
ENV_LOGF_N = 64
ENV_FMIN = 80.0
ENV_FMAX = 8000.0
HARM_GRID_N = 48
HARM_GRID_HZ = np.geomspace(120.0, 6000.0, HARM_GRID_N)


# ---------------------------------------------------------------------------
# Audio loading & pitch tracking
# ---------------------------------------------------------------------------

def load_mono(
    source: str | Path | tuple[np.ndarray, int],
    target_sr: int = ANALYSIS_SR,
    *,
    start_s: float | None = None,
    end_s: float | None = None,
) -> tuple[np.ndarray, int]:
    """Load mono float64 audio (optionally sliced to [start_s, end_s]) resampled cleanly to target_sr."""
    if isinstance(source, (str, Path)):
        info = sf.info(str(source))
        sr = int(info.samplerate)
        a = max(0, int(round((start_s or 0.0) * sr)))
        frames = -1 if end_s is None else max(0, int(round(end_s * sr)) - a)
        y, sr = sf.read(str(source), start=a, frames=frames, dtype="float64", always_2d=True)
        y = y.mean(axis=1)
    else:
        y, sr = source
        y = np.asarray(y, dtype=np.float64)
        if y.ndim > 1:
            y = y.mean(axis=0 if y.shape[0] < y.shape[1] else 1)
        a = max(0, int(round((start_s or 0.0) * sr)))
        b = len(y) if end_s is None else min(len(y), int(round(end_s * sr)))
        y = y[a:b]
    if len(y) > 0:
        y = y - np.mean(y)
    if sr != target_sr and len(y) > 0:
        g = gcd(int(sr), int(target_sr))
        y = resample_poly(y, int(target_sr) // g, int(sr) // g)
        sr = target_sr
    return np.asarray(y, dtype=np.float64), int(sr)


def load_f0_csv(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load two-column (time_s, f0_hz) ground-truth F0 CSV (e.g. vocadito)."""
    data = np.loadtxt(str(path), delimiter=",", dtype=np.float64)
    if data.ndim == 1:
        data = data[None, :]
    return data[:, 0], data[:, 1]


def track_pitch(
    y: np.ndarray,
    sr: int,
    *,
    voice_class: str = "unknown",
    pitch_floor: float | None = None,
    pitch_ceiling: float | None = None,
) -> tuple[np.ndarray, np.ndarray, parselmouth.Sound, parselmouth.Pitch]:
    """Praat autocorrelation pitch track at 200 Hz with octave-jump island cleanup."""
    if pitch_floor is None:
        pitch_floor = 65.0 if voice_class in ("male", "low_pitch") else (105.0 if voice_class in ("female", "high_pitch") else 65.0)
    if pitch_ceiling is None:
        pitch_ceiling = 750.0 if voice_class in ("male", "low_pitch") else (1200.0 if voice_class in ("female", "high_pitch") else 1100.0)
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=float(sr))
    pt = snd.to_pitch_ac(
        time_step=HOP_S,
        pitch_floor=pitch_floor,
        pitch_ceiling=pitch_ceiling,
        voicing_threshold=0.45,
        octave_cost=0.01,
        octave_jump_cost=0.55,
    )
    t = pt.xs()
    f0 = pt.selected_array["frequency"].astype(np.float64).copy()
    # Drop isolated octave-error islands (> 500 cents away from 150 ms running median)
    voiced = f0 > 0
    if voiced.sum() >= 15:
        cents = np.where(voiced, 1200.0 * np.log2(np.maximum(f0, 1.0) / 440.0), np.nan)
        med = np.nanmedian(cents)
        filled = np.where(np.isfinite(cents), cents, med)
        local = median_filter(filled, size=31, mode="nearest")
        f0[np.abs(cents - local) > 500.0] = 0.0
    return t, f0, snd, pt


def frame_rms_db(y: np.ndarray, sr: int, times: np.ndarray, win_s: float = 0.03) -> np.ndarray:
    """Frame RMS level (dB) aligned to `times`."""
    n = max(16, int(round(win_s * sr)))
    half = n // 2
    pad = np.pad(y, (half, half))
    cs = np.concatenate([[0.0], np.cumsum(pad ** 2)])
    idx = np.clip(np.round(times * sr).astype(int), 0, len(y))
    energy = (cs[idx + n] - cs[idx]) / n
    return 10.0 * np.log10(np.maximum(energy, 1e-16))


def _bool_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.nonzero(d == 1)[0].tolist(), np.nonzero(d == -1)[0].tolist()))


def sung_voiced_mask(f0: np.ndarray, level_db: np.ndarray, db_below_p95: float = 30.0) -> np.ndarray:
    """Active sung voiced frames (within 30 dB of voiced p95, islands >= 40 ms)."""
    voiced = f0 > 0
    if not voiced.any():
        return voiced
    ref = float(np.percentile(level_db[voiced], 95))
    keep = voiced & (level_db > ref - db_below_p95)
    for a, b in _bool_runs(keep):
        if b - a < 8:
            keep[a:b] = False
    return keep


def held_note_spans(f0: np.ndarray, min_dur_s: float = 0.35, max_semi: float = 1.5) -> list[tuple[int, int]]:
    """Voiced spans staying within `max_semi` semitones of their running median (`natural.py`)."""
    v = f0 > 0
    i = 0
    n = len(f0)
    out: list[tuple[int, int]] = []
    min_frames = int(round(min_dur_s * FPS))
    while i < n:
        if not v[i]:
            i += 1
            continue
        j = i
        while j < n and v[j]:
            win_med = float(np.median(f0[max(i, j - 40) : j + 1]))
            if abs(12.0 * np.log2(f0[j] / win_med)) >= max_semi:
                break
            j += 1
        if j - i >= min_frames:
            out.append((i, j))
        i = max(j, i + 1)
    return out


# ---------------------------------------------------------------------------
# Metric 1: Multi-resolution log-STFT & log-mel spectral envelope (80-8000 Hz)
# ---------------------------------------------------------------------------

def _mel_filterbank(sr: int, n_fft: int, n_mels: int = ENV_MEL_N, fmin: float = ENV_FMIN, fmax: float = ENV_FMAX) -> np.ndarray:
    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    edges = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float64)
    for k in range(n_mels):
        lo, mid, hi = edges[k], edges[k + 1], edges[k + 2]
        up = (freqs - lo) / max(mid - lo, 1e-9)
        dn = (hi - freqs) / max(hi - mid, 1e-9)
        fb[k] = np.maximum(0.0, np.minimum(up, dn))
    row_sum = fb.sum(axis=1, keepdims=True)
    return fb / np.maximum(row_sum, 1e-12)


def _logf_filterbank(sr: int, n_fft: int, n_bins: int = ENV_LOGF_N, fmin: float = ENV_FMIN, fmax: float = ENV_FMAX) -> np.ndarray:
    """Triangular log-frequency filterbank (~1/9-octave across 80-8000 Hz)."""
    edges = np.geomspace(fmin, fmax, n_bins + 2)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    fb = np.zeros((n_bins, len(freqs)), dtype=np.float64)
    for k in range(n_bins):
        lo, mid, hi = edges[k], edges[k + 1], edges[k + 2]
        up = (freqs - lo) / max(mid - lo, 1e-9)
        dn = (hi - freqs) / max(hi - mid, 1e-9)
        fb[k] = np.maximum(0.0, np.minimum(up, dn))
    row_sum = fb.sum(axis=1, keepdims=True)
    return fb / np.maximum(row_sum, 1e-12)


_FB_CACHE: dict[tuple, np.ndarray] = {}


def _get_fb(kind: str, sr: int, n_fft: int) -> np.ndarray:
    key = (kind, sr, n_fft)
    if key not in _FB_CACHE:
        _FB_CACHE[key] = _mel_filterbank(sr, n_fft) if kind == "mel" else _logf_filterbank(sr, n_fft)
    return _FB_CACHE[key]


def extract_spectral_envelopes(y: np.ndarray, sr: int, times: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    """Loudness-normalized multi-resolution log-mel and log-STFT envelopes over 80-8000 Hz."""
    idx = np.flatnonzero(mask)
    if len(idx) < 4:
        return {"mel_1024_db": None, "mel_4096_db": None, "logf_2048_db": None}
    # Subsample at 10 ms hop (step=2) for speed
    idx = idx[::2]
    out: dict[str, Any] = {}
    specs = (("mel_1024_db", "mel", 1024), ("mel_4096_db", "mel", 4096), ("logf_2048_db", "logf", 2048))
    for name, kind, n_fft in specs:
        win = np.hanning(n_fft)
        fb = _get_fb(kind, sr, n_fft)
        acc = np.zeros(fb.shape[0], dtype=np.float64)
        cnt = 0
        for k in idx:
            c = int(round(times[k] * sr))
            a = c - n_fft // 2
            b = a + n_fft
            if a < 0 or b > len(y):
                continue
            p = np.abs(np.fft.rfft(y[a:b] * win)) ** 2
            acc += fb @ p
            cnt += 1
        if cnt == 0:
            out[name] = None
            continue
        acc /= cnt
        db = 10.0 * np.log10(np.maximum(acc, 1e-18))
        # Loudness-normalize to 0 dB total energy across the 80-8000 Hz envelope
        tot_db = 10.0 * np.log10(np.maximum(acc.sum(), 1e-18))
        out[name] = np.round(db - tot_db, 3).tolist()
    return out


# ---------------------------------------------------------------------------
# Metrics 2, 3, 4: 6-band balance, harmonic envelope, H1-H2, alpha ratio,
#                  inter-partial valley-to-harmonic SNR & noise floor
# ---------------------------------------------------------------------------

def extract_harmonic_and_band_features(
    y: np.ndarray,
    sr: int,
    times: np.ndarray,
    f0: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    """Pitch-synchronous 8-period Blackman analysis (`thin.py` + `natural.py` style)."""
    idx = np.flatnonzero(mask)
    if len(idx) < 4:
        return {}
    step = max(1, len(idx) // 120)
    band_e_list = []
    valley_snr_list = []
    valley_nr_list = []
    h_grid_list = []
    h12_list = []
    h1_tot_list = []
    alpha_list = []
    sf_peak_list = []
    rough_list = []

    for k in idx[::step]:
        fk = float(f0[k])
        if fk <= 40.0:
            continue
        n = int(round(sr * 8.0 / fk))
        if n < 64 or n > len(y):
            continue
        s = int(round(times[k] * sr)) - n // 2
        if s < 0 or s + n > len(y):
            continue
        w = np.blackman(n)
        X = np.abs(np.fft.rfft(y[s : s + n] * w)) ** 2
        hz = np.arange(len(X)) * (sr / n)
        q = hz / fk
        dist = np.abs(q - np.round(q))

        tot_10k = float(X[(hz >= 80.0) & (hz < 10000.0)].sum()) + 1e-18
        b_e = [float(X[(hz >= lo) & (hz < hi)].sum()) + 1e-18 for lo, hi in PERCEPTUAL_BANDS]
        band_e_list.append(10.0 * np.log10(np.asarray(b_e) / tot_10k))

        v_snr = []
        v_nr = []
        for lo, hi in PERCEPTUAL_BANDS:
            in_b = (hz >= lo) & (hz < hi)
            h_bins = in_b & (dist < 0.20)
            v_bins = in_b & (dist > 0.42)
            if h_bins.any() and v_bins.any():
                hm = float(X[h_bins].mean())
                vm = float(X[v_bins].mean())
                v_snr.append(10.0 * np.log10((hm + 1e-20) / (vm + 1e-20)))
                v_nr.append(10.0 * np.log10((vm + 1e-20) / tot_10k * 1000.0))
            else:
                v_snr.append(np.nan)
                v_nr.append(np.nan)
        valley_snr_list.append(v_snr)
        valley_nr_list.append(v_nr)

        # Alpha ratio (1-5 kHz vs 50-1000 Hz)
        p_lo = float(X[(hz >= 50.0) & (hz < 1000.0)].sum()) + 1e-18
        p_hi = float(X[(hz >= 1000.0) & (hz < 5000.0)].sum()) + 1e-18
        alpha_list.append(10.0 * np.log10(p_hi / p_lo))

        # Singer's formant peak above flanking bands (2.5-3.5 kHz vs 1.5-2.5 & 3.5-4.5 kHz per Hz)
        sf_c = float(X[(hz >= 2500.0) & (hz < 3500.0)].mean()) + 1e-18
        sf_flank = 0.5 * (
            float(X[(hz >= 1500.0) & (hz < 2500.0)].mean())
            + float(X[(hz >= 3500.0) & (hz < 4500.0)].mean())
        ) + 1e-18
        sf_peak_list.append(10.0 * np.log10(sf_c / sf_flank))

        # Individual harmonics up to 6 kHz (with 8-period FFT, harmonic h sits at bin 8*h)
        max_h = min(60, int(6000.0 / fk), (len(X) - 3) // 8)
        if max_h >= 4:
            h_idx = np.arange(1, max_h + 1)
            h_pow = np.array([X[8 * h - 2 : 8 * h + 3].sum() + 1e-18 for h in h_idx], dtype=np.float64)
            h_db = 10.0 * np.log10(h_pow)
            h12_list.append(float(h_db[0] - h_db[1]))
            h1_tot_list.append(float(h_db[0] - 10.0 * np.log10(tot_10k)))

            # Normalize harmonic envelope to total harmonic energy up to 6 kHz
            h_rel = h_db - 10.0 * np.log10(h_pow.sum())
            h_freqs = h_idx * fk
            # Interpolate onto HARM_GRID_HZ within [fk, h_freqs[-1]]
            grid_vals = np.full(len(HARM_GRID_HZ), np.nan)
            valid = (HARM_GRID_HZ >= fk) & (HARM_GRID_HZ <= h_freqs[-1])
            if valid.any():
                grid_vals[valid] = np.interp(np.log2(HARM_GRID_HZ[valid]), np.log2(h_freqs), h_rel)
            h_grid_list.append(grid_vals)

            # Harmonic unevenness below 5 kHz (`thin.py` `rough`)
            below5 = h_freqs < 5000.0
            if below5.sum() >= 7:
                e = h_db[below5]
                sm = np.convolve(np.pad(e, 3, mode="edge"), np.ones(7) / 7.0, mode="valid")
                rough_list.append(float(np.std(e - sm)))

    if not band_e_list:
        return {}

    band_arr = np.asarray(band_e_list)
    vsnr_arr = np.asarray(valley_snr_list)
    vnr_arr = np.asarray(valley_nr_list)
    band_med = np.nanmedian(band_arr, axis=0)
    vsnr_med = [float(np.nanmedian(vsnr_arr[:, j])) if np.isfinite(vsnr_arr[:, j]).any() else None for j in range(len(BAND_NAMES))]
    vnr_med = [float(np.nanmedian(vnr_arr[:, j])) if np.isfinite(vnr_arr[:, j]).any() else None for j in range(len(BAND_NAMES))]

    harm_env = None
    if h_grid_list:
        hg = np.asarray(h_grid_list)
        harm_env = [
            round(float(np.nanmedian(hg[:, j])), 3) if np.isfinite(hg[:, j]).any() else None
            for j in range(hg.shape[1])
        ]

    # Mean valley-to-harmonic SNR across mid/high bands (1-6 kHz) as a clean scalar summary too
    mid_hi_vsnr = [v for v in vsnr_med[2:5] if v is not None]

    return {
        "band_balance_db": {name: round(float(val), 3) for name, val in zip(BAND_NAMES, band_med)},
        "valley_to_harmonic_snr_db": {
            name: (round(val, 3) if val is not None else None) for name, val in zip(BAND_NAMES, vsnr_med)
        },
        "valley_to_harmonic_snr_1k_6k_db": round(float(np.mean(mid_hi_vsnr)), 3) if mid_hi_vsnr else None,
        "inter_partial_noise_db": {
            name: (round(val, 3) if val is not None else None) for name, val in zip(BAND_NAMES, vnr_med)
        },
        "h1_h2_db": round(float(np.nanmedian(h12_list)), 3) if h12_list else None,
        "h1_re_total_db": round(float(np.nanmedian(h1_tot_list)), 3) if h1_tot_list else None,
        "alpha_ratio_db": round(float(np.nanmedian(alpha_list)), 3) if alpha_list else None,
        "singers_formant_peak_db": round(float(np.nanmedian(sf_peak_list)), 3) if sf_peak_list else None,
        "harmonic_unevenness_db": round(float(np.nanmedian(rough_list)), 3) if rough_list else None,
        "harmonic_envelope_grid_db": harm_env,
    }


def extract_praat_voice_quality(
    snd: parselmouth.Sound,
    pt: parselmouth.Pitch,
    times: np.ndarray,
    spans: list[tuple[int, int]],
) -> dict[str, Any]:
    """Praat local jitter, local shimmer, and HNR on held plateaus (`measure_real_singing.py`)."""
    if not spans:
        return {"praat_jitter_pct": None, "praat_shimmer_pct": None, "praat_hnr_db": None}
    points = praat_call([snd, pt], "To PointProcess (cc)")
    harm = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=65.0)
    jits, shims, hnrs = [], [], []
    for a, b in spans:
        ta, tb = float(times[a]), float(times[b - 1])
        if tb - ta < 0.25:
            continue
        # Trim 10% at each edge to stay on plateau core
        pad = 0.1 * (tb - ta)
        ta, tb = ta + pad, tb - pad
        j = praat_call(points, "Get jitter (local)", ta, tb, 0.0001, 0.02, 1.3)
        s = praat_call([snd, points], "Get shimmer (local)", ta, tb, 0.0001, 0.02, 1.3, 1.6)
        h = praat_call(harm, "Get mean", ta, tb)
        if np.isfinite(j):
            jits.append(float(j * 100.0))
        if np.isfinite(s):
            shims.append(float(s * 100.0))
        if np.isfinite(h):
            hnrs.append(float(h))
    return {
        "praat_jitter_pct": round(float(np.median(jits)), 4) if jits else None,
        "praat_shimmer_pct": round(float(np.median(shims)), 4) if shims else None,
        "praat_hnr_db": round(float(np.median(hnrs)), 3) if hnrs else None,
    }


# ---------------------------------------------------------------------------
# Metric 5: Dynamic messa di voce coupling (spectral tilt vs level slope)
# ---------------------------------------------------------------------------

def extract_dynamic_coupling(
    y: np.ndarray,
    sr: int,
    times: np.ndarray,
    f0: np.ndarray,
    level_db: np.ndarray,
    mask: np.ndarray,
    spans: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Measure dynamic range and how alpha_ratio, H1-H2, and 2-4 kHz ring move with level.

    When multiple fixed-pitch held spans exist (e.g., multi-note messa di voce files), slopes
    are computed inside each fixed-pitch span >= 1.2s and aggregated by median so pitch changes
    do not confound dynamic spectral-tilt coupling.
    """
    idx = np.flatnonzero(mask)
    if len(idx) < 20:
        return {
            "dynamic_range_db": None,
            "alpha_vs_level_slope": None,
            "h1_h2_vs_level_slope": None,
            "ring_vs_level_slope": None,
            "crescendo_peak_frac": None,
        }

    size = int(round(0.04 * sr))
    nfft = 1 << int(np.ceil(np.log2(size * 2)))
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    win = np.hanning(size)
    m_lo = (freqs >= 50.0) & (freqs < 1000.0)
    m_hi = (freqs >= 1000.0) & (freqs < 5000.0)
    m_body = (freqs >= 50.0) & (freqs < 2000.0)
    m_ring = (freqs >= 2000.0) & (freqs < 4000.0)

    def _measure_indices(frame_indices: np.ndarray) -> tuple[float, float | None, float | None, float | None, float]:
        lv_v = level_db[frame_indices]
        dr = float(np.percentile(lv_v, 95) - np.percentile(lv_v, 5))
        sm_lv = np.convolve(np.pad(lv_v, 10, mode="edge"), np.ones(21) / 21.0, mode="valid")
        pk_frac = float(np.argmax(sm_lv) / max(len(sm_lv) - 1, 1))
        lv_s, alpha_s, h12_s, body_s, ring_s = [], [], [], [], []
        for k in frame_indices[::2]:
            c = int(round(times[k] * sr))
            a = c - size // 2
            if a < 0 or a + size > len(y):
                continue
            mag = np.abs(np.fft.rfft(y[a : a + size] * win, nfft)) ** 2
            p_lo = float(mag[m_lo].sum()) + 1e-18
            p_hi = float(mag[m_hi].sum()) + 1e-18
            alpha_s.append(10.0 * np.log10(p_hi / p_lo))
            body_s.append(10.0 * np.log10(float(mag[m_body].sum()) + 1e-18))
            ring_s.append(10.0 * np.log10(float(mag[m_ring].sum()) + 1e-18))
            lv_s.append(float(level_db[k]))
            fk = float(f0[k])
            if fk > 40.0:
                h1_m = (freqs > 0.88 * fk) & (freqs < 1.12 * fk)
                h2_m = (freqs > 1.88 * fk) & (freqs < 2.12 * fk)
                if h1_m.any() and h2_m.any():
                    h12_s.append(
                        10.0 * np.log10((float(mag[h1_m].max()) + 1e-18) / (float(mag[h2_m].max()) + 1e-18))
                    )
                else:
                    h12_s.append(np.nan)
            else:
                h12_s.append(np.nan)
        lv_arr = np.asarray(lv_s, dtype=np.float64)
        alpha_arr = np.asarray(alpha_s, dtype=np.float64)
        h12_arr = np.asarray(h12_s, dtype=np.float64)
        body_arr = np.asarray(body_s, dtype=np.float64)
        ring_arr = np.asarray(ring_s, dtype=np.float64)

        def _slope(x: np.ndarray, z: np.ndarray, min_span: float = 3.0) -> float | None:
            ok = np.isfinite(x) & np.isfinite(z)
            if ok.sum() < 20:
                return None
            xo, zo = x[ok], z[ok]
            if float(np.percentile(xo, 95) - np.percentile(xo, 5)) < min_span:
                return None
            return float(np.polyfit(xo, zo, 1)[0])

        return dr, _slope(lv_arr, alpha_arr), _slope(lv_arr, h12_arr), _slope(body_arr, ring_arr), pk_frac

    long_spans = [(a, b) for a, b in (spans or []) if (b - a) >= int(1.2 * FPS)]
    if len(long_spans) >= 2:
        drs, a_sl, h_sl, r_sl, pks = [], [], [], [], []
        for a, b in long_spans:
            sub_idx = np.arange(a, b)
            sub_idx = sub_idx[mask[sub_idx]]
            if len(sub_idx) < 40:
                continue
            dr, asl, hsl, rsl, pkf = _measure_indices(sub_idx)
            drs.append(dr)
            pks.append(pkf)
            if asl is not None:
                a_sl.append(asl)
            if hsl is not None:
                h_sl.append(hsl)
            if rsl is not None:
                r_sl.append(rsl)
        if drs:
            return {
                "dynamic_range_db": round(float(np.median(drs)), 3),
                "alpha_vs_level_slope": round(float(np.median(a_sl)), 4) if a_sl else None,
                "h1_h2_vs_level_slope": round(float(np.median(h_sl)), 4) if h_sl else None,
                "ring_vs_level_slope": round(float(np.median(r_sl)), 4) if r_sl else None,
                "crescendo_peak_frac": round(float(np.median(pks)), 3),
            }

    dr, asl, hsl, rsl, pkf = _measure_indices(idx)
    return {
        "dynamic_range_db": round(dr, 3),
        "alpha_vs_level_slope": round(asl, 4) if asl is not None else None,
        "h1_h2_vs_level_slope": round(hsl, 4) if hsl is not None else None,
        "ring_vs_level_slope": round(rsl, 4) if rsl is not None else None,
        "crescendo_peak_frac": round(pkf, 3),
    }


# ---------------------------------------------------------------------------
# Metric 6: Vibrato, AM, per-partial modulation, onset shape, 16-cycle repeat
# ---------------------------------------------------------------------------

def _band_rms_and_peak(x: np.ndarray, lo: float, hi: float, fs: float = FPS) -> tuple[float, float]:
    n = len(x)
    if n < 16:
        return np.nan, np.nan
    t = np.arange(n, dtype=np.float64)
    x = x - np.polyval(np.polyfit(t, x, 1), t)
    w = np.hanning(n)
    X = np.fft.rfft(x * w)
    q = np.fft.rfftfreq(n, 1.0 / fs)
    k = (q >= lo) & (q < hi)
    if not k.any():
        return np.nan, np.nan
    rms = float(np.sqrt(2.0 * (np.abs(X[k]) ** 2).sum() / ((w ** 2).sum() * n)))
    peak_hz = float(q[k][int(np.argmax(np.abs(X[k])))])
    return rms, peak_hz


def _smooth_hann(x: np.ndarray, n: int) -> np.ndarray:
    k = np.hanning(n + 2)[1:-1]
    k /= k.sum()
    return np.convolve(np.pad(x, n // 2, mode="edge"), k, mode="valid")[: len(x)]


def extract_temporal_and_vibrato(
    y: np.ndarray,
    sr: int,
    times: np.ndarray,
    f0: np.ndarray,
    level_db: np.ndarray,
    spans: list[tuple[int, int]],
) -> dict[str, Any]:
    """Vibrato, AM depth, per-partial level modulation, and onset/offset shape (`beauty.py` + `natural.py`)."""
    if not spans:
        return {
            "n_held_notes": 0,
            "vibrato_rate_hz": None,
            "vibrato_extent_cents": None,
            "pitch_wander_cents": None,
            "pitch_jitter_cents": None,
            "am_vib_db": None,
            "am_slow_db": None,
            "level_moves_db": None,
            "partial_mod_db": None,
            "onset_attack_db": None,
            "onset_swell_db": None,
            "offset_fall_db": None,
            "onset_scoop_cents": None,
            "onset_settle_ms": None,
        }

    nh = 30
    rows = []
    for a, b in spans:
        n = b - a
        g = f0[a:b]
        mid = slice(int(0.25 * n), int(0.80 * n))
        if (mid.stop - mid.start) < 20:
            continue
        f0_med = float(np.median(g[mid]))
        cents = 1200.0 * np.log2(g / f0_med)
        L = _smooth_hann(level_db[a:b], 9)

        # Pitch dynamics
        wander, _ = _band_rms_and_peak(cents[mid], 0.5, 3.5) if n > 80 else (np.nan, np.nan)
        vib_rms, vib_hz = _band_rms_and_peak(cents[mid], 3.8, 8.0) if n > 80 else (np.nan, np.nan)
        vib_ext = vib_rms * np.sqrt(2.0) if np.isfinite(vib_rms) else np.nan
        p_jit, _ = _band_rms_and_peak(cents[mid], 10.0, 60.0)

        # Amplitude modulation
        am_vib, _ = _band_rms_and_peak(level_db[a:b][mid], 4.0, 8.0) if n > 80 else (np.nan, np.nan)
        am_slow, _ = _band_rms_and_peak(level_db[a:b][mid], 0.5, 3.5) if n > 80 else (np.nan, np.nan)
        lev_moves = float(np.percentile(L[mid], 90) - np.percentile(L[mid], 10))

        # Onset & offset shape (`beauty.py`)
        sm_c = _smooth_hann(cents, 5)
        scoop = float(np.median(cents[min(2, n - 1) : min(10, n)]))
        settle_idx = next(
            (i for i in range(max(1, n - 12)) if (np.abs(sm_c[i : i + 12]) < 30.0).all()),
            n,
        )
        settle_ms = float(1000.0 / FPS * settle_idx)
        attack_db = float(np.median(L[mid]) - L[min(4, n - 1)])
        swell_db = float(L[mid].max() - L[min(int(0.12 * n), n - 1)])
        fall_db = float(np.median(L[mid]) - L[min(int(0.93 * n), n - 1)])

        # Per-partial level modulation on mid (`beauty.py`: 4-period Hann FFT at 100 Hz effective)
        part_mod = np.nan
        if (mid.stop - mid.start) >= 40:
            sub_idx = np.arange(a + mid.start, a + mid.stop, 2)
            A = np.full((len(sub_idx), nh), np.nan)
            for ii, k in enumerate(sub_idx):
                fk = float(f0[k])
                nw = int(round(sr * 4.0 / fk))
                s0 = int(round(times[k] * sr)) - nw // 2
                if nw < 32 or s0 < 0 or s0 + nw > len(y):
                    continue
                X = np.fft.rfft(y[s0 : s0 + nw] * np.hanning(nw)) / nw * 4.0
                hs = np.arange(1, nh + 1)
                hs = hs[4 * hs + 1 < len(X)]
                if len(hs):
                    bins = 4 * hs[:, None] + np.arange(-1, 2)
                    A[ii, hs - 1] = 10.0 * np.log10((np.abs(X[bins]) ** 2).sum(axis=1) + 1e-12)
            hz = f0_med * np.arange(1, nh + 1)
            if np.isfinite(A).any():
                med_peak = np.nanmedian(np.nanmax(A, axis=1))
                mods = []
                for h in range(nh):
                    if hz[h] >= 4500.0:
                        continue
                    col = A[:, h]
                    ok = np.isfinite(col)
                    if ok.sum() < 20 or float(np.nanmedian(col)) < med_peak - 45.0:
                        continue
                    col_f = np.interp(np.arange(len(col)), np.flatnonzero(ok), col[ok])
                    m_rms, _ = _band_rms_and_peak(col_f, 0.5, 9.0, fs=FPS / 2.0)
                    if np.isfinite(m_rms):
                        mods.append(m_rms)
                if mods:
                    part_mod = float(np.mean(mods))

        rows.append(
            dict(
                vibrato_rate_hz=vib_hz if (np.isfinite(vib_rms) and vib_rms > 10.0) else np.nan,
                vibrato_extent_cents=vib_ext,
                pitch_wander_cents=wander,
                pitch_jitter_cents=p_jit,
                am_vib_db=am_vib,
                am_slow_db=am_slow,
                level_moves_db=lev_moves,
                partial_mod_db=part_mod,
                onset_attack_db=attack_db,
                onset_swell_db=swell_db,
                offset_fall_db=fall_db,
                onset_scoop_cents=scoop,
                onset_settle_ms=settle_ms,
            )
        )

    if not rows:
        return {"n_held_notes": 0}
    out: dict[str, Any] = {"n_held_notes": len(rows)}
    for key in rows[0]:
        vals = [r[key] for r in rows if r[key] is not None and np.isfinite(r[key])]
        out[key] = round(float(np.median(vals)), 3) if vals else None
    return out


def extract_cycle_decorrelation(
    y: np.ndarray,
    sr: int,
    times: np.ndarray,
    f0: np.ndarray,
    spans: list[tuple[int, int]],
    *,
    n_phase: int = 128,
) -> dict[str, Any]:
    """Phase-warped waveform cycle correlation at lags 1, 4, 16 and by pitch motion (`repeat.py`)."""
    if not spans:
        return {
            "cycle_corr_lag1_mean": None,
            "cycle_corr_lag16_mean": None,
            "cycle_corr_lag16_by_band": None,
            "cycle_corr_lag16_by_pitch_move": None,
            "cycle_decorr_drop_0_to_35c": None,
        }
    # 2x oversample once so linear phase warping is accurate
    y2 = resample_poly(y, 2, 1)
    sr2 = sr * 2
    xs = np.arange(len(y2), dtype=np.float64) / sr2
    nyq = 0.48 * sr2
    band_sigs = [
        sosfiltfilt(butter(4, [lo, min(hi, nyq)], "band", fs=sr2, output="sos"), y2)
        for lo, hi in REPEAT_BANDS
    ]
    shift = max(2, n_phase // 12)
    lag_corrs = {L: [] for L in REPEAT_LAGS}
    moved_rows = []

    for a, b in spans:
        if b - a < 80:
            continue
        # Trim 80 ms on each end (like natural.py)
        aa, bb = a + 16, b - 16
        if bb - aa < 50:
            continue
        g = np.convolve(np.pad(f0[aa:bb], 2, mode="edge"), np.ones(5) / 5.0, mode="valid")
        u = np.linspace(times[aa], times[bb - 1], (bb - aa) * 10)
        ph = np.concatenate([[0.0], np.cumsum(np.interp(u[:-1], times[aa:bb], g) * np.diff(u))])
        C = int(ph[-1])
        if C < 30:
            continue
        at = np.interp(np.arange(C * n_phase) / n_phase, ph, u)
        z_bands = [np.interp(at, xs, sig) for sig in band_sigs]
        fc = np.interp(np.interp(np.arange(C) + 0.5, ph, u), times[aa:bb], g)

        # Sample up to 60 cycle starts per note for speed
        c_step = max(2, (C - 18) // 60)
        for L in REPEAT_LAGS:
            if C <= L + 2:
                continue
            r_mat = np.full((len(range(1, C - L - 1, c_step)), len(REPEAT_BANDS)), np.nan)
            for j, z in enumerate(z_bands):
                for row_i, c in enumerate(range(1, C - L - 1, c_step)):
                    p = z[c * n_phase : (c + 1) * n_phase]
                    q = np.lib.stride_tricks.sliding_window_view(
                        z[(c + L) * n_phase - shift : (c + L + 1) * n_phase + shift], n_phase
                    )
                    denom = np.sqrt((q ** 2).sum(axis=1) * (p @ p) + 1e-20)
                    r_mat[row_i, j] = float((q @ p / denom).max())
            lag_corrs[L].append(np.nanmedian(r_mat, axis=0))
            if L == 16:
                for row_i, c in enumerate(range(1, C - L - 1, c_step)):
                    dc = abs(1200.0 * np.log2(fc[c + L] / max(fc[c], 1e-6)))
                    moved_rows.append([dc] + r_mat[row_i].tolist())

    out: dict[str, Any] = {}
    for L in REPEAT_LAGS:
        if lag_corrs[L]:
            med = np.nanmedian(np.vstack(lag_corrs[L]), axis=0)
            out[f"cycle_corr_lag{L}_by_band"] = [round(float(x), 4) for x in med]
            # Mid-high harmonic region (1.5-7 kHz: bands 2,3,4) where loopiness hurts most
            out[f"cycle_corr_lag{L}_mean"] = round(float(np.nanmean(med[1:5])), 4)
        else:
            out[f"cycle_corr_lag{L}_by_band"] = None
            out[f"cycle_corr_lag{L}_mean"] = None

    by_move: dict[str, float | None] = {}
    if moved_rows:
        M = np.asarray(moved_rows, dtype=np.float64)
        for lo, hi in REPEAT_MOVE_BINS:
            sel = (M[:, 0] >= lo) & (M[:, 0] < hi)
            key = f"{lo}_{hi}c"
            if sel.sum() >= 8:
                by_move[key] = round(float(np.nanmedian(M[sel, 2:6])), 4)
            else:
                by_move[key] = None
    out["cycle_corr_lag16_by_pitch_move"] = by_move
    c0 = by_move.get("0_5c")
    c2 = by_move.get("15_35c")
    out["cycle_decorr_drop_0_to_35c"] = round(float(c0 - c2), 4) if (c0 is not None and c2 is not None) else None
    return out


# ---------------------------------------------------------------------------
# Metric 7: Pitch accuracy & Harshness (DIN 45692 sharpness + glare/purity/whistle)
# ---------------------------------------------------------------------------

def extract_pitch_metrics(
    times: np.ndarray,
    f0: np.ndarray,
    mask: np.ndarray,
    *,
    target_f0_hz: float | None = None,
    target_f0_track: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Pitch summary and median |f0 error| in cents against reference f0 (or stability if unlabelled)."""
    voiced = f0 > 0
    active = mask & voiced
    if active.sum() < 4:
        return {
            "median_f0_hz": None,
            "f0_iqr_cents": None,
            "pitch_error_median_cents": None,
            "pitch_error_p90_cents": None,
            "nearest_semitone_err_cents": None,
        }
    f_act = f0[active]
    f_med = float(np.median(f_act))
    cents_rel = 1200.0 * np.log2(f_act / f_med)
    q1, q3 = np.percentile(cents_rel, [25, 75])
    midi = 69.0 + 12.0 * np.log2(f_act / 440.0)
    semi_err = float(np.median(np.abs((midi - np.round(midi)) * 100.0)))

    err_med = None
    err_p90 = None
    if target_f0_track is not None:
        ref_t, ref_f = target_f0_track
        ref_interp = np.interp(times, ref_t, ref_f, left=0.0, right=0.0)
        both = (ref_interp > 0) & (f0 > 0)
        if both.sum() >= 5:
            abs_err = np.abs(1200.0 * np.log2(f0[both] / ref_interp[both]))
            err_med = round(float(np.median(abs_err)), 2)
            err_p90 = round(float(np.percentile(abs_err, 90)), 2)
    elif target_f0_hz is not None and target_f0_hz > 0:
        abs_err = np.abs(1200.0 * np.log2(f_act / target_f0_hz))
        err_med = round(float(np.median(abs_err)), 2)
        err_p90 = round(float(np.percentile(abs_err, 90)), 2)

    return {
        "median_f0_hz": round(f_med, 2),
        "f0_iqr_cents": round(float(q3 - q1), 2),
        "pitch_error_median_cents": err_med,
        "pitch_error_p90_cents": err_p90,
        "nearest_semitone_err_cents": round(semi_err, 2),
    }


def extract_harshness(y: np.ndarray, sr: int, *, compute_sharpness: bool = True) -> dict[str, Any]:
    """DIN 45692 sharpness p95 (mosqito) + presence/glare/purity p95 (`voice_harshness.py`)."""
    # Standardize at 48 kHz to match soundbench/scripts/voice_harshness.py exactly
    target_sr = 48000
    if sr != target_sr:
        g = gcd(int(sr), target_sr)
        y48 = resample_poly(y, target_sr // g, int(sr) // g)
    else:
        y48 = y
    w = int(round(0.4 * target_sr))
    h = int(round(0.1 * target_sr))
    if len(y48) < w:
        return {
            "sharpness_din_p95": None,
            "sharpness_din_median": None,
            "presence_db_p95": None,
            "glare_db_p95": None,
            "purity_db_p95": None,
        }
    starts = np.arange(0, len(y48) - w + 1, h)
    levels = np.array([10.0 * np.log10(np.mean(y48[s : s + w] ** 2) + 1e-20) for s in starts])
    keep = levels > np.percentile(levels, 95) - 30.0
    starts = starts[keep]
    if len(starts) == 0:
        return {
            "sharpness_din_p95": None,
            "sharpness_din_median": None,
            "presence_db_p95": None,
            "glare_db_p95": None,
            "purity_db_p95": None,
        }

    # Subsample if very long (> 60 windows) to keep DIN sharpness fast while preserving distribution
    if len(starts) > 60:
        step = max(1, len(starts) // 60)
        starts = starts[::step]

    sung = np.concatenate([y48[s : s + w] for s in starts])
    rms_sung = float(np.sqrt(np.mean(sung ** 2))) + 1e-12
    pascal = 2e-5 * 10.0 ** (70.0 / 20.0) / rms_sung

    centres = 1000.0 * 2.0 ** (np.arange(-6, 23) / 6.0)
    edges = centres[:, None] * 2.0 ** (np.array([-1.0, 1.0]) / 12.0)
    octaves = np.log2(centres)
    glare_idx = np.flatnonzero((centres >= 2000.0) & (centres <= 5000.0))

    pres_list, glare_list, purity_list = [], [], []
    for s in starts:
        x = y48[s : s + w]
        f, p = welch(x, target_sr, nperseg=4096, noverlap=3072)
        body = float(p[(f >= 200.0) & (f < 1500.0)].sum()) + 1e-30
        pres_list.append(10.0 * np.log10(float(p[(f >= 2000.0) & (f < 5000.0)].sum()) / body + 1e-30))
        band_db = np.array([10.0 * np.log10(float(p[(f >= lo) & (f < hi)].sum()) + 1e-30) for lo, hi in edges])
        gl = -np.inf
        for i in glare_idx:
            around = [j for j in range(len(centres)) if 1 < abs(j - i) <= 6]
            fit = np.polyfit(octaves[around], band_db[around], 1)
            gl = max(gl, float(band_db[i] - np.polyval(fit, octaves[i])))
        glare_list.append(gl)
        f2, p2 = welch(x, target_sr, nperseg=8192, noverlap=6144)
        b2 = p2[(f2 >= 2000.0) & (f2 < 5000.0)]
        purity_list.append(10.0 * np.log10(float(b2.max()) / (float(np.median(b2)) + 1e-30) + 1e-30))

    sharp_p95 = None
    sharp_med = None
    if compute_sharpness:
        try:
            from mosqito.sq_metrics import sharpness_din_st

            if len(starts) > 16:
                sh_idx = np.linspace(0, len(starts) - 1, 16, dtype=int)
                sh_starts = starts[sh_idx]
            else:
                sh_starts = starts
            sharps = [float(sharpness_din_st(y48[s : s + w] * pascal, target_sr, field_type="free")) for s in sh_starts]
            sharps = [x for x in sharps if np.isfinite(x)]
            if sharps:
                sharp_p95 = round(float(np.percentile(sharps, 95)), 3)
                sharp_med = round(float(np.median(sharps)), 3)
        except Exception:
            pass

    return {
        "sharpness_din_p95": sharp_p95,
        "sharpness_din_median": sharp_med,
        "presence_db_p95": round(float(np.percentile(pres_list, 95)), 3),
        "glare_db_p95": round(float(np.percentile(glare_list, 95)), 3),
        "purity_db_p95": round(float(np.percentile(purity_list, 95)), 3),
    }


# ---------------------------------------------------------------------------
# Unified single-take extractor & pairwise comparison
# ---------------------------------------------------------------------------

def extract_acoustic_features(
    source: str | Path | tuple[np.ndarray, int],
    *,
    voice_class: str = "unknown",
    start_s: float | None = None,
    end_s: float | None = None,
    target_f0_hz: float | None = None,
    target_f0_track: tuple[np.ndarray, np.ndarray] | None = None,
    compute_repeat: bool = True,
    compute_sharpness: bool = True,
) -> dict[str, Any]:
    """Extract the full suite of physical singing-voice acoustic features from a recording."""
    y, sr = load_mono(source, target_sr=ANALYSIS_SR, start_s=start_s, end_s=end_s)
    dur_s = len(y) / sr
    if dur_s < 0.2:
        return {"duration_s": round(dur_s, 3), "voiced_s": 0.0, "valid": False}

    times, f0, snd, pt = track_pitch(y, sr, voice_class=voice_class)
    level_db = frame_rms_db(y, sr, times)
    mask = sung_voiced_mask(f0, level_db)
    spans = held_note_spans(f0, min_dur_s=0.35)
    voiced_s = float(mask.sum() * HOP_S)

    envelopes = extract_spectral_envelopes(y, sr, times, mask)
    harm = extract_harmonic_and_band_features(y, sr, times, f0, mask)
    vq = extract_praat_voice_quality(snd, pt, times, spans)
    dyn = extract_dynamic_coupling(y, sr, times, f0, level_db, mask, spans=spans)
    temp = extract_temporal_and_vibrato(y, sr, times, f0, level_db, spans)
    rep = extract_cycle_decorrelation(y, sr, times, f0, spans) if compute_repeat else {}
    pitch = extract_pitch_metrics(times, f0, mask, target_f0_hz=target_f0_hz, target_f0_track=target_f0_track)
    harsh = extract_harshness(y, sr, compute_sharpness=compute_sharpness)

    return {
        "valid": bool(voiced_s >= 0.2 and bool(harm)),
        "duration_s": round(dur_s, 3),
        "voiced_s": round(voiced_s, 3),
        "voiced_fraction": round(voiced_s / max(dur_s, 1e-6), 4),
        "envelopes": envelopes,
        "harmonic_bands": harm,
        "voice_quality": vq,
        "dynamics": dyn,
        "temporal": temp,
        "repeat": rep,
        "pitch": pitch,
        "harshness": harsh,
    }


def _arr_mae(a: list[float | None] | None, b: list[float | None] | None) -> float | None:
    if a is None or b is None or len(a) != len(b):
        return None
    diffs = [abs(x - y) for x, y in zip(a, b) if x is not None and y is not None and np.isfinite(x) and np.isfinite(y)]
    return float(np.mean(diffs)) if diffs else None


def _abs_diff(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or not (np.isfinite(a) and np.isfinite(b)):
        return None
    return float(abs(a - b))


def compare_acoustic_features(feat_a: dict[str, Any], feat_b: dict[str, Any]) -> dict[str, Any]:
    """Compare two extracted feature dicts and return every individual physical residual.

    All distances are non-negative (0 = identical). Signed differences (a - b) are also
    provided for directional diagnostics (e.g. synth too dark/bright or too clean/noisy).
    """
    env_a, env_b = feat_a.get("envelopes") or {}, feat_b.get("envelopes") or {}
    mel_1024 = _arr_mae(env_a.get("mel_1024_db"), env_b.get("mel_1024_db"))
    mel_4096 = _arr_mae(env_a.get("mel_4096_db"), env_b.get("mel_4096_db"))
    logf_2048 = _arr_mae(env_a.get("logf_2048_db"), env_b.get("logf_2048_db"))
    env_parts = [x for x in (mel_1024, mel_4096, logf_2048) if x is not None]
    spectral_env_mae = float(np.mean(env_parts)) if env_parts else None

    hb_a, hb_b = feat_a.get("harmonic_bands") or {}, feat_b.get("harmonic_bands") or {}
    bb_a, bb_b = hb_a.get("band_balance_db") or {}, hb_b.get("band_balance_db") or {}
    band_signed = {}
    band_abs = []
    for bn in BAND_NAMES:
        va, vb = bb_a.get(bn), bb_b.get(bn)
        if va is not None and vb is not None:
            band_signed[bn] = round(float(va - vb), 3)
            band_abs.append(abs(va - vb))
        else:
            band_signed[bn] = None
    band_balance_mae = float(np.mean(band_abs)) if band_abs else None

    harm_env_mae = _arr_mae(hb_a.get("harmonic_envelope_grid_db"), hb_b.get("harmonic_envelope_grid_db"))
    h1_h2_err = _abs_diff(hb_a.get("h1_h2_db"), hb_b.get("h1_h2_db"))
    h1_tot_err = _abs_diff(hb_a.get("h1_re_total_db"), hb_b.get("h1_re_total_db"))
    alpha_err = _abs_diff(hb_a.get("alpha_ratio_db"), hb_b.get("alpha_ratio_db"))
    sf_peak_err = _abs_diff(hb_a.get("singers_formant_peak_db"), hb_b.get("singers_formant_peak_db"))
    uneven_err = _abs_diff(hb_a.get("harmonic_unevenness_db"), hb_b.get("harmonic_unevenness_db"))

    # Valley-to-harmonic SNR MAE across available bands
    vsnr_a = hb_a.get("valley_to_harmonic_snr_db") or {}
    vsnr_b = hb_b.get("valley_to_harmonic_snr_db") or {}
    vsnr_diffs = [
        abs(vsnr_a[bn] - vsnr_b[bn])
        for bn in BAND_NAMES
        if vsnr_a.get(bn) is not None and vsnr_b.get(bn) is not None
    ]
    valley_snr_mae = float(np.mean(vsnr_diffs)) if vsnr_diffs else None

    # Inter-partial noise floor MAE across available bands
    nr_a = hb_a.get("inter_partial_noise_db") or {}
    nr_b = hb_b.get("inter_partial_noise_db") or {}
    nr_diffs = [
        abs(nr_a[bn] - nr_b[bn])
        for bn in BAND_NAMES
        if nr_a.get(bn) is not None and nr_b.get(bn) is not None
    ]
    inter_partial_noise_mae = float(np.mean(nr_diffs)) if nr_diffs else None

    # Dynamic coupling
    dy_a, dy_b = feat_a.get("dynamics") or {}, feat_b.get("dynamics") or {}
    alpha_slope_err = _abs_diff(dy_a.get("alpha_vs_level_slope"), dy_b.get("alpha_vs_level_slope"))
    dyn_range_err = _abs_diff(dy_a.get("dynamic_range_db"), dy_b.get("dynamic_range_db"))

    # Vibrato & temporal dynamics
    tp_a, tp_b = feat_a.get("temporal") or {}, feat_b.get("temporal") or {}
    vib_ext_err = _abs_diff(tp_a.get("vibrato_extent_cents"), tp_b.get("vibrato_extent_cents"))
    vib_rate_err = _abs_diff(tp_a.get("vibrato_rate_hz"), tp_b.get("vibrato_rate_hz"))
    am_vib_err = _abs_diff(tp_a.get("am_vib_db"), tp_b.get("am_vib_db"))
    partial_mod_err = _abs_diff(tp_a.get("partial_mod_db"), tp_b.get("partial_mod_db"))
    attack_err = _abs_diff(tp_a.get("onset_attack_db"), tp_b.get("onset_attack_db"))

    # 16-cycle waveform decorrelation
    rp_a, rp_b = feat_a.get("repeat") or {}, feat_b.get("repeat") or {}
    lag16_err = _abs_diff(rp_a.get("cycle_corr_lag16_mean"), rp_b.get("cycle_corr_lag16_mean"))
    decorr_drop_err = _abs_diff(rp_a.get("cycle_decorr_drop_0_to_35c"), rp_b.get("cycle_decorr_drop_0_to_35c"))

    # Harshness
    hs_a, hs_b = feat_a.get("harshness") or {}, feat_b.get("harshness") or {}
    sharp_err = _abs_diff(hs_a.get("sharpness_din_p95"), hs_b.get("sharpness_din_p95"))
    purity_err = _abs_diff(hs_a.get("purity_db_p95"), hs_b.get("purity_db_p95"))

    # Praat HNR
    vq_a, vq_b = feat_a.get("voice_quality") or {}, feat_b.get("voice_quality") or {}
    hnr_err = _abs_diff(vq_a.get("praat_hnr_db"), vq_b.get("praat_hnr_db"))

    def _r(v: float | None) -> float | None:
        return round(v, 4) if v is not None else None

    return {
        "spectral_envelope_mae_db": _r(spectral_env_mae),
        "mel_1024_mae_db": _r(mel_1024),
        "mel_4096_mae_db": _r(mel_4096),
        "logf_2048_mae_db": _r(logf_2048),
        "band_balance_mae_db": _r(band_balance_mae),
        "band_balance_signed_db": band_signed,
        "harmonic_envelope_mae_db": _r(harm_env_mae),
        "h1_h2_err_db": _r(h1_h2_err),
        "h1_re_total_err_db": _r(h1_tot_err),
        "alpha_ratio_err_db": _r(alpha_err),
        "singers_formant_peak_err_db": _r(sf_peak_err),
        "harmonic_unevenness_err_db": _r(uneven_err),
        "valley_snr_mae_db": _r(valley_snr_mae),
        "inter_partial_noise_mae_db": _r(inter_partial_noise_mae),
        "praat_hnr_err_db": _r(hnr_err),
        "alpha_slope_err_db_per_db": _r(alpha_slope_err),
        "dynamic_range_err_db": _r(dyn_range_err),
        "vibrato_extent_err_cents": _r(vib_ext_err),
        "vibrato_rate_err_hz": _r(vib_rate_err),
        "am_vib_err_db": _r(am_vib_err),
        "partial_mod_err_db": _r(partial_mod_err),
        "onset_attack_err_db": _r(attack_err),
        "cycle_lag16_err": _r(lag16_err),
        "cycle_decorr_drop_err": _r(decorr_drop_err),
        "sharpness_din_p95_err": _r(sharp_err),
        "purity_p95_err_db": _r(purity_err),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Extract or compare acoustic features on singing recordings")
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--voice-class", default="unknown", choices=["male", "female", "unknown"])
    p.add_argument("--compare", action="store_true", help="Compare first file against second file")
    p.add_argument("--no-sharpness", action="store_true")
    p.add_argument("--no-repeat", action="store_true")
    p.add_argument("--json", type=Path)
    args = p.parse_args(argv)

    feats = {}
    for f in args.files:
        feats[str(f)] = extract_acoustic_features(
            f,
            voice_class=args.voice_class,
            compute_repeat=not args.no_repeat,
            compute_sharpness=not args.no_sharpness,
        )
    out: dict[str, Any] = {"features": feats}
    if args.compare and len(args.files) >= 2:
        out["comparison"] = compare_acoustic_features(feats[str(args.files[0])], feats[str(args.files[1])])
    txt = json.dumps(out, indent=2)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(txt + "\n")
    else:
        print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
