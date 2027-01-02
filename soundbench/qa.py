"""Signal-hygiene QA reports, loudness-matched A/B comparisons, and diagnostic sheets.

Provides `report(...)` (metrics, PASS/WARN/FAIL checks, and a 1440x900 dark-studio PNG
sheet) and `ab(...)` (loudness-matched comparison within 0.5 LU with active-RMS fallback,
-90 dB null-depth equivalence check, octave-band spectral deltas, matched WAV export, and
a 1440x900 side-by-side comparison sheet).
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
from scipy import signal
import soundfile as sf

OCTAVE_BANDS: tuple[tuple[str, float], ...] = (
    ("31Hz", 31.5), ("63Hz", 63.0), ("125Hz", 125.0), ("250Hz", 250.0), ("500Hz", 500.0),
    ("1kHz", 1000.0), ("2kHz", 2000.0), ("4kHz", 4000.0), ("8kHz", 8000.0), ("16kHz", 16000.0),
)
_OCTAVE_LABELS = [lbl.replace("Hz", "") for lbl, _ in OCTAVE_BANDS]
_SPECTRAL_BANDS = (("sub_20_80hz", 20.0, 80.0), ("low_80_250hz", 80.0, 250.0), ("mid_250_4000hz", 250.0, 4000.0), ("high_4000_20000hz", 4000.0, 20000.0))
_FLOOR_DB, _DEFAULT_SR = -120.0, 48000

_BG, _PANEL, _PLOT, _BORDER, _GRID = "#0B0E14", "#121722", "#0D111A", "#242D3F", "#1C2434"
_TEXT, _MUTED, _DIM = "#E6EDF3", "#9AA4B2", "#647082"
_CYAN, _AMBER, _GREEN, _RED, _VIOLET = "#58D1EB", "#F5A623", "#3FB950", "#F85149", "#A371F7"
_SHEET_RC = {"text.usetex": False, "figure.autolayout": False, "figure.constrained_layout.use": False,
             "font.family": "DejaVu Sans", "axes.unicode_minus": True, "savefig.bbox": "standard"}
_LEGEND_KW = dict(frameon=True, facecolor=_PANEL, edgecolor=_BORDER, labelcolor=_TEXT)
_ROUND_DIGITS = {"duration_s": 4, "sample_peak": 6, "dc_offset": 6, "max_step": 5, "stereo_correlation": 4,
                 "spectral_centroid_hz": 1, "spectral_rolloff_85_hz": 1, "centroid_delta_hz": 1,
                 "raw_max_abs_diff": 8, "matched_max_abs_diff": 8}
_UNROUNDED = {"lra_window_s", "target_lufs", "ceiling_dbtp"}


def _json_safe(value: Any, digits: int | None = None) -> Any:
    if isinstance(value, dict):
        return {k: _json_safe(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v, digits) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return None if not math.isfinite(v) else (round(v, digits) if digits is not None else v)
    return int(value) if isinstance(value, (np.integer, int)) else value


def _db(linear: float, floor: float = _FLOOR_DB) -> float:
    return floor if (not math.isfinite(linear) or linear <= 0.0) else max(floor, float(20.0 * math.log10(linear)))


def _a_weighting_db(freqs_hz: np.ndarray) -> np.ndarray:
    """IEC 61672 A-weighting curve in dB."""
    f2 = np.maximum(np.asarray(freqs_hz, dtype=np.float64), 1e-6) ** 2
    num = (12194.0 ** 2) * (f2 * f2)
    den = (f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194.0 ** 2)
    return 20.0 * np.log10(np.maximum(num / np.maximum(den, 1e-30), 1e-12)) + 2.0


def _clean_2d(audio: np.ndarray) -> np.ndarray:
    c = np.where(np.isfinite(audio), audio, 0.0)
    return c[:, None] if c.ndim == 1 else c


def _pad_pair(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(a) == len(b):
        return a, b
    n = max(len(a), len(b))
    pa, pb = np.zeros((n, a.shape[1])), np.zeros((n, b.shape[1]))
    pa[: len(a)], pb[: len(b)] = a, b
    return pa, pb


class _JsonReport:
    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for f in fields(self):
            name, val = f.name, getattr(self, f.name)
            if name.startswith("_") or (name in ("sheet_path", "matched_paths") and not val):
                continue
            out[name] = (_json_safe(val[:20]) if name in ("clicks", "internal_silences")
                         else val.to_dict() if hasattr(val, "to_dict")
                         else [c.to_dict() for c in val] if name == "checks"
                         else _json_safe(val, None if name in _UNROUNDED else _ROUND_DIGITS.get(name, 2)))
        return out

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def _save_json(self, path: str | Path | None) -> None:
        if path is not None:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(self.to_json() + "\n")


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one QA check with measured value, limit, and explanation."""
    name: str
    status: str  # "PASS", "WARN", or "FAIL"
    value: Any
    limit: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {f.name: _json_safe(getattr(self, f.name)) for f in fields(self)}


@dataclass
class QAReport(_JsonReport):
    """Structured signal-hygiene and perceptual QA report for one audio clip."""
    source: str
    sample_rate: int
    channels: int
    frames: int
    duration_s: float
    verdict: str
    passed: bool
    failed_checks: list[str]
    warned_checks: list[str]
    checks: list[CheckResult]
    integrated_lufs: float | None
    loudness_method: str
    max_momentary_lufs: float | None
    max_short_term_lufs: float | None
    lra_lu: float
    lra_window_s: float
    true_peak_dbtp: float
    sample_peak: float
    sample_peak_dbfs: float
    rms_dbfs: float
    active_rms_dbfs: float
    crest_factor_db: float
    dc_offset: float
    dc_offset_dbfs: float
    non_finite_samples: int
    clipped_samples: int
    click_count: int
    max_step: float
    clicks: list[dict[str, float]]
    stereo_correlation: float | None
    stereo_balance_db: float | None
    sub_side_db: float | None
    internal_silence_count: int
    internal_silences: list[dict[str, float]]
    tail_rms_dbfs: float
    tail_peak_dbfs: float
    tail_rel_db: float
    spectral_centroid_hz: float
    spectral_rolloff_85_hz: float
    spectral_bands_db: dict[str, float]
    octave_bands_db: dict[str, float]
    sheet_path: str | None = None
    _plot: dict[str, Any] = field(default_factory=dict, repr=False)

    def to_table(self) -> str:
        ch = "mono" if self.channels == 1 else ("stereo" if self.channels == 2 else f"{self.channels}ch")
        lufs_s = f"{self.integrated_lufs:.2f} LUFS" if self.integrated_lufs is not None else f"n/a ({self.loudness_method}: {self.active_rms_dbfs:.2f} dBFS)"
        mom_s = f"{self.max_momentary_lufs:.2f} LUFS" if self.max_momentary_lufs is not None else "n/a"
        sb = self.spectral_bands_db
        lines = [
            f"Soundbench QA Report [{self.verdict}] — {self.source}",
            f"  Format            : {self.duration_s:.3f} s ({self.frames} frames @ {self.sample_rate} Hz, {ch})",
            f"  Loudness          : {lufs_s}  (Max Mom: {mom_s}, LRA: {self.lra_lu:.2f} LU)",
            f"  Peaks & Dynamics  : True Peak {self.true_peak_dbtp:.2f} dBTP | Sample {self.sample_peak_dbfs:.2f} dBFS | RMS {self.rms_dbfs:.2f} dBFS | Crest {self.crest_factor_db:.2f} dB",
            f"  Hygiene           : Non-finite {self.non_finite_samples} | Clipped {self.clipped_samples} | Clicks {self.click_count} (max step {self.max_step:.4f}) | DC {self.dc_offset:.5f}",
            f"  Tail & Gaps       : Final 50 ms {self.tail_rms_dbfs:.2f} dBFS ({self.tail_rel_db:+.1f} dB re active) | Internal silences {self.internal_silence_count}",
        ]
        if self.channels >= 2 and self.stereo_correlation is not None:
            lines.append(f"  Stereo            : Corr {self.stereo_correlation:+.4f} | Balance R-L {f'{self.stereo_balance_db:+.2f} dB' if self.stereo_balance_db is not None else 'n/a'} | <120 Hz Side {f'{self.sub_side_db:.2f} dBFS' if self.sub_side_db is not None else 'n/a'}")
        lines.append(f"  Spectrum          : Centroid {self.spectral_centroid_hz:.0f} Hz | Rolloff85 {self.spectral_rolloff_85_hz:.0f} Hz | Sub {sb.get('sub_20_80hz', _FLOOR_DB):.1f} | Low {sb.get('low_80_250hz', _FLOOR_DB):.1f} | Mid {sb.get('mid_250_4000hz', _FLOOR_DB):.1f} | High {sb.get('high_4000_20000hz', _FLOOR_DB):.1f} dBFS")
        if self.clicks:
            lines.append("  Click timestamps  : " + ", ".join(f"{c['time_s']:.3f}s" for c in self.clicks[:8]) + (f" (+{len(self.clicks) - 8} more)" if len(self.clicks) > 8 else ""))
        issues = [c for c in self.checks if c.status != "PASS"]
        lines.extend([f"  {c.status:<4} [{c.name}] {c.message}" for c in issues] or [f"  PASS All {len(self.checks)} checks passed"])
        return "\n".join(lines + ([f"  Sheet             : {self.sheet_path}"] if self.sheet_path else []))


@dataclass
class ABReport(_JsonReport):
    """Loudness-matched A/B comparison and null-equivalence report."""
    label_a: str
    label_b: str
    ref: QAReport
    cand: QAReport
    match_mode: str
    target_lufs: float
    ceiling_dbtp: float
    raw_level_a: float
    raw_level_b: float
    loudness_delta_lu: float
    within_0_5_lu: bool
    gain_a_db: float
    gain_b_db: float
    pulldown_db: float
    match_gain_b_to_a_db: float
    same_sample_rate: bool
    same_channels: bool
    frame_diff: int
    bit_identical: bool
    raw_null_depth_db: float | None
    raw_max_abs_diff: float | None
    matched_null_depth_db: float | None
    matched_max_abs_diff: float | None
    equivalent_90db: bool
    centroid_delta_hz: float
    spectral_rmse_db: float
    max_octave_delta_db: float
    max_octave_delta_band: str
    octave_delta_db: dict[str, float]
    matched_paths: dict[str, str] = field(default_factory=dict)
    sheet_path: str | None = None

    def _null_strings(self) -> tuple[str, str]:
        if self.bit_identical:
            return "-inf dB (bit-identical, max |diff| 0)", "-inf dB"
        if self.raw_null_depth_db is None:
            return "n/a (sample rate or channel mismatch)", "n/a"
        eq = "PASS <= -90 dB" if self.equivalent_90db else "DIFFERS (> -90 dB)"
        return (f"{self.raw_null_depth_db:.2f} dB (max |diff| {self.raw_max_abs_diff:.3e}) [{eq}]",
                f"{self.matched_null_depth_db:.2f} dB" if self.matched_null_depth_db is not None else "n/a")

    def to_table(self) -> str:
        unit = "LUFS" if self.match_mode == "lufs" else "dBFS (active RMS)"
        null_s, mnull_s = self._null_strings()
        lines = [
            f"Soundbench A/B Report — {self.label_a} vs {self.label_b}",
            f"  Raw loudness ({self.match_mode}) : A {self.raw_level_a:.2f} | B {self.raw_level_b:.2f} {unit} | delta {self.loudness_delta_lu:+.2f} LU [{'OK (<= 0.5 LU)' if self.within_0_5_lu else 'UNMATCHED (> 0.5 LU)'}]",
            f"  Match gains       : A {self.gain_a_db:+.2f} dB | B {self.gain_b_db:+.2f} dB (target {self.target_lufs:.1f}, ceiling {self.ceiling_dbtp:.1f} dBTP, pulldown {self.pulldown_db:.2f} dB)",
            f"  Null check (raw)  : {null_s}",
            f"  Null (matched)    : {mnull_s} | frame diff {self.frame_diff:+d}",
            f"  Spectral delta    : RMSE {self.spectral_rmse_db:.2f} dB | max octave {self.max_octave_delta_db:+.2f} dB @ {self.max_octave_delta_band} | centroid {self.ref.spectral_centroid_hz:.0f} -> {self.cand.spectral_centroid_hz:.0f} Hz ({self.centroid_delta_hz:+.0f} Hz)",
            f"  QA verdicts       : A={self.ref.verdict} (TP {self.ref.true_peak_dbtp:.2f} dBTP, clicks {self.ref.click_count}) | B={self.cand.verdict} (TP {self.cand.true_peak_dbtp:.2f} dBTP, clicks {self.cand.click_count})",
            "  Octave B-A (dB)   : " + " ".join(f"{k}:{v:+.1f}" for k, v in self.octave_delta_db.items()),
        ]
        if self.matched_paths:
            lines.append(f"  Matched WAVs      : A={self.matched_paths['a']} | B={self.matched_paths['b']}")
        return "\n".join(lines + ([f"  Sheet             : {self.sheet_path}"] if self.sheet_path else []))


def _load_audio(source: str | Path | np.ndarray, sample_rate: int | None = None) -> tuple[np.ndarray, int, str]:
    if isinstance(source, (str, Path)):
        audio, sr = sf.read(Path(source), dtype="float64", always_2d=True)
        return audio, int(sr), Path(source).name
    arr = np.asarray(source, dtype=np.float64)
    arr = arr[:, None] if arr.ndim == 1 else arr
    sr = int(_DEFAULT_SR if sample_rate is None else sample_rate)
    if arr.ndim != 2 or sr <= 0:
        raise ValueError(f"expected 1D/2D audio and positive sample_rate, got shape={arr.shape}, sr={sr}")
    return arr, sr, "audio"


def _active_rms_dbfs(clean: np.ndarray, sr: int) -> float:
    if not len(clean):
        return _FLOOR_DB
    sq = np.mean(clean * clean, axis=1)
    edges = np.arange(0, len(sq), max(1, sr // 100))
    bp = np.add.reduceat(sq, edges) / np.diff(np.append(edges, len(sq)))
    max_p = float(bp.max())
    if max_p <= 1e-12:
        return _FLOOR_DB
    active = bp[bp >= max(max_p * 1e-4, 1e-8)]
    return max(_FLOOR_DB, float(10.0 * math.log10(max(float(active.mean()) if len(active) else max_p, 1e-12))))


def _true_peak_dbtp(clean: np.ndarray) -> float:
    peak = float(np.max(np.abs(clean))) if len(clean) else 0.0
    if peak > 1e-12 and len(clean) >= 8:
        peak = max(peak, float(np.max(np.abs(signal.resample_poly(clean, 4, 1, axis=0)))))
    return _FLOOR_DB if peak <= 1e-12 else _db(peak)


def _loudness_metrics(clean: np.ndarray, sr: int) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    import pyloudnorm as pyln
    dur_s = len(clean) / float(sr)
    c_win, c_hop = (3.0, 0.1) if dur_s >= 10.0 else ((0.4, 0.05) if dur_s >= 0.45 else (min(0.05, dur_s * 0.5), 0.01))
    integrated = max_mom = max_st = None
    lra, c_times, c_lufs = 0.0, np.empty(0), np.empty(0)
    if len(clean) and float(np.max(np.abs(clean))) > 1e-12:
        meter = pyln.Meter(sr)
        if dur_s >= 0.4:
            try:
                v = float(meter.integrated_loudness(clean[:, 0] if clean.shape[1] == 1 else clean))
                integrated = v if (math.isfinite(v) and v > -70.0) else None
            except (ValueError, ZeroDivisionError):
                pass
        filt = clean.astype(np.float64, copy=True)
        for flt in meter._filters.values():
            filt = signal.lfilter(flt.b, flt.a, filt, axis=0)
        w = np.ones(filt.shape[1], dtype=np.float64)
        if filt.shape[1] >= 5:
            w[3:5] = 1.41
        cs = np.concatenate(([0.0], np.cumsum(np.sum((filt * filt) * w[None, :], axis=1))))
        def win_lufs(ws: float, hs: float) -> tuple[np.ndarray, np.ndarray]:
            win = max(1, min(len(clean), round(ws * sr)))
            st = np.arange(0, len(clean) - win + 1, max(1, round(hs * sr))) if len(clean) >= win else np.empty(0, dtype=np.int64)
            if not len(st):
                return np.empty(0), np.empty(0)
            mp = (cs[st + win] - cs[st]) / float(win)
            return (st + 0.5 * win) / float(sr), np.where(mp > 1e-12, -0.691 + 10.0 * np.log10(np.maximum(mp, 1e-12)), _FLOOR_DB)
        max_win = lambda ws: float(v.max()) if (dur_s >= ws and len(v := win_lufs(ws, 0.1)[1]) and float(v.max()) > -119.0) else None
        max_mom, max_st = max_win(0.4), max_win(3.0)
        c_times, c_lufs = win_lufs(max(c_win, 1.0 / sr), max(c_hop, 1.0 / sr))
        gated = c_lufs[c_lufs > -70.0]
        valid = gated[gated >= 10.0 * math.log10(max(float(np.mean(10.0 ** (gated / 10.0))), 1e-12)) - 20.0] if len(gated) >= 2 else np.empty(0)
        lra = max(0.0, float(np.diff(np.percentile(valid, [10, 95]))[0])) if len(valid) >= 2 else 0.0
    return {"integrated_lufs": integrated, "loudness_method": "lufs" if (integrated is not None and integrated > -60.0) else "active_rms",
            "max_momentary_lufs": max_mom, "max_short_term_lufs": max_st,
            "lra_lu": lra, "lra_window_s": c_win if len(c_times) else (3.0 if dur_s >= 10.0 else 0.4)}, c_times, c_lufs


def _detect_clicks(clean: np.ndarray, sr: int) -> tuple[list[dict[str, float]], float]:
    """Detect digital clicks, spikes, and hard splices while protecting musical attacks."""
    if len(clean) < 4:
        return [], 0.0
    diff1 = np.max(np.abs(np.diff(clean, axis=0)), axis=1)
    max_step, peak = float(diff1.max()), float(np.max(np.abs(clean)))
    if len(clean) < 32 or peak < 1e-5:
        return [], max_step
    d2 = np.max(np.abs(clean[2:] - 2.0 * clean[1:-1] + clean[:-2]), axis=1)
    m, guard, wing, idx = len(d2), max(4, round(0.0001 * sr)), max(32, round(0.0020 * sr)), np.arange(len(d2))
    pre_hi, post_lo = np.maximum(0, idx - guard), np.minimum(m, idx + guard + 1)
    pre_lo, post_hi = np.maximum(0, pre_hi - wing), np.minimum(m, post_lo + wing)
    pre_n, post_n = np.maximum(1, pre_hi - pre_lo), np.maximum(1, post_hi - post_lo)
    def surround(sq: np.ndarray) -> np.ndarray:
        cs = np.concatenate(([0.0], np.cumsum(sq)))
        return np.maximum(np.sqrt(np.maximum(0.0, cs[pre_hi] - cs[pre_lo]) / pre_n), np.sqrt(np.maximum(0.0, cs[post_hi] - cs[post_lo]) / post_n))
    step = np.maximum(diff1[:-1], diff1[1:])
    hits = np.flatnonzero(((d2 > max(0.10 * peak, 0.015)) & (d2 > 18.0 * surround(d2 * d2)) & (step > max(0.05 * peak, 0.008)))
                          | ((step > 0.42) & (step > 14.0 * surround(np.mean(clean[1:-1] ** 2, axis=1)))))
    if not len(hits):
        return [], max_step
    splits = np.flatnonzero(np.diff(hits) > max(1, round(0.015 * sr))) + 1
    return [{"time_s": round((b + 1) / float(sr), 4), "step": round(float(step[b]), 4), "d2": round(float(d2[b]), 4)}
            for grp in np.split(hits, splits) for b in [int(grp[int(np.argmax(d2[grp]))])]], max_step


def _internal_silences(clean: np.ndarray, sr: int, threshold_rel_db: float = -50.0, min_s: float = 0.25) -> list[dict[str, float]]:
    dur_s, win, hop = len(clean) / float(sr), max(1, round(0.05 * sr)), max(1, round(0.01 * sr))
    if dur_s < 1.5 or len(clean) < win:
        return []
    starts = np.arange(0, len(clean) - win + 1, hop)
    cs = np.concatenate(([0.0], np.cumsum(np.mean(clean * clean, axis=1))))
    rms = np.sqrt(np.maximum(0.0, (cs[starts + win] - cs[starts]) / float(win)))
    if float(rms.max()) <= 1e-9:
        return []
    quiet = (20.0 * np.log10(np.maximum(rms, 1e-12) / float(rms.max())) < threshold_rel_db) | (20.0 * np.log10(np.maximum(rms, 1e-12)) < -75.0)
    edges, times = np.diff(np.concatenate(([0], quiet.astype(np.int8), [0]))), starts / float(sr)
    return [{"start_s": round(t0, 3), "end_s": round(t1, 3), "duration_s": round(t1 - t0, 3)}
            for s_i, e_i in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
            for t0, t1 in [(float(times[s_i]), float(times[min(e_i, len(times) - 1)] + win / float(sr)))]
            if t0 > 0.30 and t1 < dur_s - 0.80 and (t1 - t0) >= min_s]


def _spectral_analysis(clean: np.ndarray, sr: int) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray | None]:
    if len(clean) < 16:
        return {"spectral_centroid_hz": 0.0, "spectral_rolloff_85_hz": 0.0, "sub_side_db": None,
                "spectral_bands_db": {k: _FLOOR_DB for k, _, _ in _SPECTRAL_BANDS},
                "octave_bands_db": {lbl: _FLOOR_DB for lbl, _ in OCTAVE_BANDS}}, np.empty(0), np.empty(0), None
    nperseg = min(8192, len(clean))
    kw = dict(fs=sr, window="hann", nperseg=nperseg, noverlap=nperseg // 2, detrend=False, scaling="spectrum")
    stereo = clean.shape[1] >= 2
    freqs, p_mid = signal.welch(0.5 * (clean[:, 0] + clean[:, 1]) if stereo else clean[:, 0], **kw)
    p_side = signal.welch(0.5 * (clean[:, 0] - clean[:, 1]), **kw)[1] if stereo else None
    p_tot = p_mid + p_side if p_side is not None else p_mid
    aud = (freqs >= 20.0) & (freqs <= min(20000.0, sr * 0.5))
    f_aud, p_aud, tot_e = freqs[aud], p_tot[aud], float(np.sum(p_tot[aud]))
    centroid = float(np.sum(f_aud * p_aud) / tot_e) if tot_e > 1e-18 else 0.0
    rolloff = float(f_aud[min(int(np.searchsorted(np.cumsum(p_aud) / tot_e, 0.85)), len(f_aud) - 1)]) if tot_e > 1e-18 else 0.0
    band_db = lambda pwr, lo, hi: _db(math.sqrt(max(float(np.sum(pwr[m])), 0.0))) if np.any(m := (freqs >= lo) & (freqs < hi)) else _FLOOR_DB
    hi_cap, sqrt2 = sr * 0.5 + 1.0, math.sqrt(2.0)
    bands = {k: band_db(p_tot, lo, min(hi, hi_cap)) for k, lo, hi in _SPECTRAL_BANDS}
    sub_side = band_db(p_side, 20.0, 120.0) if p_side is not None else None
    if sub_side is not None:
        bands["sub_side_below_120hz"] = sub_side
    octaves = {lbl: (band_db(p_tot, lo, hi) if (lo := max(20.0, fc / sqrt2)) < (hi := min(hi_cap, fc * sqrt2)) else _FLOOR_DB) for lbl, fc in OCTAVE_BANDS}
    return ({"spectral_centroid_hz": centroid, "spectral_rolloff_85_hz": rolloff, "sub_side_db": sub_side,
             "spectral_bands_db": bands, "octave_bands_db": octaves},
            freqs, 10.0 * np.log10(np.maximum(p_mid, 1e-12)),
            10.0 * np.log10(np.maximum(p_side, 1e-12)) if p_side is not None else None)


def _spectrogram_grid(
    clean: np.ndarray, sr: int, *, weighted: bool = True, f_min: float = 30.0, f_max: float = 18000.0, n_rows: int = 220, max_cols: int = 640,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frames, f_grid = len(clean), np.geomspace(f_min, max(f_min * 1.5, min(f_max, sr * 0.47)), n_rows)
    if frames < 32:
        return np.array([0.0, max(frames / float(sr), 1e-3)]), f_grid, np.full((n_rows, 2), _FLOOR_DB)
    nperseg = min(2048, frames)
    nfft = max(4096, 1 << int(math.ceil(math.log2(max(nperseg, 256)))))
    hop = max(128, min(1024, frames // max_cols)) if frames > max_cols * 128 else max(64, min(256, nperseg // 4))
    power = None
    for ch in range(clean.shape[1]):
        freqs, times, z = signal.stft(clean[:, ch], fs=sr, window="hann", nperseg=nperseg, noverlap=max(0, nperseg - hop), nfft=nfft, boundary="zeros", padded=True)
        p = (z.real * z.real + z.imag * z.imag) / float(clean.shape[1])
        power = p if power is None else power + p
    pos = np.interp(f_grid, freqs, np.arange(len(freqs), dtype=np.float64))
    lo, frac = np.floor(pos).astype(np.int64), (pos - np.floor(pos))[:, None]
    s_db = 10.0 * np.log10(np.maximum((1.0 - frac) * power[lo] + frac * power[np.minimum(lo + 1, len(freqs) - 1)], 1e-12))
    return times, f_grid, s_db + _a_weighting_db(f_grid)[:, None] if weighted else s_db


def _find_first_onset(clean: np.ndarray) -> int:
    env = np.max(np.abs(clean), axis=1) if len(clean) else np.empty(0)
    hits = np.flatnonzero(env >= 0.08 * float(env.max())) if (len(env) and float(env.max()) > 1e-9) else np.empty(0, dtype=np.int64)
    return int(hits[0]) if len(hits) else 0


def report(
    audio_or_path: str | Path | np.ndarray, *, sample_rate: int | None = None, title: str | None = None,
    sheet: str | Path | None = None, json_out: str | Path | None = None,
    target_lufs: float | None = None, lufs_tol: float = 0.5, max_dbtp: float | None = None, weighted: bool = True,
) -> QAReport:
    """Measure signal-hygiene & perceptual QA metrics and optionally draw a 1440x900 PNG sheet."""
    raw, sr, default_label = _load_audio(audio_or_path, sample_rate)
    source, (frames, channels) = title or default_label, raw.shape
    duration_s, finite = frames / float(sr), np.isfinite(raw)
    non_finite, clean = int(np.count_nonzero(~finite)), np.where(finite, raw, 0.0)

    if frames:
        sample_peak = float(np.max(np.abs(clean)))
        peak_dbfs, rms_dbfs, active_rms = _db(sample_peak), _db(float(np.sqrt(np.mean(clean * clean)))), _active_rms_dbfs(clean, sr)
        crest_db = 0.0 if rms_dbfs <= _FLOOR_DB + 1.0 else max(0.0, peak_dbfs - rms_dbfs)
        dc = float(np.max(np.abs(np.mean(clean, axis=0))))
        dc_dbfs, clipped = _db(dc), int(np.count_nonzero(np.abs(clean) >= 1.0))
        clip_times, tp_dbtp = np.flatnonzero(np.any(np.abs(clean) >= 1.0, axis=1)) / float(sr), _true_peak_dbtp(clean)
        tail = clean[-max(1, min(frames, round(0.05 * sr))) :]
        tail_rms, tail_peak = _db(float(np.sqrt(np.mean(tail * tail)))), _db(float(np.max(np.abs(tail))))
        tail_rel = tail_rms - active_rms if active_rms > _FLOOR_DB + 1.0 else _FLOOR_DB
    else:
        sample_peak = crest_db = dc = clipped = 0
        peak_dbfs = rms_dbfs = active_rms = dc_dbfs = tp_dbtp = tail_rms = tail_peak = tail_rel = _FLOOR_DB
        clip_times = np.empty(0)
    loud_fields, c_times, c_lufs = _loudness_metrics(clean, sr)
    clicks, max_step = _detect_clicks(clean, sr)
    gaps = _internal_silences(clean, sr)
    spec_fields, psd_f, psd_m, psd_s = _spectral_analysis(clean, sr)
    stereo_corr = stereo_bal = None
    if channels >= 2 and frames > 1:
        l_ac, r_ac = clean[:, 0] - np.mean(clean[:, 0]), clean[:, 1] - np.mean(clean[:, 1])
        denom = math.sqrt(float(np.sum(l_ac * l_ac)) * float(np.sum(r_ac * r_ac)))
        stereo_corr = float(np.clip(float(np.sum(l_ac * r_ac)) / denom, -1.0, 1.0)) if denom > 1e-18 else 1.0
        rl, rr = math.sqrt(float(np.mean(clean[:, 0] ** 2))), math.sqrt(float(np.mean(clean[:, 1] ** 2)))
        stereo_bal = float(20.0 * math.log10(max(rr, 1e-12) / max(rl, 1e-12))) if (rl > 1e-12 or rr > 1e-12) else 0.0
    checks: list[CheckResult] = []
    add = lambda name, st, val, lim, msg: checks.append(CheckResult(name, st, val, lim, msg))
    if not frames:
        add("non_empty", "FAIL", 0, "> 0 frames", "Audio buffer is empty (0 frames)")
    else:
        silent = peak_dbfs < -80.0
        tp_lim = max_dbtp if max_dbtp is not None else (-1.0 if target_lufs is not None else 0.0)
        tp_st = "FAIL" if tp_dbtp > tp_lim else ("WARN" if (max_dbtp is None and target_lufs is None and tp_dbtp > -1.0) else "PASS")
        ts = ", ".join(f"{c['time_s']:.3f}s" for c in clicks[:5]) + (f" (+{len(clicks) - 5} more)" if len(clicks) > 5 else "")
        dc_st, dc_lim = ("FAIL", "< 0.0100") if dc >= 0.01 else (("WARN", "< 0.0030") if dc >= 0.003 else ("PASS", "< 0.0030"))
        trunc = duration_s >= 0.5 and not silent and tail_rms > -40.0 and tail_rel > -25.0
        add("non_empty", "PASS", frames, "> 0 frames", f"{frames} frames")
        add("non_finite_samples", "FAIL" if non_finite else "PASS", non_finite, "0", f"Found {non_finite} non-finite (NaN/Inf) sample(s), expected 0" if non_finite else "All samples finite")
        add("audible_signal", "FAIL" if silent else "PASS", round(peak_dbfs, 2), ">= -80.0 dBFS", f"Signal is effectively silent (peak {peak_dbfs:.1f} dBFS)" if silent else f"Peak {peak_dbfs:.2f} dBFS")
        add("clipped_samples", "FAIL" if clipped else "PASS", clipped, "0", f"Found {clipped} clipped sample(s) at/above 0 dBFS (peak {peak_dbfs:+.2f} dBFS)" if clipped else "No clipped samples")
        add("true_peak_dbtp", tp_st, round(tp_dbtp, 2), "<= -1.00 dBTP headroom" if tp_st == "WARN" else f"<= {tp_lim:.2f} dBTP",
            {"FAIL": f"True peak {tp_dbtp:+.2f} dBTP exceeds ceiling {tp_lim:.2f} dBTP", "WARN": f"True peak {tp_dbtp:+.2f} dBTP leaves < 1 dB intersample headroom", "PASS": f"True peak {tp_dbtp:.2f} dBTP"}[tp_st])
        add("click_count", "FAIL" if clicks else "PASS", len(clicks), "0", f"Detected {len(clicks)} click/discontinuity event(s) at {ts}" if clicks else "No clicks or step discontinuities detected")
        add("dc_offset", dc_st, round(dc, 6), dc_lim, {"FAIL": f"DC offset {dc:.5f} exceeds 0.0100", "WARN": f"Elevated DC offset {dc:.5f} (>= 0.0030)", "PASS": f"DC offset {dc:.5f}"}[dc_st])
        if channels >= 2 and stereo_corr is not None:
            sc_st, sc_lim = ("FAIL", ">= 0.00") if stereo_corr < 0.0 else (("WARN", ">= 0.15") if stereo_corr < 0.15 else ("PASS", ">= 0.15"))
            add("stereo_correlation", sc_st, round(stereo_corr, 4), sc_lim,
                {"FAIL": f"Negative stereo correlation {stereo_corr:+.3f}; severe mono phase cancellation", "WARN": f"Low stereo correlation {stereo_corr:+.3f} (< 0.15)", "PASS": f"Correlation {stereo_corr:+.3f}"}[sc_st])
            if stereo_bal is not None:
                imbal = abs(stereo_bal) > 3.0
                add("stereo_balance", "WARN" if imbal else "PASS", round(stereo_bal, 2), "|R-L| <= 3.0 dB",
                    f"Stereo imbalance {stereo_bal:+.2f} dB ({'right' if stereo_bal > 0 else 'left'}-heavy)" if imbal else f"Balance {stereo_bal:+.2f} dB")
        add("tail_truncation", "WARN" if trunc else "PASS", round(tail_rms, 2), "<= -40.0 dBFS or <= -25 dB re active" if trunc else "clean release",
            f"Final 50 ms at {tail_rms:.1f} dBFS ({tail_rel:+.1f} dB re active); release tail may be cut off" if trunc else f"Final 50 ms at {tail_rms:.1f} dBFS")
        add("internal_silences", "WARN" if gaps else "PASS", len(gaps), "0 gaps >= 250 ms",
            f"Found {len(gaps)} internal dead gap(s) below -50 dB, first at {gaps[0]['start_s']:.2f}-{gaps[0]['end_s']:.2f} s" if gaps else "No dead internal gaps")
        if target_lufs is not None:
            lim, l_val = f"{target_lufs:.2f} +/- {lufs_tol:.2f} LUFS", loud_fields["integrated_lufs"]
            ok, meas = l_val is not None and abs(l_val - target_lufs) <= lufs_tol, f"{l_val:.2f} LUFS" if l_val is not None else "n/a"
            add("integrated_lufs", "PASS" if ok else "FAIL", _json_safe(l_val, 2), lim, f"Integrated loudness {meas}" if ok else f"Integrated loudness {meas} outside target {lim}")
    failed, warned = [c.name for c in checks if c.status == "FAIL"], [c.name for c in checks if c.status == "WARN"]
    rep = QAReport(
        source=source, sample_rate=sr, channels=channels, frames=frames, duration_s=duration_s, verdict="FAIL" if failed else ("WARN" if warned else "PASS"),
        passed=not failed, failed_checks=failed, warned_checks=warned, checks=checks, **loud_fields, **spec_fields,
        true_peak_dbtp=tp_dbtp, sample_peak=float(sample_peak), sample_peak_dbfs=peak_dbfs, rms_dbfs=rms_dbfs, active_rms_dbfs=active_rms,
        crest_factor_db=float(crest_db), dc_offset=float(dc), dc_offset_dbfs=dc_dbfs, non_finite_samples=non_finite, clipped_samples=int(clipped),
        click_count=len(clicks), max_step=max_step, clicks=clicks, stereo_correlation=stereo_corr, stereo_balance_db=stereo_bal,
        internal_silence_count=len(gaps), internal_silences=gaps, tail_rms_dbfs=tail_rms, tail_peak_dbfs=tail_peak, tail_rel_db=tail_rel,
        _plot={"curve_times_s": c_times, "curve_lufs": c_lufs, "clip_times_s": clip_times,
               "psd_freqs_hz": psd_f, "psd_mid_db": psd_m, "psd_side_db": psd_s, "target_lufs": target_lufs, "lufs_tol": lufs_tol},
    )
    if sheet is not None:
        rep.sheet_path = str(render_report_sheet(clean, sr, rep, sheet, title=source, weighted=weighted))
    rep._save_json(json_out)
    return rep


def ab(
    ref: str | Path | np.ndarray, cand: str | Path | np.ndarray, *,
    ref_sr: int | None = None, cand_sr: int | None = None, label_a: str | None = None, label_b: str | None = None,
    title: str | None = None, sheet: str | Path | None = None, json_out: str | Path | None = None,
    match_out: str | Path | None = None, target_lufs: float = -18.0, ceiling_dbtp: float = -1.0, weighted: bool = True,
) -> ABReport:
    """Compare reference A and candidate B: loudness match, null check, spectral delta, and PNG sheet."""
    raw_a, sr_a, name_a = _load_audio(ref, ref_sr)
    raw_b, sr_b, name_b = _load_audio(cand, cand_sr)
    la, lb = label_a or name_a, label_b or name_b
    rep_a, rep_b = report(raw_a, sample_rate=sr_a, title=la), report(raw_b, sample_rate=sr_b, title=lb)
    clean_a, clean_b = _clean_2d(raw_a), _clean_2d(raw_b)

    use_lufs = all(r.duration_s >= 0.4 and r.integrated_lufs is not None and r.integrated_lufs > -60.0 for r in (rep_a, rep_b))
    lvl_a, lvl_b = float(rep_a.integrated_lufs if use_lufs else rep_a.active_rms_dbfs), float(rep_b.integrated_lufs if use_lufs else rep_b.active_rms_dbfs)
    loudness_delta_lu = lvl_b - lvl_a
    raw_g = [0.0 if (not math.isfinite(lv) or lv <= -90.0) else float(np.clip(target_lufs - lv, -60.0, 36.0)) for lv in (lvl_a, lvl_b)]
    pulldown_db = max(0.0, max((tp + g - ceiling_dbtp for g, tp in zip(raw_g, (rep_a.true_peak_dbtp, rep_b.true_peak_dbtp)) if math.isfinite(tp) and tp > -90.0), default=0.0))
    gain_a_db, gain_b_db = raw_g[0] - pulldown_db, raw_g[1] - pulldown_db
    match_gain_b_to_a_db = lvl_a - lvl_b if (lvl_a > -90.0 and lvl_b > -90.0) else 0.0
    matched_a, matched_b, b_to_a = clean_a * (10.0 ** (gain_a_db / 20.0)), clean_b * (10.0 ** (gain_b_db / 20.0)), clean_b * (10.0 ** (match_gain_b_to_a_db / 20.0))
    same_sr, same_ch, frame_diff = sr_a == sr_b, clean_a.shape[1] == clean_b.shape[1], len(clean_b) - len(clean_a)
    bit_identical = equivalent_90db = False
    raw_null_db = raw_max_diff = matched_null_db = matched_max_diff = None
    if same_sr and same_ch and max(len(clean_a), len(clean_b)) > 0:
        pa, pb = _pad_pair(clean_a, clean_b)
        rms_ref = float(np.sqrt(np.mean(pa * pa)))
        def residual(other: np.ndarray) -> tuple[float | None, float]:
            diff = other - pa
            rms_d = float(np.sqrt(np.mean(diff * diff)))
            return ((_db(rms_d / rms_ref, floor=-300.0) if rms_d > 0.0 else -math.inf) if rms_ref > 1e-18 else None), float(np.max(np.abs(diff)))
        raw_null_db, raw_max_diff = residual(pb)
        matched_null_db, matched_max_diff = residual(_pad_pair(clean_a, b_to_a)[1])
        if raw_max_diff == 0.0 and frame_diff == 0 and rep_a.non_finite_samples == 0 and rep_b.non_finite_samples == 0:
            bit_identical, equivalent_90db, raw_null_db = True, True, -math.inf
        elif raw_null_db is not None:
            equivalent_90db = (frame_diff == 0) and (raw_null_db <= -90.0)
    oct_a, oct_b = _spectral_analysis(matched_a, sr_a)[0]["octave_bands_db"], _spectral_analysis(matched_b, sr_b)[0]["octave_bands_db"]
    peak_band = max(*oct_a.values(), *oct_b.values(), _FLOOR_DB)
    octave_delta = {lbl: float(oct_b[lbl] - oct_a[lbl]) for lbl, _ in OCTAVE_BANDS}
    audible = [octave_delta[lbl] for lbl, _ in OCTAVE_BANDS if max(oct_a[lbl], oct_b[lbl]) >= max(peak_band - 60.0, _FLOOR_DB + 1.0)]
    spectral_rmse_db = float(math.sqrt(sum(d * d for d in audible) / len(audible))) if audible else 0.0
    max_band, max_delta = max(octave_delta.items(), key=lambda kv: abs(kv[1]))
    matched_paths: dict[str, str] = {}
    if match_out is not None:
        out_dir = Path(match_out)
        out_dir.mkdir(parents=True, exist_ok=True)
        sa, sb = (re.sub(r"[^A-Za-z0-9._-]+", "_", Path(lbl).stem).strip("._-") or fb for lbl, fb in ((la, "ref"), (lb, "cand")))
        sa, sb = (f"{sa}_a", f"{sb}_b") if sa == sb else (sa, sb)
        pa_out, pb_out = out_dir / f"{sa}.matched.wav", out_dir / f"{sb}.matched.wav"
        sf.write(pa_out, matched_a, sr_a, subtype="FLOAT")
        sf.write(pb_out, matched_b, sr_b, subtype="FLOAT")
        matched_paths = {"a": str(pa_out), "b": str(pb_out)}

    ab_rep = ABReport(
        label_a=la, label_b=lb, ref=rep_a, cand=rep_b, match_mode="lufs" if use_lufs else "active_rms",
        target_lufs=target_lufs, ceiling_dbtp=ceiling_dbtp, raw_level_a=lvl_a, raw_level_b=lvl_b,
        loudness_delta_lu=loudness_delta_lu, within_0_5_lu=abs(loudness_delta_lu) <= 0.5,
        gain_a_db=gain_a_db, gain_b_db=gain_b_db, pulldown_db=pulldown_db, match_gain_b_to_a_db=match_gain_b_to_a_db,
        same_sample_rate=same_sr, same_channels=same_ch, frame_diff=frame_diff, bit_identical=bit_identical,
        raw_null_depth_db=raw_null_db, raw_max_abs_diff=raw_max_diff, matched_null_depth_db=matched_null_db,
        matched_max_abs_diff=matched_max_diff, equivalent_90db=equivalent_90db,
        centroid_delta_hz=float(rep_b.spectral_centroid_hz - rep_a.spectral_centroid_hz),
        spectral_rmse_db=spectral_rmse_db, max_octave_delta_db=max_delta, max_octave_delta_band=max_band,
        octave_delta_db=octave_delta, matched_paths=matched_paths,
    )
    if sheet is not None:
        ab_rep.sheet_path = str(render_ab_sheet(clean_a, sr_a, clean_b, sr_b, ab_rep, sheet, title=title, weighted=weighted))
    ab_rep._save_json(json_out)
    return ab_rep


# Visual diagnostic sheets (1440x900 dark-studio PNG at 120 DPI)


def _style_axis(ax, *, title: str = "", right: str = "", xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(_PLOT)
    for sp in ax.spines.values():
        sp.set(color=_BORDER, linewidth=0.8)
    ax.tick_params(colors=_MUTED, labelsize=7.5, length=3, width=0.7, pad=2)
    ax.grid(True, color=_GRID, linewidth=0.55, alpha=0.85)
    for loc, txt, col, sz, fw in (("left", title, _TEXT, 8.5, "bold"), ("right", right, _MUTED, 7.5, "normal")):
        if txt:
            ax.set_title(txt, loc=loc, color=col, fontsize=sz, fontweight=fw, pad=4)
    for fn, txt, pad in ((ax.set_xlabel, xlabel, 1), (ax.set_ylabel, ylabel, 2)):
        if txt:
            fn(txt, color=_MUTED, fontsize=7.3, labelpad=pad)


def _format_freq_ticks(ax, axis: str, f_lo: float, f_hi: float) -> None:
    from matplotlib.ticker import NullLocator
    ticks = [f for f in (31.5, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 16000) if f_lo * 1.03 <= f <= f_hi * 0.98]
    ax.set(**{f"{axis}scale": "log", f"{axis}lim": (f_lo, f_hi), f"{axis}ticks": ticks,
              f"{axis}ticklabels": [f"{int(round(f / 1000))}k" if f >= 1000 else f"{int(round(f))}" for f in ticks]})
    getattr(ax, f"{axis}axis").set_minor_locator(NullLocator())


@contextmanager
def _sheet_figure(out_path: str | Path, title: str, subtitle: str, badge: str, color: str, footer: list[tuple[str, str]]):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.colors import to_rgba
    from matplotlib.patches import FancyBboxPatch
    import matplotlib.pyplot as plt
    clip = lambda s, n: s if len(s) <= n else s[: n - 3] + "..."
    with plt.rc_context(_SHEET_RC):
        fig = plt.figure(figsize=(12.0, 7.5), dpi=120, facecolor=_BG)
        box = lambda x, y, w, h, fc=_PANEL, ec=_BORDER, lw=0.9, z=1, r=0.008: fig.patches.append(
            FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.003,rounding_size={r}", facecolor=fc, edgecolor=ec, linewidth=lw, transform=fig.transFigure, zorder=z))
        box(0.014, 0.922, 0.972, 0.064)
        fig.text(0.026, 0.960, clip(title, 68), color=_TEXT, fontsize=12.5, fontweight="bold", va="center")
        fig.text(0.026, 0.936, clip(subtitle, 118), color=_MUTED, fontsize=8.0, va="center")
        bw = max(0.085, min(0.22, 0.014 * len(badge) + 0.032))
        box(0.976 - bw, 0.934, bw, 0.040, fc=to_rgba(color, 0.18), ec=color, lw=1.2, z=2, r=0.006)
        fig.text(0.976 - bw * 0.5, 0.954, badge, color=color, fontsize=10.0, fontweight="bold", va="center", ha="center", zorder=4)
        box(0.014, 0.014, 0.972, 0.088)
        for (line, col), yp in zip(footer[:2], (0.070, 0.036)):
            fig.text(0.025, yp, clip(line, 146), color=col, fontsize=7.8, family="DejaVu Sans Mono", va="center", zorder=3)
        try:
            yield fig
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, dpi=120, facecolor=_BG)
        finally:
            plt.close(fig)


def _draw_spectrogram(fig, ax, times: np.ndarray, f_grid: np.ndarray, data_db: np.ndarray, *, dur: float, f_min: float, f_max: float,
                      vmin: float, vmax: float, cmap: Any, title: str, right: str, xlabel: str = "", ylabel: str = "",
                      hide_x: bool = False, hide_y: bool = False, clicks: list[dict[str, float]] = (),
                      cbar_ax=None, cbar_ticks: list[float] | None = None, cbar_labels: list[str] | None = None) -> None:
    _style_axis(ax, title=title, right=right, xlabel=xlabel, ylabel=ylabel)
    im = ax.pcolormesh(times, f_grid, data_db, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax, rasterized=True)
    _format_freq_ticks(ax, "y", f_min, f_max)
    ax.set_xlim(0.0, dur)
    ax.tick_params(labelbottom=not hide_x, labelleft=not hide_y)
    for click in clicks:
        ax.axvline(click["time_s"], color=_RED, linewidth=0.7, alpha=0.6, linestyle="--")
    if cbar_ax is not None:
        cb = fig.colorbar(im, cax=cbar_ax)
        cb.outline.set(edgecolor=_BORDER, linewidth=0.7)
        cb.ax.tick_params(colors=_MUTED, labelsize=6.8, length=2, pad=2)
        if cbar_ticks is not None:
            cb.set_ticks(cbar_ticks, labels=cbar_labels or [f"{v:.0f}" for v in cbar_ticks])


def _draw_loudness_panel(ax, curves: list[tuple[np.ndarray, np.ndarray, dict[str, Any]]], *, dur: float, title: str, right: str,
                         ref_lufs: float | None = None, target_band: tuple[float, float] | None = None, silences: list[dict[str, float]] = (), fill_first: bool = False) -> None:
    _style_axis(ax, title=title, right=right, xlabel="time (s)", ylabel="LUFS")
    chunks = [y[y > -115.0] for _, y, _ in curves if len(y)]
    valid = np.concatenate(chunks) if chunks else np.empty(0)
    y_hi = min(0.0, max(-6.0, float(valid.max()) + 6.0)) if len(valid) else 0.0
    y_lo, has_lbl = max(-84.0, y_hi - 54.0), False
    for idx, (t, y, kw) in enumerate(curves):
        if len(t):
            clipped = np.maximum(y, y_lo)
            if fill_first and idx == 0:
                ax.fill_between(t, y_lo, clipped, color=kw.get("color", _CYAN), alpha=0.18)
            ax.plot(t, clipped, **kw)
            has_lbl |= bool(kw.get("label"))
    if ref_lufs is not None:
        ax.axhline(ref_lufs, color=_AMBER, linewidth=0.95, linestyle="--", label=f"Int {ref_lufs:.1f} LUFS")
    if target_band is not None:
        ax.axhspan(*target_band, color=_GREEN, alpha=0.14, label="Target")
    for g in silences:
        ax.axvspan(g["start_s"], g["end_s"], color=_RED, alpha=0.22)
    ax.set(xlim=(0.0, dur), ylim=(y_lo, y_hi))
    if has_lbl or ref_lufs is not None or target_band is not None:
        ax.legend(loc="lower right", fontsize=6.7, ncol=2 if ref_lufs is not None else 1, **_LEGEND_KW)


def _draw_psd_panel(ax, curves: list[tuple[np.ndarray, np.ndarray, dict[str, Any]]], *, f_min: float, f_max: float,
                    title: str, right: str, xlabel: str = "", fill_first: bool = False, centroid_hz: float | None = None, span_db: float = 80.0, show_legend: bool = False) -> None:
    _style_axis(ax, title=title, right=right, xlabel=xlabel, ylabel="dBFS")
    masked = [(f[m], p[m], kw) for f, p, kw in curves if len(f) and np.any(m := (f >= f_min) & (f <= f_max))]
    if masked:
        top_p = max(max(float(p.max()) for _, p, _ in masked), -40.0) + 6.0
        bot_p = top_p - span_db
        for idx, (f, p, kw) in enumerate(masked):
            clipped = np.maximum(p, bot_p)
            if fill_first and idx == 0:
                ax.fill_between(f, bot_p, clipped, color=kw.get("color", _CYAN), alpha=0.16)
            ax.plot(f, clipped, **kw)
        if centroid_hz is not None and f_min <= centroid_hz <= f_max:
            ax.axvline(centroid_hz, color=_AMBER, linewidth=0.9, linestyle="--", alpha=0.9)
            cx, ha = (centroid_hz / 1.08, "right") if centroid_hz > 3500.0 else (centroid_hz * 1.08, "left")
            ax.text(cx, top_p - 5.0, f"cent {centroid_hz:.0f} Hz", color=_AMBER, fontsize=6.9, va="top", ha=ha)
        ax.set_ylim(bot_p, top_p)
        if show_legend:
            ax.legend(loc="upper right", fontsize=6.5, ncol=2, **_LEGEND_KW)
    _format_freq_ticks(ax, "x", f_min, f_max)


def _draw_onset_panel(ax, inputs: list[tuple[np.ndarray, int, int, dict[str, Any]]], *, title: str, right: str, xlabel: str, show_legend: bool = False) -> None:
    _style_axis(ax, title=title, right=right, xlabel=xlabel, ylabel="norm")
    ax.axhline(0.0, color=_DIM, linewidth=0.5)
    ax.axvline(0.0, color=_TEXT, linewidth=0.7, alpha=0.45, linestyle="--")
    traces = [((np.arange(i0, i1) - c) * 1000.0 / float(sr), sig[i0:i1], kw) for sig, sr, c, kw in inputs if len(sig)
              for i0, i1 in [(max(0, c - round(0.002 * sr)), min(len(sig), c + round(0.020 * sr)))]]
    pk = max((float(np.max(np.abs(y))) for _, y, _ in traces if len(y)), default=0.0)
    for t_ms, y, kw in (traces if pk > 1e-9 else ()):
        ax.plot(t_ms, y / pk, **kw)
    ax.set(xlim=(-2.0, 20.0), ylim=(-1.12, 1.12), yticks=[-1.0, 0.0, 1.0])
    if show_legend and pk > 1e-9:
        ax.legend(loc="upper right", fontsize=6.8, **_LEGEND_KW)


def _draw_octaves(ax, values: dict[str, float], *, delta: bool = False) -> None:
    x_pos = np.arange(len(_OCTAVE_LABELS))
    if delta:
        _style_axis(ax, right="B − A (dB)", xlabel="octave center (Hz)", ylabel="Δ dB")
        deltas = [float(np.clip(values[lbl], -18.0, 18.0)) for lbl, _ in OCTAVE_BANDS]
        ax.axhline(0.0, color=_DIM, linewidth=0.7)
        for ref_d in (-3.0, 3.0):
            ax.axhline(ref_d, color=_BORDER, linewidth=0.6, linestyle=":")
        ax.bar(x_pos, deltas, width=0.66, color=[_AMBER if d >= 0 else _CYAN for d in deltas], alpha=0.85)
        lim = max(6.0, min(18.0, max(abs(d) for d in deltas) * 1.25))
        ax.set(ylim=(-lim, lim), xticks=x_pos, xticklabels=_OCTAVE_LABELS)
    else:
        _style_axis(ax, title="6  OCTAVE BALANCE", right="IEC bands (dBFS)", xlabel="octave center (Hz)", ylabel="dBFS")
        vals = [values[lbl] for lbl, _ in OCTAVE_BANDS]
        hi_o = min(0.0, max(-6.0, max((v for v in vals if v > _FLOOR_DB + 1.0), default=-6.0) + 6.0))
        lo_o = max(-90.0, hi_o - 66.0)
        ax.bar(x_pos, [max(0.0, v - lo_o) for v in vals], bottom=lo_o, width=0.68,
               color=[_CYAN if i < 6 else _VIOLET for i in range(len(_OCTAVE_LABELS))], alpha=0.78, edgecolor=_BORDER, linewidth=0.5)
        ax.set(ylim=(lo_o, hi_o), xticks=x_pos, xticklabels=_OCTAVE_LABELS)
    ax.tick_params(axis="x", labelsize=6.6)


def render_report_sheet(audio: np.ndarray, sr: int, rep: QAReport, out_path: str | Path, *, title: str | None = None, weighted: bool = True) -> Path:
    """Draw a 1440x900 dark-studio visual diagnostic sheet for one render."""
    clean, dur_s = _clean_2d(audio), max(rep.duration_s, 1e-3)
    ch_s = "mono" if rep.channels == 1 else ("stereo" if rep.channels == 2 else f"{rep.channels}ch")
    lufs_s = f"{rep.integrated_lufs:.1f} LUFS" if rep.integrated_lufs is not None else f"RMS {rep.active_rms_dbfs:.1f} dBFS"
    st_s = f"Corr {rep.stereo_correlation:+.2f} (Bal {rep.stereo_balance_db:+.1f} dB) · " if (rep.channels >= 2 and rep.stereo_correlation is not None and rep.stereo_balance_db is not None) else "Mono · "
    row1 = f"Loudness {lufs_s} (LRA {rep.lra_lu:.1f}) · Peak {rep.true_peak_dbtp:+.2f} dBTP ({rep.sample_peak_dbfs:+.2f} dBFS) · Crest {rep.crest_factor_db:.1f} dB · {st_s}DC {rep.dc_offset:.4f} · Tail50 {rep.tail_rms_dbfs:.0f} dBFS"
    issues = [c for c in rep.checks if c.status != "PASS"]
    row2 = f"ALL {len(rep.checks)} CHECKS PASSED  ·  Clicks 0  ·  Clips 0  ·  Non-finite 0  ·  Internal gaps 0" if not issues else "  |  ".join(f"{c.status} {c.name}: {c.message}" for c in issues)
    sub = f"{rep.sample_rate:,} Hz  ·  {ch_s}  ·  {rep.duration_s:.2f} s  ·  centroid {rep.spectral_centroid_hz:.0f} Hz  ·  {'A-weighted' if weighted else 'unweighted'}"
    with _sheet_figure(out_path, title or rep.source, sub, rep.verdict, {"PASS": _GREEN, "WARN": _AMBER, "FAIL": _RED}.get(rep.verdict, _CYAN),
                       [(row1, _TEXT), (row2, _GREEN if not issues else (_RED if rep.failed_checks else _AMBER))]) as fig:
        ax_spec, ax_cbar, ax_wave, ax_lufs, ax_psd, ax_onset, ax_oct = (fig.add_axes(r) for r in (
            [0.056, 0.575, 0.545, 0.305], [0.607, 0.575, 0.010, 0.305], [0.056, 0.360, 0.545, 0.148],
            [0.056, 0.150, 0.545, 0.148], [0.685, 0.575, 0.292, 0.305], [0.685, 0.360, 0.292, 0.148], [0.685, 0.150, 0.292, 0.148]))
        f_min, f_max = 30.0, min(18000.0, sr * 0.47)
        s_times, f_grid, s_db = _spectrogram_grid(clean, sr, weighted=weighted, f_min=f_min, f_max=f_max)
        vmax = max(float(s_db.max()), -50.0) if s_db.size else 0.0
        vmin = vmax - 72.0
        _draw_spectrogram(fig, ax_spec, s_times, f_grid, s_db, dur=dur_s, f_min=f_min, f_max=f_max, vmin=vmin, vmax=vmax, cmap="magma",
                          title="1  SPECTROGRAM" + (" (A-WEIGHTED)" if weighted else " (RAW)"), right=f"{vmin:.0f} to {vmax:.0f} dB",
                          ylabel="Hz", hide_x=True, clicks=rep.clicks[:25], cbar_ax=ax_cbar, cbar_ticks=[vmin, (vmin + vmax) * 0.5, vmax])
        _style_axis(ax_wave, title="2  WAVEFORM & ENVELOPE", right=f"peak {rep.sample_peak:.3f} · clicks {rep.click_count} · clips {rep.clipped_samples}", ylabel="amp")
        clip_times = rep._plot.get("clip_times_s", np.empty(0))
        if len(clean):
            mono = clean.mean(axis=1)
            edges = np.linspace(0, len(mono), min(900, len(mono)) + 1, dtype=np.int64)[:-1]
            counts = np.diff(np.append(edges, len(mono)))
            t_env, rms_v = (edges + 0.5 * counts) / float(sr), np.sqrt(np.add.reduceat(mono * mono, edges) / counts)
            ax_wave.fill_between(t_env, np.minimum.reduceat(mono, edges), np.maximum.reduceat(mono, edges), color=_CYAN, alpha=0.35, linewidth=0.0)
            for sgn in (1.0, -1.0):
                ax_wave.plot(t_env, sgn * rms_v, color=_CYAN, linewidth=0.85, alpha=0.9)
                ax_wave.axhline(sgn, color=_RED, linewidth=0.6, linestyle=":", alpha=0.65)
            ylim = max(1.05, rep.sample_peak * 1.12)
            ax_wave.set(ylim=(-ylim, ylim))
            ax_wave.axhline(0.0, color=_DIM, linewidth=0.5)
            if len(clip_times):
                ct = clip_times[:: max(1, len(clip_times) // 80)]
                ax_wave.scatter(ct, np.full_like(ct, ylim * 0.90), marker="v", s=16, color=_RED, zorder=5, label="clip")
            for idx_c, click in enumerate(rep.clicks[:25]):
                ax_wave.axvline(click["time_s"], color=_RED, linewidth=1.0, alpha=0.85, linestyle="--")
                ax_wave.scatter([click["time_s"]], [ylim * 0.78], marker="D", s=20, color=_AMBER, edgecolor=_RED, linewidth=0.7, zorder=6, label="click" if idx_c == 0 else None)
            if "tail_truncation" in rep.warned_checks:
                ax_wave.axvspan(max(0.0, dur_s - 0.05), dur_s, color=_AMBER, alpha=0.25)
            if rep.clicks or len(clip_times):
                ax_wave.legend(loc="upper right", fontsize=6.8, handlelength=1.2, **_LEGEND_KW)
        ax_wave.set_xlim(0.0, dur_s)
        ax_wave.tick_params(labelbottom=False)
        win_lbl = f"{rep.lra_window_s:.1f}s short-term" if rep.lra_window_s >= 1.0 else f"{int(round(rep.lra_window_s * 1000))}ms momentary"
        tgt, tol = rep._plot.get("target_lufs"), rep._plot.get("lufs_tol", 0.5)
        _draw_loudness_panel(ax_lufs, [(rep._plot.get("curve_times_s", np.empty(0)), rep._plot.get("curve_lufs", np.empty(0)), {"color": _CYAN, "linewidth": 1.15})],
                             dur=dur_s, title="3  LOUDNESS CONTOUR", right=f"{win_lbl} · LRA {rep.lra_lu:.1f} LU",
                             ref_lufs=rep.integrated_lufs, target_band=(tgt - tol, tgt + tol) if tgt is not None else None, silences=rep.internal_silences, fill_first=True)
        pf, pm, ps = rep._plot.get("psd_freqs_hz", np.empty(0)), rep._plot.get("psd_mid_db", np.empty(0)), rep._plot.get("psd_side_db")
        _draw_psd_panel(ax_psd, [(pf, pm, {"color": _CYAN, "linewidth": 1.1})] + ([(pf, ps, {"color": _VIOLET, "linewidth": 0.85, "alpha": 0.85})] if ps is not None else []),
                        f_min=f_min, f_max=f_max, title="4  INTEGRATED SPECTRUM", right="cyan=mid · violet=side" if ps is not None else "mono Welch PSD",
                        xlabel="Hz", fill_first=True, centroid_hz=rep.spectral_centroid_hz)
        onset_idx = _find_first_onset(clean)
        onset_in = [(clean[:, 0], sr, onset_idx, {"color": _CYAN, "linewidth": 0.95, "alpha": 0.95})] + ([(clean[:, 1], sr, onset_idx, {"color": _AMBER, "linewidth": 0.8, "alpha": 0.75})] if rep.channels >= 2 else [])
        _draw_onset_panel(ax_onset, onset_in, title="5  FIRST 20 ms ONSET", right=f"t0 = {onset_idx / float(sr):.3f} s" + (" · L/R" if rep.channels >= 2 else ""), xlabel="ms from onset")
        _draw_octaves(ax_oct, rep.octave_bands_db)
    return Path(out_path)


def render_ab_sheet(
    ref_audio: np.ndarray, ref_sr: int, cand_audio: np.ndarray, cand_sr: int, ab_rep: ABReport, out_path: str | Path, *, title: str | None = None, weighted: bool = True,
) -> Path:
    """Draw a 1440x900 dark-studio side-by-side loudness-matched A/B comparison sheet."""
    from matplotlib.colors import LinearSegmentedColormap

    clean_a, clean_b = _clean_2d(ref_audio), _clean_2d(cand_audio)
    b_matched = clean_b * (10.0 ** (ab_rep.match_gain_b_to_a_db / 20.0))
    raw_null_s, mnull_s = ab_rep._null_strings()
    if ab_rep.bit_identical:
        badge, bcol, r2col = "IDENTICAL", _GREEN, _GREEN
    elif ab_rep.equivalent_90db and ab_rep.raw_null_depth_db is not None:
        badge, bcol, r2col = f"NULL {ab_rep.raw_null_depth_db:.0f} dB", _GREEN, _GREEN
    else:
        badge, bcol = ("MATCHED A/B", _CYAN) if ab_rep.within_0_5_lu else (f"RAW {ab_rep.loudness_delta_lu:+.1f} LU", _AMBER)
        r2col = _AMBER if ab_rep.raw_null_depth_db is None else _TEXT
    row1 = f"Raw Level: A {ab_rep.raw_level_a:.2f} vs B {ab_rep.raw_level_b:.2f} ({ab_rep.loudness_delta_lu:+.2f} LU)  ·  True Peak: A {ab_rep.ref.true_peak_dbtp:+.2f} vs B {ab_rep.cand.true_peak_dbtp:+.2f} dBTP  ·  Centroid: {ab_rep.ref.spectral_centroid_hz:.0f} -> {ab_rep.cand.spectral_centroid_hz:.0f} Hz ({ab_rep.centroid_delta_hz:+.0f} Hz)"
    row2 = f"raw null {raw_null_s}  ·  matched null {mnull_s}  ·  Spectral RMSE {ab_rep.spectral_rmse_db:.2f} dB  ·  Max octave {ab_rep.max_octave_delta_db:+.2f} dB @ {ab_rep.max_octave_delta_band}"
    sub = f"A: {ab_rep.label_a}  vs  B: {ab_rep.label_b}  ·  mode: {ab_rep.match_mode}  ·  B->A align {ab_rep.match_gain_b_to_a_db:+.2f} dB  ·  {'A-weighted' if weighted else 'unweighted'}"
    short = lambda s: s if len(s) <= 22 else s[:19] + "..."
    with _sheet_figure(out_path, title or f"A/B Compare: {ab_rep.label_a} vs {ab_rep.label_b}", sub, badge, bcol, [(row1, _TEXT), (row2, r2col)]) as fig:
        ax_sa, ax_sb, ax_sd, ax_cb, ax_on, ax_lo, ax_sp, ax_od = (fig.add_axes(r) for r in (
            [0.048, 0.555, 0.270, 0.320], [0.365, 0.555, 0.270, 0.320], [0.682, 0.555, 0.270, 0.320], [0.958, 0.555, 0.010, 0.320],
            [0.048, 0.155, 0.270, 0.312], [0.365, 0.155, 0.270, 0.312], [0.682, 0.340, 0.286, 0.127], [0.682, 0.155, 0.286, 0.125]))
        f_min, f_max = 30.0, min(18000.0, min(ref_sr, cand_sr) * 0.47)
        pa, pb = _pad_pair(clean_a, b_matched) if ref_sr == cand_sr else (clean_a, b_matched)
        ta, fg, sa_db = _spectrogram_grid(pa, ref_sr, weighted=weighted, f_min=f_min, f_max=f_max, n_rows=200, max_cols=480)
        tb, _, sb_db = _spectrogram_grid(pb, cand_sr, weighted=weighted, f_min=f_min, f_max=f_max, n_rows=200, max_cols=480)
        vmax = max(float(sa_db.max()), float(sb_db.max()), -50.0)
        vmin, dur_a, dur_b = vmax - 72.0, max(len(pa) / float(ref_sr), 1e-3), max(len(pb) / float(cand_sr), 1e-3)
        _draw_spectrogram(fig, ax_sa, ta, fg, sa_db, dur=dur_a, f_min=f_min, f_max=f_max, vmin=vmin, vmax=vmax, cmap="magma",
                          title=f"1  A: {short(ab_rep.label_a)}", right=f"{ab_rep.ref.duration_s:.2f} s", xlabel="time (s)", ylabel="Hz")
        _draw_spectrogram(fig, ax_sb, tb, fg, sb_db, dur=dur_b, f_min=f_min, f_max=f_max, vmin=vmin, vmax=vmax, cmap="magma",
                          title=f"2  B: {short(ab_rep.label_b)}", right=f"matched {ab_rep.match_gain_b_to_a_db:+.1f} dB", xlabel="time (s)", hide_y=True)
        sb_al = np.array([np.interp(np.linspace(0.0, 1.0, sa_db.shape[1]), np.linspace(0.0, 1.0, sb_db.shape[1]), r) for r in sb_db]) if sb_db.shape[1] != sa_db.shape[1] else sb_db
        diff_db = np.where(np.maximum(sa_db, sb_al) >= vmax - 56.0, np.clip(sb_al - sa_db, -18.0, 18.0), 0.0)
        res_cmap = LinearSegmentedColormap.from_list("sb_residual", [_CYAN, "#13293A", _PLOT, "#3B2412", _AMBER])
        _draw_spectrogram(fig, ax_sd, ta, fg, diff_db, dur=dur_a, f_min=f_min, f_max=f_max, vmin=-18.0, vmax=18.0, cmap=res_cmap,
                          title="3  RESIDUAL (B − A)", right="±18 dB masked", xlabel="time (s)", hide_y=True, cbar_ax=ax_cb, cbar_ticks=[-18, 0, 18], cbar_labels=["-18", "0", "+18"])
        onset_a = _find_first_onset(clean_a)
        _draw_onset_panel(ax_on, [
            (clean_a.mean(axis=1), ref_sr, onset_a, {"color": _CYAN, "linewidth": 1.05, "alpha": 0.9, "label": "A"}),
            (b_matched.mean(axis=1), cand_sr, round((onset_a / float(ref_sr)) * cand_sr), {"color": _AMBER, "linewidth": 0.95, "alpha": 0.82, "label": "B (matched)"}),
        ], title="4  FIRST 20 ms OVERLAY", right="cyan=A · amber=B", xlabel="ms from A onset", show_legend=True)
        ta_l, la_c = ab_rep.ref._plot.get("curve_times_s", np.empty(0)), ab_rep.ref._plot.get("curve_lufs", np.empty(0))
        tb_l, lb_c = ab_rep.cand._plot.get("curve_times_s", np.empty(0)), ab_rep.cand._plot.get("curve_lufs", np.empty(0))
        l_curves = [(ta_l, la_c, {"color": _CYAN, "linewidth": 1.2, "label": "A"}),
                    (tb_l, lb_c + ab_rep.match_gain_b_to_a_db if len(lb_c) else lb_c, {"color": _AMBER, "linewidth": 1.1, "label": "B matched"})]
        if len(tb_l) and abs(ab_rep.match_gain_b_to_a_db) >= 0.3:
            l_curves.append((tb_l, lb_c, {"color": _AMBER, "linewidth": 0.75, "linestyle": ":", "alpha": 0.65, "label": "B raw"}))
        _draw_loudness_panel(ax_lo, l_curves, dur=max(ab_rep.ref.duration_s, ab_rep.cand.duration_s, 1e-3), title="5  LOUDNESS OVERLAY", right="cyan=A · amber=B")
        psd_xy = lambda r, sig, sr_, g=0.0: (r._plot["psd_freqs_hz"], np.where(r._plot["psd_mid_db"] > -119.0, r._plot["psd_mid_db"] + g, _FLOOR_DB)) if len(r._plot.get("psd_freqs_hz", ())) else _spectral_analysis(sig, sr_)[1:3]
        fa, pa_db = psd_xy(ab_rep.ref, clean_a, ref_sr)
        fb, pb_db = psd_xy(ab_rep.cand, b_matched, cand_sr, ab_rep.match_gain_b_to_a_db)
        _draw_psd_panel(ax_sp, [(fa, pa_db, {"color": _CYAN, "linewidth": 1.0, "label": "A"}), (fb, pb_db, {"color": _AMBER, "linewidth": 0.95, "alpha": 0.88, "label": "B"})],
                        f_min=f_min, f_max=f_max, title="6  SPECTRUM & OCTAVES", right=f"RMSE {ab_rep.spectral_rmse_db:.2f} dB", span_db=75.0, show_legend=True)
        _draw_octaves(ax_od, ab_rep.octave_delta_db, delta=True)
    return Path(out_path)


def _sheet_parser(prog: str, desc: str, pos: tuple[tuple[str, str], ...]) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=prog, description=desc)
    for name, hlp in pos:
        p.add_argument(name, type=Path, help=hlp)
    p.add_argument("--sheet", type=Path, help="Write 1440x900 visual diagnostic PNG to this path")
    p.add_argument("--json", dest="json_out", nargs="?", const="-", metavar="PATH", help="Write JSON to PATH (or stdout when omitted)")
    p.add_argument("--title", help="Custom header title for the report and PNG sheet")
    p.add_argument("--unweighted", action="store_true", help="Plot unweighted spectrogram instead of A-weighted")
    return p


def main_report(argv: list[str] | None = None) -> int:
    p = _sheet_parser("soundbench report", "Measure QA metrics and optionally write a 1440x900 PNG sheet.", (("audio", "Input WAV/audio file"),))
    p.add_argument("--lufs", type=float, default=None, help="Enforce target integrated loudness in LUFS")
    p.add_argument("--lufs-tol", type=float, default=0.5, help="Allowed +/- tolerance in LU around --lufs (default: 0.5)")
    p.add_argument("--max-dbtp", type=float, default=None, help="Maximum true peak ceiling in dBTP")
    p.add_argument("--strict", action="store_true", help="Exit with code 1 when QA verdict is FAIL")
    args = p.parse_args(argv)
    rep = report(args.audio, title=args.title, sheet=args.sheet, json_out=None if args.json_out in (None, "-") else Path(args.json_out),
                 target_lufs=args.lufs, lufs_tol=args.lufs_tol, max_dbtp=args.max_dbtp, weighted=not args.unweighted)
    print(rep.to_json() if args.json_out == "-" else rep.to_table())
    return 1 if (args.strict and not rep.passed) else 0


def main_ab(argv: list[str] | None = None) -> int:
    p = _sheet_parser("soundbench ab", "Loudness-matched A/B comparison, -90 dB null check, and diagnostic sheet.",
                      (("ref", "Reference (A) audio file"), ("cand", "Candidate (B) audio file")))
    p.add_argument("--match-out", type=Path, help="Write loudness-matched WAV pair into this directory")
    p.add_argument("--lufs", type=float, default=-18.0, help="Target loudness for matched WAVs (default: -18.0 LUFS)")
    p.add_argument("--ceiling", type=float, default=-1.0, help="Shared true-peak ceiling for matched WAVs (default: -1.0 dBTP)")
    p.add_argument("--label-a", help="Display label for reference A")
    p.add_argument("--label-b", help="Display label for candidate B")
    p.add_argument("--require-null", action="store_true", help="Exit with code 1 unless raw null depth <= -90 dB")
    args = p.parse_args(argv)
    res = ab(args.ref, args.cand, label_a=args.label_a, label_b=args.label_b, title=args.title, sheet=args.sheet,
             json_out=None if args.json_out in (None, "-") else Path(args.json_out),
             match_out=args.match_out, target_lufs=args.lufs, ceiling_dbtp=args.ceiling, weighted=not args.unweighted)
    print(res.to_json() if args.json_out == "-" else res.to_table())
    return 1 if (args.require_null and not res.equivalent_90db) else 0
