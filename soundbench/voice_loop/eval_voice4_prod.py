"""Standalone GPU production evaluator for `voice4.pt` + any physics profile.

Evaluates end-to-end synthesis through the real `voice4` `Singer` (and `render_voice4.py`
for Sunlit verses) on:
  1. Held-out VocalSet matched synthesis (`alto` vs held-out `female4` + female cloud,
     `baritone` vs held-out `male11` + male cloud):
       - 5 held vowels (/a, e, i, o, u/) at held-out low & high `expected_f0_hz`
       - Held-vowel messa di voce swells (-0.9 -> +0.8 -> -0.9 Np over 3.2 s)
       - Held-vowel vibrato tones (2.8 s, scored with `repeat.py --moved` 16-cycle
         35-70c decorrelation at 2.1, 3.6, 5.8 kHz)
       - Sung English "Row, row, row your boat..." (straight & vibrato, scored with
         both Whisper `large-v3-turbo` and Parakeet `tdt-0.6b-v2`)
     Measured with:
       - `eval_harness.extract_acoustic_features` + `yardstick.score_comparison_in_h_units`
         against both held-out `m11`/`f4` reference features and the same-voice-class Human Cloud
       - `thin.py`-style 12-band balance + `<2.7 kHz` inter-partial valley floor + explicit
         baritone `1.9-2.7 kHz` signed error (dB)
       - `beauty.py` held-note singing qualities
       - `repeat.py --moved` 16-cycle pitch-motion decorrelation
       - `clicks.py` loud & total clicks/min
       - `soundbench.scripts.voice_harshness` DIN sharpness, presence, glare, purity, whistle
  2. Sunlit Verse 1 evaluation (when `--sunlit-cache-dir` or `--compile-sunlit-midi` provides MIDIs):
       - Borrowed Light Verse 1 (alto + baritone, 18-65 s)
       - It'll Keep Verse 1 (baritone lead, 0-65 s)
       - Dry lead (`doubles=0, room_db=-99`) and optional equal-gated-LUFS in-band mix behind
         cached Soundbench band backing tracks, scored with both Whisper and Parakeet.
  3. Loudness-matched output WAVs (ITU-R BS.1770-4 K-weighted integrated `-18.0 LUFS`) and
     `prod_eval_summary.json` with flat headline metrics + per-clip table for round diffing.
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import re
import subprocess
import sys
import time
import tomllib
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt

from soundbench.scripts import voice_harshness
from soundbench.voice_loop import asr_eval
from soundbench.voice_loop.corpus import ROW_LYRIC, VOWELS
from soundbench.voice_loop.eval_harness import (
    ANALYSIS_SR,
    compare_acoustic_features,
    extract_acoustic_features,
    load_mono,
)
from soundbench.voice_loop.yardstick import score_comparison_in_h_units

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VOWEL_LEXICON: dict[str, str] = {
    "aa": "AA1",
    "ee": "EH1",
    "ii": "IY1",
    "oo": "OW1",
    "uu": "UW1",
}
VOWEL_WORD: dict[str, str] = {
    "a": "aa",
    "e": "ee",
    "i": "ii",
    "o": "oo",
    "u": "uu",
}

ROW_WORDS = (
    "Row, row, row your boat, gent -- ly down the stream, "
    "mer -- ri -- ly, mer -- ri -- ly, mer -- ri -- ly, mer -- ri -- ly, "
    "life is but a dream"
)
ROW_LEXICON: dict[str, str] = {
    "row": "R OW1",
    "your": "Y UH1 R",
    "boat": "B OW1 T",
    "gently": "JH EH1 N T L IY0",
    "down": "D AW1 N",
    "the": "DH AH0",
    "stream": "S T R IY1 M",
    "merrily": "M EH1 R AH0 L IY0",
    "life": "L AY1 F",
    "is": "IH1 Z",
    "but": "B AH1 T",
    "a": "AH0",
    "dream": "D R IY1 M",
}

# Classic "Row, Row, Row Your Boat" in 6/8 (27 syllables, offsets in semitones above tonic,
# durations in eighth-note beats). `gap_after` inserts a breath rest after "stream,".
ROW_MELODY_STEPS: tuple[tuple[int, float, float], ...] = (
    # Bar 1: Row, row,
    (0, 3.0, 0.0),
    (0, 3.0, 0.0),
    # Bar 2: row your boat,
    (0, 2.0, 0.0),
    (2, 1.0, 0.0),
    (4, 3.0, 0.0),
    # Bar 3: gent-ly down the
    (4, 2.0, 0.0),
    (2, 1.0, 0.0),
    (4, 2.0, 0.0),
    (5, 1.0, 0.0),
    # Bar 4: stream, (5 eighths + 1 eighth rest)
    (7, 5.0, 1.0),
    # Bar 5: mer-ri-ly, mer-ri-ly,
    (12, 1.0, 0.0),
    (12, 1.0, 0.0),
    (12, 1.0, 0.0),
    (7, 1.0, 0.0),
    (7, 1.0, 0.0),
    (7, 1.0, 0.0),
    # Bar 6: mer-ri-ly, mer-ri-ly,
    (4, 1.0, 0.0),
    (4, 1.0, 0.0),
    (4, 1.0, 0.0),
    (0, 1.0, 0.0),
    (0, 1.0, 0.0),
    (0, 1.0, 0.0),
    # Bar 7: life is but a
    (7, 2.0, 0.0),
    (5, 1.0, 0.0),
    (4, 2.0, 0.0),
    (2, 1.0, 0.0),
    # Bar 8: dream.
    (0, 6.0, 0.0),
)

THIN_12_BANDS: tuple[tuple[int, int], ...] = (
    (80, 200),
    (200, 350),
    (350, 600),
    (600, 900),
    (900, 1300),
    (1300, 1900),
    (1900, 2700),
    (2700, 3800),
    (3800, 5400),
    (5400, 7600),
    (7600, 11000),
    (11000, 16000),
)
THIN_12_NAMES: tuple[str, ...] = tuple(f"{lo}_{hi}" for lo, hi in THIN_12_BANDS)
BARI_1900_2700_IDX = 6  # (1900, 2700) Hz

REPEAT_BANDS: tuple[tuple[int, int], ...] = (
    (150, 700),
    (700, 1500),
    (1500, 2800),
    (2800, 4500),
    (4500, 7000),
    (7000, 11000),
)
REPEAT_MOVE_BINS: tuple[tuple[int, int], ...] = ((0, 5), (5, 15), (15, 35), (35, 70))

VOICE_PROFILES: tuple[dict[str, Any], ...] = (
    {
        "voice_name": "alto",
        "ref_singer": "female4",
        "voice_class": "female",
        "default_f0_low": 247.0,
        "default_f0_high": 440.0,
        "default_row_tonic_midi": 58,  # Bb3 -> melody Bb3..Bb4
        "tonic_midi_bounds": (55, 62),
    },
    {
        "voice_name": "baritone",
        "ref_singer": "male11",
        "voice_class": "male",
        "default_f0_low": 130.8,
        "default_f0_high": 246.9,
        "default_row_tonic_midi": 46,  # Bb2 -> melody Bb2..Bb3
        "tonic_midi_bounds": (43, 50),
    },
)

SUNLIT_SONGS: dict[str, dict[str, Any]] = {
    "borrowed-light": {
        "score_dir": "score/sunlit/borrowed-light",
        "ly": "borrowed-light.ly",
        "toml": "borrowed-light.perform.toml",
        "parts": ["alto", "baritone"],
        "lyric_part": "alto",
        "start_s": 18.0,
        "end_s": 65.0,
    },
    "itll-keep-vocal": {
        "score_dir": "score/sunlit/vocal-sketches/itll-keep-vocal",
        "ly": "itll-keep-vocal.ly",
        "toml": "itll-keep-vocal.perform.toml",
        "parts": ["lead"],
        "lyric_part": "lead",
        "start_s": 0.0,
        "end_s": 65.0,
    },
}


# ---------------------------------------------------------------------------
# Helpers: statistics, paths, ITU-R BS.1770-4 K-weighted LUFS
# ---------------------------------------------------------------------------

def _safe_median(vals: list[float | None]) -> float | None:
    arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    return round(float(np.median(arr)), 4) if arr.size else None


def _safe_mean(vals: list[float | None]) -> float | None:
    arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    return round(float(np.mean(arr)), 4) if arr.size else None


def _hz_to_midi(f0_hz: float) -> float:
    return 69.0 + 12.0 * math.log2(max(float(f0_hz), 20.0) / 440.0)


def _find_folk_root(explicit: Path | None) -> Path:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    if os.environ.get("FOLK_ROOT"):
        candidates.append(Path(os.environ["FOLK_ROOT"]))
    here = Path(__file__).resolve()
    candidates.extend([
        Path("/content/voice-loop/folk-variations"),
        Path("/scratch/cailmdaley/voice-loop/folk-variations"),
        here.parents[3] / "folk-variations",
    ])
    for c in candidates:
        if (c / "scripts/models/voice4/singer.py").exists():
            return c
    raise FileNotFoundError(f"Could not locate folk-variations checkout (tried {[str(c) for c in candidates]})")


def _k_weight_sos(sr: int) -> np.ndarray:
    """ITU-R BS.1770-4 K-weighting two-stage biquad cascade for arbitrary sample rate."""
    # Stage 1: pre-filter high shelf (+4 dB above ~1.68 kHz)
    db = 3.999843853973347
    f0_1 = 1681.974450955533
    q1 = 0.7071752369554196
    k1 = math.tan(math.pi * f0_1 / sr)
    vh = 10.0 ** (db / 20.0)
    vb = vh ** 0.4996667741545416
    a0_1 = 1.0 + k1 / q1 + k1 * k1
    s1 = np.array([
        (vh + vb * k1 / q1 + k1 * k1) / a0_1,
        2.0 * (k1 * k1 - vh) / a0_1,
        (vh - vb * k1 / q1 + k1 * k1) / a0_1,
        1.0,
        2.0 * (k1 * k1 - 1.0) / a0_1,
        (1.0 - k1 / q1 + k1 * k1) / a0_1,
    ], dtype=np.float64)

    # Stage 2: revised low-frequency B-weighting high-pass (~38.1 Hz)
    f0_2 = 38.13547087602444
    q2 = 0.5003270373238773
    k2 = math.tan(math.pi * f0_2 / sr)
    a0_2 = 1.0 + k2 / q2 + k2 * k2
    s2 = np.array([
        1.0,
        -2.0,
        1.0,
        1.0,
        2.0 * (k2 * k2 - 1.0) / a0_2,
        (1.0 - k2 / q2 + k2 * k2) / a0_2,
    ], dtype=np.float64)
    return np.vstack([s1, s2])


def measure_lufs_bs1770(y: np.ndarray, sr: int) -> float:
    """ITU-R BS.1770-4 K-weighted gated integrated loudness in LUFS (mono or stereo)."""
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_samples, n_ch = arr.shape
    block = int(round(0.4 * sr))
    hop = int(round(0.1 * sr))
    if n_samples < block or n_ch == 0:
        rms = float(np.sqrt(np.mean(arr ** 2)))
        return -0.691 + 20.0 * math.log10(max(rms, 1e-12))

    sos = _k_weight_sos(sr)
    filt = sosfilt(sos, arr, axis=0)
    cs = np.vstack([np.zeros((1, n_ch), dtype=np.float64), np.cumsum(filt ** 2, axis=0)])
    starts = np.arange(0, n_samples - block + 1, hop)
    z_ch = (cs[starts + block] - cs[starts]) / float(block)
    # Channel weights G_i = 1.0 for mono/L/R
    z_sum = z_ch.sum(axis=1)
    l_blocks = -0.691 + 10.0 * np.log10(np.maximum(z_sum, 1e-20))

    abs_keep = l_blocks > -70.0
    if not np.any(abs_keep):
        return float("-inf")
    z_abs = z_sum[abs_keep]
    gamma_r = -0.691 + 10.0 * math.log10(max(float(z_abs.mean()), 1e-20)) - 10.0
    rel_keep = abs_keep & (l_blocks > gamma_r)
    z_final = z_sum[rel_keep] if np.any(rel_keep) else z_abs
    return float(-0.691 + 10.0 * math.log10(max(float(z_final.mean()), 1e-20)))


def match_lufs(
    y: np.ndarray,
    sr: int,
    *,
    target_lufs: float = -18.0,
    peak_limit: float = 0.98,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Scale mono or stereo audio to target integrated LUFS (RMS fallback if below gate)."""
    arr = np.asarray(y, dtype=np.float64)
    orig_lufs = measure_lufs_bs1770(arr, sr)
    mode = "bs1770_lufs"
    if np.isfinite(orig_lufs) and orig_lufs > -69.5:
        gain_db = target_lufs - orig_lufs
    else:
        mode = "rms_fallback"
        rms = float(np.sqrt(np.mean(arr ** 2)))
        target_rms = 10.0 ** ((target_lufs + 0.691) / 20.0)
        gain_db = 20.0 * math.log10(target_rms / max(rms, 1e-12)) if rms > 1e-12 else 0.0

    gain_lin = 10.0 ** (gain_db / 20.0)
    scaled = arr * gain_lin
    peak = float(np.max(np.abs(scaled))) if scaled.size else 0.0
    clipped_guard = False
    if peak > peak_limit:
        scale_back = peak_limit / peak
        scaled = scaled * scale_back
        gain_db += 20.0 * math.log10(scale_back)
        peak = peak_limit
        clipped_guard = True

    achieved = measure_lufs_bs1770(scaled, sr)
    return scaled.astype(np.float32), {
        "mode": mode,
        "orig_lufs": round(orig_lufs, 3) if np.isfinite(orig_lufs) else None,
        "achieved_lufs": round(achieved, 3) if np.isfinite(achieved) else None,
        "gain_db": round(gain_db, 3),
        "peak": round(peak, 4),
        "peak_limited": clipped_guard,
    }


def _resample_audio(y: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return np.asarray(y, dtype=np.float64)
    g = math.gcd(int(sr_in), int(sr_out))
    return resample_poly(np.asarray(y, dtype=np.float64), int(sr_out) // g, int(sr_in) // g, axis=0)


# ---------------------------------------------------------------------------
# Voice4 Singer loader (compatible with stock Singer AND PhysicsVoice Singer)
# ---------------------------------------------------------------------------

def _import_voice4_modules(folk_root: Path) -> dict[str, Any]:
    v4_dir = str(folk_root / "scripts/models/voice4")
    scripts_dir = str(folk_root / "scripts")
    for d in (v4_dir, scripts_dir):
        if d not in sys.path:
            sys.path.insert(0, d)
    import beauty as v4_beauty
    import clicks as v4_clicks
    import natural as v4_natural
    import render_voice4 as v4_render
    import repeat as v4_repeat
    import singer as v4_singer
    import tract as v4_tract

    mods: dict[str, Any] = {
        "beauty": v4_beauty,
        "clicks": v4_clicks,
        "natural": v4_natural,
        "render_voice4": v4_render,
        "repeat": v4_repeat,
        "singer": v4_singer,
        "tract": v4_tract,
    }
    try:
        import physics_mods as v4_phys

        mods["physics_mods"] = v4_phys
    except Exception:
        mods["physics_mods"] = None
    return mods


def load_physics_profile_dict(
    physics_json: Path | None,
    physics_name: str,
    voice4_toml: dict[str, Any],
) -> dict[str, Any] | None:
    """Load an optional physics profile dict from JSON or voice4.toml."""
    if physics_json is not None:
        return json.loads(physics_json.read_text())
    if physics_name and physics_name != "baseline":
        phys_tbl = voice4_toml.get("physics", {})
        if physics_name in phys_tbl:
            return dict(phys_tbl[physics_name])
    return None


def build_singer(
    mods: dict[str, Any],
    weights: Path,
    *,
    device: str | None = None,
    physics_profile: dict[str, Any] | None = None,
):
    """Instantiate `voice4` `Singer` with optional physics profile."""
    SingerCls = mods["singer"].Singer
    sig = inspect.signature(SingerCls.__init__)
    if "physics" in sig.parameters:
        return SingerCls(str(weights), device=device, physics=physics_profile)

    singer = SingerCls(str(weights), device=device)
    if physics_profile is not None and mods.get("physics_mods") is not None:
        pm = mods["physics_mods"]
        cfg_dict = physics_profile.get("cfg", physics_profile)
        cfg = pm.PhysicsConfig.from_dict(cfg_dict)
        pv = pm.PhysicsVoice(len(singer.people), cfg=cfg).to(singer.dev).eval()
        pv.load_base_state_dict(singer.voice.state_dict())
        if hasattr(pv, "load_physics_profile"):
            pv.load_physics_profile(physics_profile)
        elif "phys_params" in physics_profile:
            for k, v in physics_profile["phys_params"].items():
                if k in pv.phys_params:
                    pv.phys_params[k].data.fill_(float(v))
        singer.voice = pv
    return singer


def sing_dry(
    singer,
    notes: list[tuple[float, float, float]],
    words: str,
    singer_cfg: dict[str, Any],
    *,
    vibrato: tuple[float, float],
    seed: int,
    length: float,
    lexicon: dict[str, str] | None = None,
    drive: np.ndarray | None = None,
    physics_profile: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Call `Singer.sing` cleanly with `voice4.toml` dry voice parameters."""
    kwargs: dict[str, Any] = dict(
        body=singer_cfg.get("body"),
        sung=singer_cfg.get("sung", 1.0),
        level=singer_cfg.get("level", 0.0),
        seed=seed,
        vibrato=vibrato,
        slow=singer_cfg.get("slow", 1.0),
        lexicon=lexicon,
        life=singer_cfg.get("life", 1.0),
        length=length,
        drive=drive,
        air=singer_cfg.get("air", -5.0),
        throat=singer_cfg.get("throat"),
        ring=singer_cfg.get("ring", 1.0),
        reach=singer_cfg.get("reach", 1.0),
        press=singer_cfg.get("press", 0.0),
        ease=singer_cfg.get("ease", 1.0),
        couple=singer_cfg.get("couple", 0.0),
        fuzz=singer_cfg.get("fuzz", 0.0),
        chest=singer_cfg.get("chest", 0.0),
        consonants=singer_cfg.get("consonants", 0.0),
    )
    sig = inspect.signature(singer.sing)
    if "physics" in sig.parameters and physics_profile is not None:
        kwargs["physics"] = physics_profile
    audio, info = singer.sing(notes, words, singer_cfg["who"], **kwargs)
    return np.asarray(audio, dtype=np.float64), info


# ---------------------------------------------------------------------------
# Specialized voice4 diagnostics: thin 12-band, repeat --moved, beauty, clicks, harshness
# ---------------------------------------------------------------------------

def extract_thin_12band(y: np.ndarray, sr: int, mods: dict[str, Any]) -> dict[str, Any]:
    """`thin.py`-style 12-band levels, H1-H2, H1 re total, roughness, and `<2.7 kHz` valley floor."""
    warnings.simplefilter("ignore")
    y = np.asarray(y, dtype=np.float64)
    if y.ndim > 1:
        y = y.mean(axis=1)
    t, f = mods["natural"].pitch(y, sr, 70, 950)
    spans = mods["natural"].held(f, 0.40)
    if not spans:
        v = np.flatnonzero(f > 0)
        if len(v) >= 24:
            spans = [(int(v[0]), int(v[-1]) + 1)]
    rows = []
    for a, b in spans:
        f_seg = f[a:b]
        f_pos = f_seg[f_seg > 0]
        if len(f_pos) < 8:
            continue
        f0 = float(np.median(f_pos))
        L, N, H = [], [], []
        for k in range(a, b, 6):
            fk = float(f[k])
            if fk <= 40.0:
                continue
            n = int(sr * 8.0 / fk)
            s = int(t[k] * sr) - n // 2
            if n < 64 or s < 0 or s + n > len(y):
                continue
            X = np.abs(np.fft.rfft(y[s : s + n] * np.blackman(n))) ** 2
            hz = np.arange(len(X)) * sr / n
            q = hz / fk
            hdist = np.abs(q - np.round(q))
            L.append([float(X[(hz >= u) & (hz < v)].sum()) + 1e-14 for u, v in THIN_12_BANDS])
            N.append([
                float(X[(hz >= u) & (hz < v) & (hdist > 0.42)].mean()) + 1e-16
                if np.any((hz >= u) & (hz < v) & (hdist > 0.42))
                else np.nan
                for u, v in THIN_12_BANDS
            ])
            pk = [float(X[8 * i - 2 : 8 * i + 3].sum()) + 1e-18 if 8 * i + 3 <= len(X) else np.nan for i in range(1, 31)]
            H.append(pk)
        if len(L) < 4:
            continue
        L_arr = np.asarray(L, dtype=np.float64)
        N_arr = np.asarray(N, dtype=np.float64)
        H_arr = np.asarray(H, dtype=np.float64)
        tot = float(L_arr.sum(axis=1).mean())
        h_db = 10.0 * np.log10(np.nanmean(H_arr, axis=0) + 1e-18)
        hz_h = f0 * np.arange(1, 31)
        below5 = (hz_h < 5000.0) & np.isfinite(h_db)
        rough = float("nan")
        if below5.sum() >= 7:
            e = h_db[below5]
            sm = np.convolve(np.pad(e, 3, "edge"), np.ones(7) / 7.0, "valid")
            rough = float(np.std(e - sm))
        band_db = 10.0 * np.log10(L_arr.mean(axis=0) / max(tot, 1e-18))
        nr_db = 10.0 * np.log10(np.nanmean(N_arr, axis=0) / max(tot, 1e-18) * 1000.0 + 1e-18)
        rows.append({
            "f0": f0,
            "band_12_db": band_db,
            "nr_12_db": nr_db,
            "h12": float(h_db[0] - h_db[1]),
            "h1": float(h_db[0] - 10.0 * math.log10(max(tot, 1e-18))),
            "rough": rough,
        })
    if not rows:
        return {"valid": False}
    b12 = np.nanmedian(np.vstack([r["band_12_db"] for r in rows]), axis=0)
    n12 = np.nanmedian(np.vstack([r["nr_12_db"] for r in rows]), axis=0)
    sub27 = n12[:7]
    sub27 = sub27[np.isfinite(sub27)]
    return {
        "valid": True,
        "n_spans": len(rows),
        "f0_hz": round(float(np.median([r["f0"] for r in rows])), 2),
        "band_12_db": {k: (round(float(v), 3) if np.isfinite(v) else None) for k, v in zip(THIN_12_NAMES, b12)},
        "nr_12_db": {k: (round(float(v), 3) if np.isfinite(v) else None) for k, v in zip(THIN_12_NAMES, n12)},
        "band_1900_2700_db": round(float(b12[BARI_1900_2700_IDX]), 3) if np.isfinite(b12[BARI_1900_2700_IDX]) else None,
        "valley_sub2700_db": round(float(np.median(sub27)), 3) if sub27.size else None,
        "h1_h2_db": _safe_median([r["h12"] for r in rows]),
        "h1_re_total_db": _safe_median([r["h1"] for r in rows]),
        "unevenness_db": _safe_median([r["rough"] for r in rows]),
    }


def extract_repeat_moved_pool(
    clips: list[tuple[np.ndarray, int]],
    mods: dict[str, Any],
    *,
    n_phase: int = 256,
    lag: int = 16,
) -> dict[str, Any]:
    """Exact `repeat.py --moved` 16-cycle decorrelation pooled across vibrato clips."""
    warnings.simplefilter("ignore")
    all_rows = []
    shift = n_phase // 12
    for y_in, sr_in in clips:
        y = np.asarray(y_in, dtype=np.float64)
        if y.ndim > 1:
            y = y.mean(axis=1)
        y2 = resample_poly(y, 2, 1)
        sr2 = sr_in * 2
        t, f = mods["natural"].pitch(y2, sr2)
        xs = np.arange(len(y2), dtype=np.float64) / sr2
        nyq = 0.48 * sr2
        B = [sosfiltfilt(butter(4, (lo, min(hi, nyq)), "band", fs=sr2, output="sos"), y2) for lo, hi in REPEAT_BANDS]
        for a, b in mods["natural"].held(f, 0.45):
            g = np.convolve(np.pad(f[a:b], 2, "edge"), np.ones(5) / 5.0, "valid")
            u = np.linspace(t[a], t[b - 1], (b - a) * 20)
            ph = np.concatenate([[0.0], np.cumsum(np.interp(u[:-1], t[a:b], g) * np.diff(u))])
            C = int(ph[-1])
            if C < 40:
                continue
            at = np.interp(np.arange(C * n_phase) / n_phase, ph, u)
            z = [np.interp(at, xs, x) for x in B]
            fc = np.interp(np.interp(np.arange(C) + 0.5, ph, u), t[a:b], g)
            for c in range(1, C - lag - 1, 3):
                r = []
                for x in z:
                    p = x[c * n_phase : (c + 1) * n_phase]
                    q = np.lib.stride_tricks.sliding_window_view(
                        x[(c + lag) * n_phase - shift : (c + lag + 1) * n_phase + shift],
                        n_phase,
                    )
                    r.append(float((q @ p / np.sqrt((q ** 2).sum(1) * (p @ p) + 1e-20)).max()))
                dc = abs(1200.0 * math.log2(max(float(fc[c + lag]), 1.0) / max(float(fc[c]), 1.0)))
                all_rows.append([dc] + r)

    if not all_rows:
        return {"n_pairs": 0, "bins": {}, "moved_35_70c_2k_3k6_5k8": None}

    M = np.asarray(all_rows, dtype=np.float64)
    bins_out: dict[str, Any] = {}
    for lo, hi in REPEAT_MOVE_BINS:
        m = M[(M[:, 0] >= lo) & (M[:, 0] < hi)]
        key = f"{lo}_{hi}c"
        if len(m) >= 5:
            med6 = [round(float(x), 4) for x in np.median(m[:, 1:], axis=0)]
            bins_out[key] = {
                "n": int(len(m)),
                "bands_6": med6,
                "at_2k1_3k6_5k8": [med6[2], med6[3], med6[4]],
            }
        else:
            bins_out[key] = {"n": int(len(m)), "bands_6": None, "at_2k1_3k6_5k8": None}

    b35 = bins_out.get("35_70c", {})
    return {
        "n_pairs": int(len(M)),
        "bins": bins_out,
        "moved_35_70c_2k_3k6_5k8": b35.get("at_2k1_3k6_5k8"),
    }


def extract_beauty_summary(y: np.ndarray, sr: int, mods: dict[str, Any]) -> dict[str, Any]:
    warnings.simplefilter("ignore")
    mono = y.mean(axis=1) if y.ndim > 1 else y
    rows = mods["beauty"].notes(mono.astype(np.float64), sr)
    keys = (
        "ring dB", "body dB", "air dB", "H1-H2", "partials move",
        "ring follows", "swell dB", "attack dB", "vib +-c", "vib Hz", "wander", "jit",
    )
    return {
        "n_notes": len(rows),
        **{k: _safe_median([r.get(k) for r in rows]) for k in keys},
    }


def extract_clicks_summary(y: np.ndarray, sr: int, mods: dict[str, Any]) -> dict[str, Any]:
    mono = np.asarray(y, dtype=np.float64)
    if mono.ndim > 1:
        mono = mono.mean(axis=1)
    n_blk = len(mono) // 480
    if n_blk == 0:
        return {"sung_s": 0.0, "n_loud_clicks": 0, "n_all_clicks": 0, "loud_clicks_per_min": 0.0, "all_clicks_per_min": 0.0}
    s = np.abs(mono[: n_blk * 480]).reshape(-1, 480).max(axis=1)
    peak = float(s.max())
    sung_s = float((s > 0.02 * peak).sum() * 480 / sr) if peak > 1e-8 else 0.0
    sung_min = max(sung_s / 60.0, 1e-6)
    cl = mods["clicks"].clicks(mono, sr)
    n_loud = sum(1 for _, u, lv in cl if u > 12.0 and lv > -25.0)
    return {
        "sung_s": round(sung_s, 3),
        "n_loud_clicks": int(n_loud),
        "n_all_clicks": int(len(cl)),
        "loud_clicks_per_min": round(float(n_loud / sung_min), 3),
        "all_clicks_per_min": round(float(len(cl) / sung_min), 3),
    }


def extract_voice_harshness_summary(y: np.ndarray, sr: int, *, max_sharp_windows: int = 80) -> dict[str, Any]:
    """Run `soundbench.scripts.voice_harshness` metrics cleanly at 48 kHz."""
    mono = np.asarray(y, dtype=np.float64)
    if mono.ndim > 1:
        mono = mono.mean(axis=1)
    if len(mono) < int(0.5 * sr) or float(np.sqrt(np.mean(mono ** 2))) < 1e-8:
        return {"valid": False}
    y48 = _resample_audio(mono, sr, voice_harshness.SR)
    try:
        starts, w = voice_harshness.windows(y48)
        if len(starts) == 0:
            return {"valid": False}
        sung = np.concatenate([y48[s : s + w] for s in starts])
        rms_sung = float(np.sqrt(np.mean(sung ** 2)))
        if rms_sung < 1e-12:
            return {"valid": False}
        pascal = 2e-5 * 10.0 ** (70.0 / 20.0) / rms_sung
        rows = [voice_harshness.window_measures(y48[s : s + w]) for s in starts]
        presence = np.array([r[0] for r in rows], dtype=np.float64)
        glare = np.array([r[1] for r in rows], dtype=np.float64)
        purity = np.array([r[2] for r in rows], dtype=np.float64)
        level = np.array([10.0 * np.log10(np.mean(y48[s : s + w] ** 2) + 1e-20) for s in starts], dtype=np.float64)
        loud = level >= np.percentile(level, 95) - 6.0
        if loud.sum() < voice_harshness.MIN_LOUD:
            loud = level >= np.sort(level)[-min(voice_harshness.MIN_LOUD, len(level))]
        whistle = float(np.mean([(r[3] > 0.5) and (r[4] > 500.0) for r, l in zip(rows, loud) if l]))
        part_share_med = float(np.median([r[3] for r, l in zip(rows, loud) if l]))

        sharp_stats = None
        try:
            from mosqito.sq_metrics import sharpness_din_st

            if len(starts) > max_sharp_windows:
                sh_starts = starts[np.linspace(0, len(starts) - 1, max_sharp_windows, dtype=int)]
            else:
                sh_starts = starts
            sharp = np.array(
                [float(sharpness_din_st(y48[s : s + w] * pascal, voice_harshness.SR, field_type="free")) for s in sh_starts],
                dtype=np.float64,
            )
            sharp = sharp[np.isfinite(sharp)]
            if sharp.size:
                sharp_stats = {
                    "median": round(float(np.median(sharp)), 3),
                    "p95": round(float(np.percentile(sharp, 95)), 3),
                    "p99": round(float(np.percentile(sharp, 99)), 3),
                }
        except Exception:
            sharp_stats = None
    except Exception as exc:
        return {"valid": False, "error": str(exc)}

    out: dict[str, Any] = {
        "valid": True,
        "windows": int(len(starts)),
        "sung_seconds": round(float(len(starts) * voice_harshness.HOP_S), 2),
        "whistle": round(whistle, 4),
        "partial_share_median": round(part_share_med, 4),
        "sharpness_acum": sharp_stats,
    }
    for name, v in (("presence_db", presence), ("glare_db", glare), ("purity_db", purity)):
        vf = v[np.isfinite(v)]
        out[name] = (
            {
                "median": round(float(np.median(vf)), 3),
                "p95": round(float(np.percentile(vf, 95)), 3),
                "p99": round(float(np.percentile(vf, 99)), 3),
            }
            if vf.size
            else None
        )
    return out


# ---------------------------------------------------------------------------
# Held-out VocalSet matched task synthesis
# ---------------------------------------------------------------------------

def _resolve_manifest_wav(task: dict[str, Any], data_dir: Path | None) -> Path | None:
    p = Path(task["path"])
    if p.exists():
        return p
    if data_dir is not None and task.get("rel_path"):
        cand = data_dir / task["corpus"] / task["rel_path"]
        if cand.exists():
            return cand
    return None


def _build_row_notes(tonic_midi: int, *, lead_in_s: float = 0.40, eighth_s: float = 0.28) -> tuple[list[tuple[float, float, float]], float]:
    notes: list[tuple[float, float, float]] = []
    t = lead_in_s
    for semi, beats, gap_beats in ROW_MELODY_STEPS:
        dur = beats * eighth_s
        notes.append((t, t + dur, float(tonic_midi + semi)))
        t += (beats + gap_beats) * eighth_s
    return notes, t + 0.65


def _messa_drive_envelope(t_start: float, t_end: float, total_s: float, fps: float) -> np.ndarray:
    """Smooth crescendo-decrescendo drive envelope `-0.9 -> +0.8 -> -0.9` Np over [t_start, t_end]."""
    T = int(math.ceil(total_s * fps)) + 4
    t = np.arange(T, dtype=np.float64) / fps
    u = np.clip((t - t_start) / max(t_end - t_start, 1e-6), 0.0, 1.0)
    arch = 0.5 * (1.0 - np.cos(2.0 * math.pi * u))  # 0 -> 1 -> 0 smoothly
    drive = -0.9 + 1.7 * arch
    drive[(t < t_start) | (t > t_end)] = -0.9
    return drive


def evaluate_vocalset_matched(
    *,
    singer,
    mods: dict[str, Any],
    voice4_toml: dict[str, Any],
    physics_profile: dict[str, Any] | None,
    manifest: dict[str, Any],
    yardstick: dict[str, Any],
    real_features: dict[str, dict[str, Any]],
    out_dir: Path,
    data_dir: Path | None,
    target_lufs: float,
    seed: int,
    skip_asr: bool,
    asr_models: tuple[str, ...],
    save_wavs: bool,
) -> dict[str, Any]:
    """Render and score all held-out VocalSet matched tasks for alto (vs f4) and baritone (vs m11)."""
    sr = int(mods["tract"].SR)
    fps = float(mods["tract"].FPS)
    wav_dir = out_dir / "wavs" / "vocalset"
    if save_wavs:
        wav_dir.mkdir(parents=True, exist_ok=True)

    # Index manifest tasks by (singer, task_key) and calibration cloud buckets by (voice_class, task_key)
    tasks = manifest["tasks"]
    by_singer_tkey: dict[tuple[str, str], dict[str, Any]] = {}
    cloud_buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for t in tasks:
        if t["corpus"] != "vocalset":
            continue
        by_singer_tkey[(t["singer"], t["task_key"])] = t
        if t["split"] in ("train", "val") and real_features.get(t["eval_id"], {}).get("valid"):
            cloud_buckets.setdefault((t["voice_class"], t["task_key"]), []).append(t)

    clip_rows: list[dict[str, Any]] = []
    by_voice_summary: dict[str, Any] = {}
    asr_row_pairs: list[dict[str, Any]] = []
    all_clicks_clips: list[dict[str, Any]] = []
    thin_ref_cache: dict[str, dict[str, Any]] = {}

    def _ref_thin(task: dict[str, Any] | None) -> dict[str, Any] | None:
        if task is None:
            return None
        eid = task["eval_id"]
        if eid in thin_ref_cache:
            return thin_ref_cache[eid]
        wav_p = _resolve_manifest_wav(task, data_dir)
        if wav_p is None:
            thin_ref_cache[eid] = {"valid": False}
            return thin_ref_cache[eid]
        ry, rsr = load_mono(wav_p, target_sr=ANALYSIS_SR, start_s=task.get("start_s"), end_s=task.get("end_s"))
        res = extract_thin_12band(ry, rsr, mods)
        thin_ref_cache[eid] = res
        return res

    for vp in VOICE_PROFILES:
        vname = vp["voice_name"]
        ref_singer = vp["ref_singer"]
        vc = vp["voice_class"]
        s_cfg = dict(voice4_toml["singers"][vname])
        s_cfg["doubles"] = 0
        s_cfg["room_db"] = -99.0
        vib_rate, vib_depth = float(s_cfg["vibrato"][0]), float(s_cfg["vibrato"][1])

        # Helper to lookup held-out singer's reference f0 for a task
        def _ref_f0(tkey: str, fallback: float) -> float:
            task = by_singer_tkey.get((ref_singer, tkey))
            if task:
                if task.get("expected_f0_hz"):
                    return float(task["expected_f0_hz"])
                rf = real_features.get(task["eval_id"], {})
                med = (rf.get("pitch") or {}).get("median_f0_hz")
                if med:
                    return float(med)
            return fallback

        # Determine realistic messa pitch fallback & row tonic from held-out singer
        messa_f0s = [
            _ref_f0(f"long_messa:{v}", 0.0)
            for v in VOWELS
            if (ref_singer, f"long_messa:{v}") in by_singer_tkey
        ]
        messa_f0s = [x for x in messa_f0s if x > 40.0]
        messa_fallback = float(np.median(messa_f0s)) if messa_f0s else 0.5 * (vp["default_f0_low"] + vp["default_f0_high"])

        row_ref_f0s = [
            _ref_f0(tk, 0.0)
            for tk in ("excerpt_row_straight", "excerpt_row_vibrato")
            if (ref_singer, tk) in by_singer_tkey
        ]
        row_ref_f0s = [x for x in row_ref_f0s if x > 40.0]
        if row_ref_f0s:
            # Row melody median pitch sits ~+4 semitones above tonic
            est_tonic = int(round(_hz_to_midi(float(np.median(row_ref_f0s))) - 4.0))
            lo_b, hi_b = vp["tonic_midi_bounds"]
            row_tonic = max(lo_b, min(hi_b, est_tonic))
        else:
            row_tonic = vp["default_row_tonic_midi"]

        # Build the 22 matched tasks for this voice
        synth_jobs: list[dict[str, Any]] = []
        # 1) 5 low & 5 high straight held vowels
        for kind, fallback in (("long_straight_low", vp["default_f0_low"]), ("long_straight_high", vp["default_f0_high"])):
            for vi, v in enumerate(VOWELS):
                tkey = f"{kind}:{v}"
                f0_hz = _ref_f0(tkey, fallback)
                midi = _hz_to_midi(f0_hz)
                synth_jobs.append({
                    "task_group": f"held_vowel_{kind.split('_')[-1]}",
                    "task_key": tkey,
                    "vowel": v,
                    "notes": [(0.30, 2.70, midi)],
                    "words": VOWEL_WORD[v],
                    "lexicon": VOWEL_LEXICON,
                    "vibrato": (vib_rate, 0.0),
                    "length": 3.1,
                    "drive": None,
                    "target_f0_hz": f0_hz,
                    "seed": seed + 100 * (0 if kind.endswith("low") else 1) + vi,
                })

        # 2) 5 messa di voce held-vowel swells (-0.9 -> +0.8 -> -0.9 Np over 3.2 s)
        for vi, v in enumerate(VOWELS):
            tkey = f"long_messa:{v}"
            f0_hz = _ref_f0(tkey, messa_fallback)
            midi = _hz_to_midi(f0_hz)
            synth_jobs.append({
                "task_group": "messa_di_voce",
                "task_key": tkey,
                "vowel": v,
                "notes": [(0.30, 3.50, midi)],
                "words": VOWEL_WORD[v],
                "lexicon": VOWEL_LEXICON,
                "vibrato": (vib_rate, vib_depth * 0.6),
                "length": 3.9,
                "drive": _messa_drive_envelope(0.30, 3.50, 3.9, fps),
                "target_f0_hz": f0_hz,
                "seed": seed + 200 + vi,
            })

        # 3) 5 vibrato held vowels (2.8 s with full singer vibrato)
        for vi, v in enumerate(VOWELS):
            tkey = f"vibrato:{v}"
            vib_fallback = 0.5 * (
                _ref_f0(f"long_straight_low:{v}", vp["default_f0_low"])
                + _ref_f0(f"long_straight_high:{v}", vp["default_f0_high"])
            )
            f0_hz = _ref_f0(tkey, vib_fallback)
            midi = _hz_to_midi(f0_hz)
            synth_jobs.append({
                "task_group": "technique_vibrato",
                "task_key": tkey,
                "vowel": v,
                "notes": [(0.30, 3.10, midi)],
                "words": VOWEL_WORD[v],
                "lexicon": VOWEL_LEXICON,
                "vibrato": (vib_rate, vib_depth),
                "length": 3.5,
                "drive": None,
                "target_f0_hz": f0_hz,
                "seed": seed + 300 + vi,
            })

        # 4) Sung English "Row, row, row your boat..." (straight & vibrato)
        row_notes, row_len = _build_row_notes(row_tonic)
        for ri, (tkey, vib_arg) in enumerate((
            ("excerpt_row_straight", (vib_rate, 0.0)),
            ("excerpt_row_vibrato", (vib_rate, vib_depth)),
        )):
            synth_jobs.append({
                "task_group": "sung_words_row",
                "task_key": tkey,
                "vowel": None,
                "notes": row_notes,
                "words": ROW_WORDS,
                "lexicon": ROW_LEXICON,
                "vibrato": vib_arg,
                "length": row_len,
                "drive": None,
                "target_f0_hz": None,
                "seed": seed + 400 + ri,
                "is_row": True,
            })

        voice_clips: list[dict[str, Any]] = []
        vibrato_audio_pool: list[tuple[np.ndarray, int]] = []
        concat_for_harshness: list[np.ndarray] = []

        for job in synth_jobs:
            t0 = time.perf_counter()
            audio, _ = sing_dry(
                singer,
                job["notes"],
                job["words"],
                s_cfg,
                vibrato=job["vibrato"],
                seed=job["seed"],
                length=job["length"],
                lexicon=job["lexicon"],
                drive=job["drive"],
                physics_profile=physics_profile,
            )
            render_s = time.perf_counter() - t0
            matched, lufs_info = match_lufs(audio, sr, target_lufs=target_lufs)
            safe_key = job["task_key"].replace(":", "_")
            wav_path = wav_dir / f"{vname}_{safe_key}.wav"
            if save_wavs:
                sf.write(str(wav_path), matched, sr, subtype="FLOAT")

            if job["task_group"] == "technique_vibrato":
                vibrato_audio_pool.append((matched.astype(np.float64), sr))
            concat_for_harshness.append(matched.astype(np.float64))

            # Acoustic feature extraction & yardstick H-unit scoring
            feat = extract_acoustic_features(
                (matched, sr),
                voice_class=vc,
                target_f0_hz=job["target_f0_hz"],
                compute_repeat=True,
                compute_sharpness=True,
            )
            ref_task = by_singer_tkey.get((ref_singer, job["task_key"]))
            ref_feat = real_features.get(ref_task["eval_id"]) if ref_task else None

            vs_ho_score = None
            if feat.get("valid") and ref_feat and ref_feat.get("valid"):
                comp_ho = compare_acoustic_features(feat, ref_feat)
                vs_ho_score = score_comparison_in_h_units(comp_ho, yardstick)

            # Same-voice-class Human Cloud distance (strictly non-heldout singers)
            cloud_peers = cloud_buckets.get((vc, job["task_key"]), [])
            cloud_hs: list[float] = []
            if feat.get("valid"):
                for peer in cloud_peers:
                    pf = real_features.get(peer["eval_id"])
                    if not pf or not pf.get("valid"):
                        continue
                    sc_p = score_comparison_in_h_units(compare_acoustic_features(feat, pf), yardstick)
                    if sc_p["composite_H"] is not None:
                        cloud_hs.append(sc_p["composite_H"])
            cloud_med_H = _safe_median(cloud_hs)
            cloud_nn_H = round(float(min(cloud_hs)), 4) if cloud_hs else None

            # Specialized diagnostics: thin 12-band, beauty, clicks
            thin_s = extract_thin_12band(matched, sr, mods)
            thin_r = _ref_thin(ref_task)
            beauty_s = extract_beauty_summary(matched, sr, mods)
            clicks_s = extract_clicks_summary(matched, sr, mods)
            all_clicks_clips.append(clicks_s)

            # Key signed physical residuals (synth - ref)
            b19_27_err = None
            valley_sub27_err = None
            h1_tot_err_signed = None
            if thin_s.get("valid") and thin_r and thin_r.get("valid"):
                if thin_s.get("band_1900_2700_db") is not None and thin_r.get("band_1900_2700_db") is not None:
                    b19_27_err = round(thin_s["band_1900_2700_db"] - thin_r["band_1900_2700_db"], 3)
                if thin_s.get("valley_sub2700_db") is not None and thin_r.get("valley_sub2700_db") is not None:
                    valley_sub27_err = round(thin_s["valley_sub2700_db"] - thin_r["valley_sub2700_db"], 3)
                if thin_s.get("h1_re_total_db") is not None and thin_r.get("h1_re_total_db") is not None:
                    h1_tot_err_signed = round(thin_s["h1_re_total_db"] - thin_r["h1_re_total_db"], 3)
            elif feat.get("valid") and ref_feat and ref_feat.get("valid"):
                sh1 = (feat.get("harmonic_bands") or {}).get("h1_re_total_db")
                rh1 = (ref_feat.get("harmonic_bands") or {}).get("h1_re_total_db")
                if sh1 is not None and rh1 is not None:
                    h1_tot_err_signed = round(sh1 - rh1, 3)

            messa_slope_synth = (feat.get("dynamics") or {}).get("alpha_vs_level_slope")
            messa_slope_ref = (ref_feat.get("dynamics") or {}).get("alpha_vs_level_slope") if ref_feat else None
            messa_slope_err = (
                round(messa_slope_synth - messa_slope_ref, 4)
                if (messa_slope_synth is not None and messa_slope_ref is not None)
                else None
            )

            row_entry: dict[str, Any] = {
                "clip_id": f"{vname}:{job['task_key']}",
                "voice": vname,
                "ref_singer": ref_singer,
                "voice_class": vc,
                "task_group": job["task_group"],
                "task_key": job["task_key"],
                "vowel": job["vowel"],
                "target_f0_hz": round(job["target_f0_hz"], 2) if job["target_f0_hz"] else None,
                "wav": str(wav_path) if save_wavs else None,
                "render_s": round(render_s, 3),
                "lufs": lufs_info,
                "vs_heldout_H": vs_ho_score["composite_H"] if vs_ho_score else None,
                "vs_cloud_median_H": cloud_med_H,
                "vs_cloud_nearest_H": cloud_nn_H,
                "n_cloud_peers": len(cloud_hs),
                "vs_heldout_per_metric_H": vs_ho_score["per_metric_H"] if vs_ho_score else None,
                "vs_heldout_physical": vs_ho_score["per_metric_physical"] if vs_ho_score else None,
                "thin_synth": thin_s,
                "thin_ref": thin_r,
                "band_1900_2700_err_db": b19_27_err,
                "valley_sub2700_err_db": valley_sub27_err,
                "h1_re_total_err_signed_db": h1_tot_err_signed,
                "messa_alpha_slope_synth": messa_slope_synth,
                "messa_alpha_slope_ref": messa_slope_ref,
                "messa_alpha_slope_err": messa_slope_err,
                "beauty": beauty_s,
                "clicks": clicks_s,
                "pitch_median_f0_hz": (feat.get("pitch") or {}).get("median_f0_hz"),
                "pitch_err_cents": (feat.get("pitch") or {}).get("pitch_error_median_cents"),
            }
            voice_clips.append(row_entry)
            clip_rows.append(row_entry)

            if job.get("is_row"):
                asr_row_pairs.append({
                    "item_id": f"{vname}:{job['task_key']}",
                    "corpus": "voice4_row",
                    "split": "heldout_eval",
                    "singer": vname,
                    "voice_class": vc,
                    "technique": job["task_key"],
                    "path": str(wav_path) if save_wavs else (matched, sr),
                    "reference": ROW_LYRIC,
                })

            print(
                f"  [{vname:8s}] {job['task_key']:24s} "
                f"H_ho={row_entry['vs_heldout_H'] if row_entry['vs_heldout_H'] is not None else 'n/a'} "
                f"H_cld={cloud_med_H if cloud_med_H is not None else 'n/a'} "
                f"1.9-2.7k={b19_27_err if b19_27_err is not None else 'n/a'} "
                f"val<2.7k={valley_sub27_err if valley_sub27_err is not None else 'n/a'}",
                flush=True,
            )

        # Pool vibrato clips for exact `repeat.py --moved` 16-cycle 35-70c decorrelation
        rep_synth = extract_repeat_moved_pool(vibrato_audio_pool, mods)
        ref_vib_pool: list[tuple[np.ndarray, int]] = []
        for v in VOWELS:
            rt = by_singer_tkey.get((ref_singer, f"vibrato:{v}"))
            if rt is not None:
                wp = _resolve_manifest_wav(rt, data_dir)
                if wp is not None:
                    ry, rsr = load_mono(wp, target_sr=ANALYSIS_SR, start_s=rt.get("start_s"), end_s=rt.get("end_s"))
                    ref_vib_pool.append((ry, rsr))
        rep_ref = extract_repeat_moved_pool(ref_vib_pool, mods) if ref_vib_pool else {"n_pairs": 0, "bins": {}, "moved_35_70c_2k_3k6_5k8": None}

        # Voice harshness over concatenated clips for this voice
        harsh_voice = extract_voice_harshness_summary(np.concatenate(concat_for_harshness), sr)

        # Aggregate 12-band signed errors on held vowels (low + high)
        held_vowel_clips = [c for c in voice_clips if c["task_group"] in ("held_vowel_low", "held_vowel_high")]
        messa_clips = [c for c in voice_clips if c["task_group"] == "messa_di_voce"]
        thin_12_signed: dict[str, float | None] = {}
        for bname in THIN_12_NAMES:
            diffs = []
            for c in held_vowel_clips:
                ts, tr = c["thin_synth"], c["thin_ref"]
                if ts and ts.get("valid") and tr and tr.get("valid"):
                    vs = ts["band_12_db"].get(bname)
                    vr = tr["band_12_db"].get(bname)
                    if vs is not None and vr is not None:
                        diffs.append(vs - vr)
            thin_12_signed[bname] = _safe_median(diffs)

        sung_total_s = sum(c["clicks"]["sung_s"] for c in voice_clips)
        loud_clicks_total = sum(c["clicks"]["n_loud_clicks"] for c in voice_clips)
        all_clicks_total = sum(c["clicks"]["n_all_clicks"] for c in voice_clips)
        sung_total_min = max(sung_total_s / 60.0, 1e-6)

        by_voice_summary[vname] = {
            "ref_singer": ref_singer,
            "voice_class": vc,
            "n_clips": len(voice_clips),
            "vs_heldout_H_median": _safe_median([c["vs_heldout_H"] for c in voice_clips]),
            "vs_heldout_H_mean": _safe_mean([c["vs_heldout_H"] for c in voice_clips]),
            "vs_cloud_median_H": _safe_median([c["vs_cloud_median_H"] for c in voice_clips]),
            "vs_cloud_nearest_H": _safe_median([c["vs_cloud_nearest_H"] for c in voice_clips]),
            "band_1900_2700_err_db": _safe_median([c["band_1900_2700_err_db"] for c in held_vowel_clips]),
            "h1_re_total_err_db": _safe_median([c["h1_re_total_err_signed_db"] for c in held_vowel_clips]),
            "valley_sub2700_err_db": _safe_median([c["valley_sub2700_err_db"] for c in held_vowel_clips]),
            "thin_12band_signed_err_db": thin_12_signed,
            "messa_alpha_slope_synth": _safe_median([c["messa_alpha_slope_synth"] for c in messa_clips]),
            "messa_alpha_slope_ref": _safe_median([c["messa_alpha_slope_ref"] for c in messa_clips]),
            "messa_alpha_slope_err": _safe_median([c["messa_alpha_slope_err"] for c in messa_clips]),
            "repeat_moved_synth": rep_synth,
            "repeat_moved_ref": rep_ref,
            "beauty_medians": {
                k: _safe_median([c["beauty"].get(k) for c in voice_clips])
                for k in ("ring dB", "body dB", "air dB", "H1-H2", "partials move", "ring follows", "swell dB", "vib +-c")
            },
            "clicks": {
                "sung_s": round(sung_total_s, 2),
                "n_loud_clicks": int(loud_clicks_total),
                "n_all_clicks": int(all_clicks_total),
                "loud_clicks_per_min": round(float(loud_clicks_total / sung_total_min), 3),
                "all_clicks_per_min": round(float(all_clicks_total / sung_total_min), 3),
            },
            "voice_harshness": harsh_voice,
        }

    # Run Whisper + Parakeet on rendered `row` clips
    asr_row_report = None
    if not skip_asr and asr_row_pairs:
        print("Running ASR (Whisper + Parakeet) on rendered VocalSet `row` clips...", flush=True)
        asr_row_report = asr_eval.evaluate_asr_items(asr_row_pairs, models=asr_models, word_timestamps=False)
        for r in asr_row_report["results"]:
            print(f"  [{r['model']:8s}] {r['item_id']:32s} WER={r['wer']:.3f}  {r['hypothesis'][:70]}", flush=True)

    return {
        "by_voice": by_voice_summary,
        "clips": clip_rows,
        "asr_row": asr_row_report,
    }


# ---------------------------------------------------------------------------
# Sunlit Verse 1 evaluation (dry + optional cached in-band Soundbench mix)
# ---------------------------------------------------------------------------

def _compile_sunlit_midis(folk_root: Path, song_name: str, cfg: dict[str, Any], work_dir: Path) -> tuple[Path, Path]:
    score_dir = folk_root / cfg["score_dir"]
    gen_dir = work_dir / "gen"
    gen_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(cfg["ly"]).stem
    env = {**os.environ, "FOLK_OUT_DIR": str(gen_dir)}
    subprocess.run([sys.executable, str(score_dir / "gen_parts.py")], cwd=str(folk_root), env=env, check=True)
    subprocess.run([
        "lilypond", "-I", str(gen_dir),
        f"-dinclude-settings={folk_root / 'scripts/lilypond/sung-lyrics.ily'}",
        f"--output={work_dir / stem}",
        str(score_dir / cfg["ly"]),
    ], cwd=str(folk_root), check=True)
    score_mid = work_dir / f"{stem}.midi"
    perf_mid = work_dir / f"{stem}.performed.mid"
    subprocess.run([
        sys.executable, str(folk_root / "scripts/perform.py"),
        str(score_mid), str(perf_mid), "--sidecar", str(score_dir / cfg["toml"]),
    ], cwd=str(folk_root), check=True)
    return score_mid, perf_mid


def _discover_sunlit_cache(
    song_name: str,
    cfg: dict[str, Any],
    cache_dir: Path | None,
    folk_root: Path,
    work_dir: Path,
    compile_if_missing: bool,
) -> dict[str, Any] | None:
    """Find cached MIDIs, optional band backing WAV, and optional lyrics for a Sunlit song."""
    found: dict[str, Any] = {
        "score_midi": None,
        "performed_midi": None,
        "backing_wav": None,
        "reference_lyrics": None,
        "start_s": cfg["start_s"],
        "end_s": cfg["end_s"],
    }
    if cache_dir is not None and cache_dir.exists():
        # Check optional manifest JSON emitted by render_sunlit_compare.py build-backing
        for mname in ("sunlit_cache_manifest.json", "cache_manifest.json", "manifest.json", "backing_manifest.json"):
            mp = cache_dir / mname
            if mp.exists():
                try:
                    mdata = json.loads(mp.read_text())
                    entry = (mdata.get("songs") or mdata).get(song_name)
                    if isinstance(entry, dict):
                        for key, aliases in (
                            ("score_midi", ("score_midi", "score_mid")),
                            ("performed_midi", ("performed_midi", "performed_mid", "perf_midi")),
                            ("backing_wav", ("backing_wav", "band_wav", "band_backing_wav", "backing")),
                        ):
                            for al in aliases:
                                if entry.get(al):
                                    p = Path(entry[al])
                                    if not p.is_absolute():
                                        p = cache_dir / p
                                    if p.exists():
                                        found[key] = p
                                        break
                        for al in ("lyrics", "reference_lyrics", "v1_lyrics", "text"):
                            if entry.get(al):
                                found["reference_lyrics"] = str(entry[al]).strip()
                                break
                        if entry.get("start_s") is not None:
                            found["start_s"] = float(entry["start_s"])
                        if entry.get("end_s") is not None:
                            found["end_s"] = float(entry["end_s"])
                except Exception:
                    pass

        # Fallback glob discovery inside cache_dir / song_name or cache_dir
        search_dirs = [cache_dir / song_name, cache_dir]
        stem = Path(cfg["ly"]).stem
        for sd in search_dirs:
            if not sd.exists():
                continue
            if found["score_midi"] is None:
                for p in (sd / f"{stem}.midi", sd / "score.midi"):
                    if p.exists():
                        found["score_midi"] = p
                        break
            if found["performed_midi"] is None:
                for p in (sd / f"{stem}.performed.mid", sd / "performed.mid", sd / f"{stem}.performed.midi"):
                    if p.exists():
                        found["performed_midi"] = p
                        break
            if found["backing_wav"] is None:
                for pat in ("*backing*.wav", "*band*.wav", f"*{song_name}*no_vocal*.wav"):
                    hits = sorted(sd.glob(pat))
                    if hits:
                        found["backing_wav"] = hits[0]
                        break
            if found["reference_lyrics"] is None:
                for lpath in (sd / "lyrics.json", sd / f"{song_name}_lyrics.json", sd / "lyrics.txt"):
                    if lpath.exists():
                        if lpath.suffix == ".json":
                            ldata = json.loads(lpath.read_text())
                            if isinstance(ldata, dict):
                                found["reference_lyrics"] = (
                                    ldata.get(song_name) or ldata.get("lyrics") or ldata.get("text")
                                )
                        else:
                            found["reference_lyrics"] = lpath.read_text().strip()

    if (found["score_midi"] is None or found["performed_midi"] is None) and compile_if_missing:
        sdir = work_dir / "sunlit_midi" / song_name
        sdir.mkdir(parents=True, exist_ok=True)
        sm, pm = _compile_sunlit_midis(folk_root, song_name, cfg, sdir)
        found["score_midi"] = sm
        found["performed_midi"] = pm

    if found["score_midi"] is None or found["performed_midi"] is None:
        return None
    return found


def _extract_window_lyrics(rv, score, performed, track_idx: int, lexicon: dict[str, str] | None, start_s: float, end_s: float) -> str:
    """Extract exact ordered English words sung in [start_s, end_s) from MIDI lyrics + sing.syllables."""
    rows, syl = rv.line(score, performed, track_idx, lexicon)
    words: list[str] = []
    for r, s in zip(rows, syl):
        if start_s - 1e-3 <= r[0] < end_s and s is not None and s[4]:
            words.append(s[6])
    return " ".join(words).strip()


def evaluate_sunlit_verses(
    *,
    singer,
    mods: dict[str, Any],
    folk_root: Path,
    physics_profile: dict[str, Any] | None,
    physics_json: Path | None,
    sunlit_cache_dir: Path | None,
    compile_if_missing: bool,
    out_dir: Path,
    target_lufs: float,
    vocal_vs_band_db: float,
    skip_asr: bool,
    asr_models: tuple[str, ...],
    save_wavs: bool,
) -> dict[str, Any]:
    """Render and evaluate Borrowed Light V1 & It'll Keep V1 (dry and optional in-band)."""
    import mido

    rv = mods["render_voice4"]
    sr = int(mods["tract"].SR)
    wav_dir = out_dir / "wavs" / "sunlit"
    if save_wavs:
        wav_dir.mkdir(parents=True, exist_ok=True)

    songs_out: dict[str, Any] = {}
    asr_dry_pairs: list[dict[str, Any]] = []
    asr_band_pairs: list[dict[str, Any]] = []

    for song_name, cfg in SUNLIT_SONGS.items():
        assets = _discover_sunlit_cache(
            song_name, cfg, sunlit_cache_dir, folk_root, out_dir, compile_if_missing
        )
        if assets is None:
            continue

        score = mido.MidiFile(str(assets["score_midi"]))
        performed = mido.MidiFile(str(assets["performed_midi"]))
        sidecar = tomllib.loads((folk_root / cfg["score_dir"] / cfg["toml"]).read_text())
        sing_cfg = sidecar.get("singing", {})
        parts_tbl = sidecar.get("voice4", {}).get("parts", {})
        lexicon = sing_cfg.get("lexicon")
        base_seed = int(sing_cfg.get("seed", 7))
        marks = sing_cfg.get("marks", ())
        start_s = float(assets["start_s"])
        end_s = float(assets["end_s"])
        i0 = int(round(start_s * sr))
        # Preserve up to +1.5 s tail on dry renders so notes starting just before end_s finish cleanly;
        # when band backing is present, backing slice governs exact alignment.
        dry_end_s = end_s + 1.5 if assets["backing_wav"] is None else end_s
        i1_dry = int(round(dry_end_s * sr))
        win_len = max(1, i1_dry - i0)

        dry_mix = np.zeros(win_len, dtype=np.float64)
        part_info: dict[str, Any] = {}
        extracted_lyrics = ""

        for part_name in cfg["parts"]:
            matches = [i for i, t in enumerate(score.tracks) if part_name in t.name.split(":") and rv.notes(t)]
            if not matches:
                continue
            idx = matches[0]
            part_cfg = dict(parts_tbl.get(part_name, {"singer": part_name}))
            # Force single dry voice (doubles=0, room_db=-99)
            part_cfg["doubles"] = 0
            part_cfg["room_db"] = -99.0
            s_opts, _ = rv.settings(part_cfg)
            s_opts["doubles"] = 0
            s_opts["room_db"] = -99.0
            if "physics" in getattr(rv, "KEYS", set()):
                if physics_json is not None:
                    s_opts["physics"] = str(physics_json)
                elif physics_profile is not None:
                    s_opts["physics"] = physics_profile

            if part_name == cfg["lyric_part"]:
                extracted_lyrics = _extract_window_lyrics(rv, score, performed, idx, lexicon, start_s, end_s)

            # Check if this part has any notes inside [start_s, end_s)
            rows_chk, _ = rv.line(score, performed, idx, lexicon)
            in_win = [r for r in rows_chk if start_s - 1e-3 <= r[0] < end_s]
            if not in_win:
                part_info[part_name] = {"n_notes": 0, "skipped": True}
                continue

            t0 = time.perf_counter()
            audio, rsr, _ = rv.render(
                singer, score, performed, idx, s_opts, lexicon, base_seed + idx, marks, start=start_s, end=end_s
            )
            dt = time.perf_counter() - t0
            mono = audio.mean(axis=1) if audio.ndim > 1 else audio
            if rsr != sr:
                mono = _resample_audio(mono, rsr, sr)
            seg = np.zeros(win_len, dtype=np.float64)
            avail = min(len(mono) - i0, win_len)
            if avail > 0:
                seg[:avail] = mono[i0 : i0 + avail]
            dry_mix += seg
            part_info[part_name] = {"n_notes": len(in_win), "render_s": round(dt, 2)}

        ref_lyrics = assets["reference_lyrics"] or extracted_lyrics
        dry_matched, dry_lufs = match_lufs(dry_mix, sr, target_lufs=target_lufs)
        dry_wav = wav_dir / f"{song_name}_v1_dry.wav"
        if save_wavs:
            sf.write(str(dry_wav), dry_matched, sr, subtype="FLOAT")

        clicks_dry = extract_clicks_summary(dry_matched, sr, mods)
        beauty_dry = extract_beauty_summary(dry_matched, sr, mods)
        harsh_dry = extract_voice_harshness_summary(dry_matched, sr)

        song_entry: dict[str, Any] = {
            "start_s": start_s,
            "end_s": end_s,
            "parts": part_info,
            "reference_lyrics": ref_lyrics,
            "dry_wav": str(dry_wav) if save_wavs else None,
            "dry_lufs": dry_lufs,
            "clicks": clicks_dry,
            "beauty": beauty_dry,
            "voice_harshness": harsh_dry,
            "band_backing_wav": str(assets["backing_wav"]) if assets["backing_wav"] else None,
            "inband_wav": None,
            "inband_lufs": None,
        }

        if ref_lyrics:
            asr_dry_pairs.append({
                "item_id": f"sunlit_dry:{song_name}",
                "corpus": "sunlit_dry",
                "split": "verse1",
                "singer": "+".join(cfg["parts"]),
                "voice_class": "mixed",
                "technique": "dry",
                "path": str(dry_wav) if save_wavs else (dry_matched, sr),
                "reference": ref_lyrics,
            })

        # Optional equal-gated-LUFS mix behind cached Soundbench band backing
        if assets["backing_wav"] is not None:
            band_y, bsr = sf.read(str(assets["backing_wav"]), dtype="float64", always_2d=True)
            if bsr != sr:
                band_y = _resample_audio(band_y, bsr, sr)
            # Align backing window to vocal window length
            i1_band = i0 + win_len
            if len(band_y) >= i1_band and abs(len(band_y) - win_len) > int(2.0 * sr):
                band_seg = band_y[i0:i1_band]
            else:
                band_seg = np.zeros((win_len, band_y.shape[1]), dtype=np.float64)
                n_copy = min(len(band_y), win_len)
                band_seg[:n_copy] = band_y[:n_copy]

            band_lufs = measure_lufs_bs1770(band_seg, sr)
            vox_target_lufs = (band_lufs + vocal_vs_band_db) if np.isfinite(band_lufs) else target_lufs
            vox_for_mix, vox_mix_info = match_lufs(dry_mix, sr, target_lufs=vox_target_lufs, peak_limit=0.95)
            # Place mono vocal centered in stereo (equal-power -3 dB per channel preserves LUFS sum!)
            if band_seg.shape[1] == 2:
                vox_st = np.column_stack([vox_for_mix, vox_for_mix]) / math.sqrt(2.0)
            else:
                vox_st = vox_for_mix[:, None]
            mix_raw = band_seg + vox_st
            mix_matched, mix_lufs = match_lufs(mix_raw, sr, target_lufs=target_lufs)
            band_wav_out = wav_dir / f"{song_name}_v1_inband.wav"
            if save_wavs:
                sf.write(str(band_wav_out), mix_matched, sr, subtype="FLOAT")

            song_entry["inband_wav"] = str(band_wav_out) if save_wavs else None
            song_entry["inband_lufs"] = {
                "band_orig_lufs": round(band_lufs, 3) if np.isfinite(band_lufs) else None,
                "vocal_matched_lufs": vox_mix_info["achieved_lufs"],
                "vocal_vs_band_db": vocal_vs_band_db,
                "mix": mix_lufs,
            }
            if ref_lyrics:
                asr_band_pairs.append({
                    "item_id": f"sunlit_band:{song_name}",
                    "corpus": "sunlit_band",
                    "split": "verse1",
                    "singer": "+".join(cfg["parts"]),
                    "voice_class": "mixed",
                    "technique": "inband",
                    "path": str(band_wav_out) if save_wavs else (mix_matched, sr),
                    "reference": ref_lyrics,
                })

        songs_out[song_name] = song_entry
        print(
            f"  [sunlit] {song_name:16s} dry_lufs={dry_lufs['achieved_lufs']} "
            f"clicks={clicks_dry['loud_clicks_per_min']}/min "
            f"inband={'yes' if song_entry['inband_wav'] else 'no'}",
            flush=True,
        )

    asr_dry_report = None
    asr_band_report = None
    if not skip_asr and asr_dry_pairs:
        print("Running ASR (Whisper + Parakeet) on Sunlit dry verses...", flush=True)
        asr_dry_report = asr_eval.evaluate_asr_items(asr_dry_pairs, models=asr_models, word_timestamps=False)
        for r in asr_dry_report["results"]:
            print(f"  [{r['model']:8s}] {r['item_id']:32s} WER={r['wer']:.3f}  {r['hypothesis'][:70]}", flush=True)
    if not skip_asr and asr_band_pairs:
        print("Running ASR (Whisper + Parakeet) on Sunlit in-band verses...", flush=True)
        asr_band_report = asr_eval.evaluate_asr_items(asr_band_pairs, models=asr_models, word_timestamps=False)
        for r in asr_band_report["results"]:
            print(f"  [{r['model']:8s}] {r['item_id']:32s} WER={r['wer']:.3f}  {r['hypothesis'][:70]}", flush=True)

    return {
        "songs": songs_out,
        "asr_dry": asr_dry_report,
        "asr_band": asr_band_report,
    }


# ---------------------------------------------------------------------------
# Summary assembly & CLI
# ---------------------------------------------------------------------------

def _extract_asr_mean_wer(report: dict[str, Any] | None, model: str) -> float | None:
    if not report:
        return None
    return ((report.get("summary") or {}).get(model) or {}).get("all", {}).get("mean_wer")


def run_prod_eval(args: argparse.Namespace) -> dict[str, Any]:
    folk_root = _find_folk_root(args.folk_root)
    mods = _import_voice4_modules(folk_root)
    voice4_toml = tomllib.loads((folk_root / "instruments/voices/voice4.toml").read_text())

    manifest = json.loads(args.manifest.read_text())
    yardstick = json.loads(args.yardstick.read_text())
    real_feat_path = args.real_features or (args.manifest.parent / "real_singer_features.json")
    real_features = json.loads(real_feat_path.read_text())["features"]

    physics_profile = load_physics_profile_dict(args.physics_json, args.physics_name, voice4_toml)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Loading voice4 Singer ({args.weights}) | physics={args.physics_name} "
        f"| profile={'custom' if physics_profile else 'stock'}",
        flush=True,
    )
    singer = build_singer(mods, args.weights, device=args.device, physics_profile=physics_profile)
    asr_models = tuple(args.asr_models)

    print("1) Running held-out VocalSet matched synthesis & acoustic scoring...", flush=True)
    vs_res = evaluate_vocalset_matched(
        singer=singer,
        mods=mods,
        voice4_toml=voice4_toml,
        physics_profile=physics_profile,
        manifest=manifest,
        yardstick=yardstick,
        real_features=real_features,
        out_dir=args.out_dir,
        data_dir=args.data_dir,
        target_lufs=args.target_lufs,
        seed=args.seed,
        skip_asr=args.skip_asr,
        asr_models=asr_models,
        save_wavs=not args.no_save_wavs,
    )

    sunlit_res = {"songs": {}, "asr_dry": None, "asr_band": None}
    if args.sunlit_cache_dir is not None or args.compile_sunlit_midi:
        print("2) Running Sunlit Verse 1 evaluation...", flush=True)
        sunlit_res = evaluate_sunlit_verses(
            singer=singer,
            mods=mods,
            folk_root=folk_root,
            physics_profile=physics_profile,
            physics_json=args.physics_json,
            sunlit_cache_dir=args.sunlit_cache_dir,
            compile_if_missing=args.compile_sunlit_midi,
            out_dir=args.out_dir,
            target_lufs=args.target_lufs,
            vocal_vs_band_db=args.vocal_vs_band_db,
            skip_asr=args.skip_asr,
            asr_models=asr_models,
            save_wavs=not args.no_save_wavs,
        )

    alto_s = vs_res["by_voice"]["alto"]
    bari_s = vs_res["by_voice"]["baritone"]
    clips = vs_res["clips"]

    # Group aggregates for round-over-round diffing
    by_task_group: dict[str, Any] = {}
    for tg in sorted({c["task_group"] for c in clips}):
        sub = [c for c in clips if c["task_group"] == tg]
        by_task_group[tg] = {
            "n": len(sub),
            "vs_heldout_H_median": _safe_median([c["vs_heldout_H"] for c in sub]),
            "vs_cloud_median_H": _safe_median([c["vs_cloud_median_H"] for c in sub]),
            "valley_sub2700_err_db": _safe_median([c["valley_sub2700_err_db"] for c in sub]),
            "h1_re_total_err_db": _safe_median([c["h1_re_total_err_signed_db"] for c in sub]),
            "messa_alpha_slope_err": _safe_median([c["messa_alpha_slope_err"] for c in sub]),
        }

    # Global clicks/min across all rendered VocalSet + dry Sunlit clips
    tot_sung_s = alto_s["clicks"]["sung_s"] + bari_s["clicks"]["sung_s"]
    tot_loud_clicks = alto_s["clicks"]["n_loud_clicks"] + bari_s["clicks"]["n_loud_clicks"]
    tot_all_clicks = alto_s["clicks"]["n_all_clicks"] + bari_s["clicks"]["n_all_clicks"]
    for sinfo in sunlit_res["songs"].values():
        tot_sung_s += sinfo["clicks"]["sung_s"]
        tot_loud_clicks += sinfo["clicks"]["n_loud_clicks"]
        tot_all_clicks += sinfo["clicks"]["n_all_clicks"]
    tot_sung_min = max(tot_sung_s / 60.0, 1e-6)

    messa_clips = [c for c in clips if c["task_group"] == "messa_di_voce"]
    held_vowel_clips = [c for c in clips if c["task_group"] in ("held_vowel_low", "held_vowel_high")]

    summary: dict[str, Any] = {
        "schema_version": "voice4_prod_eval_v1",
        "physics_name": args.physics_name,
        "weights": str(args.weights),
        "physics_json": str(args.physics_json) if args.physics_json else None,
        "step": int(getattr(singer, "step", -1)),
        "target_lufs": args.target_lufs,
        # --- Headline calibrated H-unit metrics ---
        "alto_vs_f4_H": alto_s["vs_heldout_H_median"],
        "baritone_vs_m11_H": bari_s["vs_heldout_H_median"],
        "overall_heldout_H": _safe_median([c["vs_heldout_H"] for c in clips]),
        "alto_vs_female_cloud_H": alto_s["vs_cloud_median_H"],
        "baritone_vs_male_cloud_H": bari_s["vs_cloud_median_H"],
        "overall_cloud_H": _safe_median([c["vs_cloud_median_H"] for c in clips]),
        # --- Headline targeted physical residuals ---
        "baritone_1900_2700_err_db": bari_s["band_1900_2700_err_db"],
        "alto_h1_re_total_err_db": alto_s["h1_re_total_err_db"],
        "baritone_h1_re_total_err_db": bari_s["h1_re_total_err_db"],
        "valley_sub2700_err_db": _safe_median([c["valley_sub2700_err_db"] for c in held_vowel_clips]),
        "alto_valley_sub2700_err_db": alto_s["valley_sub2700_err_db"],
        "baritone_valley_sub2700_err_db": bari_s["valley_sub2700_err_db"],
        "messa_alpha_slope_err": _safe_median([c["messa_alpha_slope_err"] for c in messa_clips]),
        "f4_moved16_2k_3k6_5k8": alto_s["repeat_moved_synth"]["moved_35_70c_2k_3k6_5k8"],
        "f4_ref_moved16_2k_3k6_5k8": alto_s["repeat_moved_ref"]["moved_35_70c_2k_3k6_5k8"],
        "m11_moved16_2k_3k6_5k8": bari_s["repeat_moved_synth"]["moved_35_70c_2k_3k6_5k8"],
        "m11_ref_moved16_2k_3k6_5k8": bari_s["repeat_moved_ref"]["moved_35_70c_2k_3k6_5k8"],
        "loud_clicks_per_min": round(float(tot_loud_clicks / tot_sung_min), 3),
        "all_clicks_per_min": round(float(tot_all_clicks / tot_sung_min), 3),
        # --- Headline ASR WERs ---
        "whisper_wer_row": _extract_asr_mean_wer(vs_res["asr_row"], "whisper"),
        "parakeet_wer_row": _extract_asr_mean_wer(vs_res["asr_row"], "parakeet"),
        "whisper_wer_sunlit_dry": _extract_asr_mean_wer(sunlit_res["asr_dry"], "whisper"),
        "parakeet_wer_sunlit_dry": _extract_asr_mean_wer(sunlit_res["asr_dry"], "parakeet"),
        "whisper_wer_sunlit_band": _extract_asr_mean_wer(sunlit_res["asr_band"], "whisper"),
        "parakeet_wer_sunlit_band": _extract_asr_mean_wer(sunlit_res["asr_band"], "parakeet"),
        # --- Full structured breakdowns ---
        "by_voice": vs_res["by_voice"],
        "by_task_group": by_task_group,
        "asr": {
            "row": vs_res["asr_row"],
            "sunlit_dry": sunlit_res["asr_dry"],
            "sunlit_band": sunlit_res["asr_band"],
        },
        "sunlit": sunlit_res["songs"],
        "clips": clips,
    }

    out_json = args.out_dir / "prod_eval_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== voice4 Production Evaluation Summary ===", flush=True)
    for k in (
        "physics_name",
        "alto_vs_f4_H",
        "baritone_vs_m11_H",
        "overall_heldout_H",
        "overall_cloud_H",
        "baritone_1900_2700_err_db",
        "alto_h1_re_total_err_db",
        "valley_sub2700_err_db",
        "messa_alpha_slope_err",
        "f4_moved16_2k_3k6_5k8",
        "f4_ref_moved16_2k_3k6_5k8",
        "loud_clicks_per_min",
        "whisper_wer_row",
        "parakeet_wer_row",
        "whisper_wer_sunlit_dry",
        "parakeet_wer_sunlit_dry",
        "whisper_wer_sunlit_band",
        "parakeet_wer_sunlit_band",
    ):
        print(f"  {k:28s}: {summary[k]}", flush=True)
    print(f"Wrote {out_json}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Standalone GPU production evaluator for voice4.pt + physics profiles")
    p.add_argument("--weights", type=Path, required=True, help="Path to voice4.pt")
    p.add_argument("--physics-json", type=Path, default=None, help="Optional fitted physics profile JSON")
    p.add_argument("--physics-name", default="baseline", help="Profile label (default: baseline)")
    p.add_argument("--manifest", type=Path, required=True, help="Path to frozen_eval_manifest.json")
    p.add_argument("--yardstick", type=Path, required=True, help="Path to human_cloud_yardstick.json")
    p.add_argument("--real-features", "--features", dest="real_features", type=Path, default=None, help="Path to real_singer_features.json")
    p.add_argument("--data-dir", type=Path, default=None, help="Optional corpus data root to resolve rel_path")
    p.add_argument("--sunlit-cache-dir", type=Path, default=None, help="Optional cached Sunlit MIDI + band backing dir")
    p.add_argument("--compile-sunlit-midi", action="store_true", help="Compile Sunlit MIDIs via LilyPond if not cached")
    p.add_argument("--folk-root", type=Path, default=None, help="Path to folk-variations checkout")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for WAVs and prod_eval_summary.json")
    p.add_argument("--skip-asr", action="store_true", help="Skip Whisper + Parakeet ASR scoring")
    p.add_argument("--asr-models", nargs="+", default=["whisper", "parakeet"], choices=["whisper", "parakeet"])
    p.add_argument("--target-lufs", type=float, default=-18.0, help="Integrated LUFS target (default: -18.0)")
    p.add_argument("--vocal-vs-band-db", type=float, default=0.0, help="Vocal LUFS offset vs band backing (default: 0.0)")
    p.add_argument("--seed", type=int, default=7, help="Base RNG seed")
    p.add_argument("--device", default=None, help="Torch device override (cuda/cpu)")
    p.add_argument("--no-save-wavs", action="store_true", help="Skip writing WAVs to disk")
    args = p.parse_args(argv)
    run_prod_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
