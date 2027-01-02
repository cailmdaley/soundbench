"""Unit tests for Signal QA reports, A/B comparisons, and 1440x900 diagnostic sheets."""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import librosa
import numpy as np
import pytest
import soundfile as sf

import soundbench
from soundbench.qa import _a_weighting_db, ab, report


def _png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", data[16:24])
    return width, height


def _clean_phrase(sr: int = 48000, dur_s: float = 2.0, freq_hz: float = 440.0, amp: float = 0.25, stereo: bool = True) -> np.ndarray:
    """Smoothly enveloped multi-harmonic tone with clean onset and decay to silence."""
    n = round(sr * dur_s)
    t = np.arange(n) / float(sr)
    attack = np.minimum(1.0, t / 0.015)
    decay = np.exp(-t / 0.35)
    # Smooth final 100 ms fade to exact silence.
    fade_n = round(0.1 * sr)
    fade = np.ones(n)
    fade[-fade_n:] = np.linspace(1.0, 0.0, fade_n) ** 2
    env = attack * decay * fade
    sig = amp * env * (0.75 * np.sin(2 * math.pi * freq_hz * t) + 0.25 * np.sin(2 * math.pi * 2 * freq_hz * t))
    if not stereo:
        return sig[:, None]
    sig_r = amp * env * (0.75 * np.sin(2 * math.pi * freq_hz * t + 0.08) + 0.25 * np.sin(2 * math.pi * 2 * freq_hz * t + 0.12))
    return np.column_stack([sig, sig_r])


def test_a_weighting_matches_librosa():
    freqs = np.geomspace(40.0, 16000.0, 64)
    ours = _a_weighting_db(freqs)
    ref = librosa.A_weighting(freqs)
    assert np.max(np.abs(ours - ref)) < 0.05


def test_report_clean_stereo_passes_and_draws_1440x900_sheet(tmp_path):
    sr = 48000
    audio = _clean_phrase(sr=sr, dur_s=2.4, freq_hz=440.0, amp=0.30, stereo=True)
    wav = tmp_path / "clean.wav"
    sheet = tmp_path / "clean.png"
    jout = tmp_path / "clean.json"
    sf.write(wav, audio, sr, subtype="FLOAT")

    rep = soundbench.report(wav, sheet=sheet, json_out=jout)
    assert rep.verdict == "PASS"
    assert rep.passed
    assert rep.failed_checks == []
    assert rep.warned_checks == []
    assert rep.channels == 2
    assert rep.sample_rate == sr
    assert rep.integrated_lufs is not None and -40.0 < rep.integrated_lufs < -5.0
    assert rep.click_count == 0
    assert rep.clipped_samples == 0
    assert rep.non_finite_samples == 0
    assert rep.stereo_correlation is not None and rep.stereo_correlation > 0.95
    assert rep.stereo_balance_db is not None and abs(rep.stereo_balance_db) < 0.2
    assert rep.octave_bands_db["500Hz"] > rep.octave_bands_db["63Hz"] + 30.0
    assert rep.octave_bands_db["500Hz"] > rep.octave_bands_db["8kHz"] + 30.0

    # JSON round-trip and exact 1440x900 PNG check.
    parsed = json.loads(jout.read_text())
    assert parsed["verdict"] == "PASS"
    assert parsed["failed_checks"] == []
    assert _png_size(sheet) == (1440, 900)
    assert "PASS" in rep.to_table()


def test_report_4x_true_peak_detects_intersample_peak():
    # A 45-deg fs/4 cosine has sample peak 0.7071 (-3.01 dBFS) and 4x true peak ~1.0 (0.00 dBTP).
    sr = 48000
    n = 4800
    i = np.arange(n, dtype=np.float64)
    env = np.minimum(1.0, i / 200.0) * np.minimum(1.0, (n - 1 - i) / 200.0)
    x = np.cos(0.5 * math.pi * i + 0.25 * math.pi) * env
    rep = report(x, sample_rate=sr)
    assert abs(rep.sample_peak_dbfs - (-3.01)) < 0.05
    assert abs(rep.true_peak_dbtp - 0.0) < 0.05


def test_report_short_percussion_hit_uses_active_rms_fallback(tmp_path):
    sr = 48000
    n = round(0.18 * sr)
    t = np.arange(n) / float(sr)
    rng = np.random.default_rng(7)
    hit = np.sin(2 * math.pi * 220.0 * t) * np.exp(-t / 0.025) * np.minimum(1.0, t / 0.002)
    hit += 0.15 * rng.normal(size=n) * np.exp(-t / 0.008) * np.minimum(1.0, t / 0.001)
    hit *= 0.35 / max(np.max(np.abs(hit)), 1e-6)
    sheet = tmp_path / "hit.png"
    rep = report(hit, sample_rate=sr, sheet=sheet, title="Short hit")
    assert rep.loudness_method == "active_rms"
    assert rep.integrated_lufs is None
    assert rep.active_rms_dbfs > -40.0
    assert rep.click_count == 0
    assert rep.passed
    assert _png_size(sheet) == (1440, 900)

    # Multi-burst handclap-like sharp broadband transients must not trigger click false positives.
    n_claps = round(1.6 * sr)
    claps = np.zeros(n_claps, dtype=np.float64)
    for t_hit in (0.05, 0.45, 0.85, 1.25):
        s0 = round(t_hit * sr)
        m = round(0.06 * sr)
        tc = np.arange(m) / float(sr)
        burst = rng.normal(size=m) * np.exp(-tc / 0.003) * (1.0 - np.exp(-tc / 0.0003))
        claps[s0 : s0 + m] += 0.35 * burst / max(float(np.max(np.abs(burst))), 1e-6)
    rep_claps = report(claps, sample_rate=sr)
    assert rep_claps.click_count == 0, f"false clicks on clap bursts: {rep_claps.clicks}"


def test_report_catches_click_and_hard_splice_with_timestamps(tmp_path):
    sr = 48000
    audio = _clean_phrase(sr=sr, dur_s=2.0, freq_hz=330.0, amp=0.25, stereo=False)
    # Inject a sharp single-sample click at 0.650 s and a hard step splice at 1.200 s.
    audio[round(0.650 * sr), 0] += 0.35
    cut_idx = round(1.200 * sr)
    # Make sure the tone is nonzero before hard-cutting it to zero.
    t = np.arange(len(audio)) / float(sr)
    audio[:, 0] += 0.12 * np.cos(2 * math.pi * 200.0 * (t - 1.200)) * (t < 1.200) * np.minimum(1.0, t / 0.02)
    audio[cut_idx:, 0] = 0.0

    sheet = tmp_path / "fault.png"
    rep = report(audio, sample_rate=sr, sheet=sheet, title="Injected click & hard splice")
    assert rep.verdict == "FAIL"
    assert not rep.passed
    assert "click_count" in rep.failed_checks
    assert rep.click_count >= 2
    times = [c["time_s"] for c in rep.clicks]
    assert any(abs(ts - 0.650) < 0.01 for ts in times), f"missed 0.650s click in {times}"
    assert any(abs(ts - 1.200) < 0.01 for ts in times), f"missed 1.200s splice in {times}"
    assert _png_size(sheet) == (1440, 900)


def test_report_catches_clipping_nan_dc_phase_tail_and_gaps(tmp_path):
    sr = 48000
    # 1. Clipping + NaN + DC offset.
    bad = _clean_phrase(sr=sr, dur_s=1.0, amp=1.3, stereo=True) + 0.04
    bad[500, 0] = float("nan")
    bad[501, 1] = float("inf")
    rep_bad = report(bad, sample_rate=sr)
    assert rep_bad.verdict == "FAIL"
    for code in ("non_finite_samples", "clipped_samples", "true_peak_dbtp", "dc_offset"):
        assert code in rep_bad.failed_checks
    assert rep_bad.non_finite_samples == 2
    # Must serialize as valid RFC 8259 JSON without NaN/Inf tokens.
    parsed = json.loads(rep_bad.to_json())
    assert parsed["non_finite_samples"] == 2

    # 2. Inverted-phase stereo + imbalance.
    mono = _clean_phrase(sr=sr, dur_s=1.0, amp=0.2, stereo=False)[:, 0]
    inv = np.column_stack([mono, -mono * 2.0])
    rep_inv = report(inv, sample_rate=sr)
    assert "stereo_correlation" in rep_inv.failed_checks
    assert "stereo_balance" in rep_inv.warned_checks

    # 3. Abruptly truncated steady tail -> tail_truncation WARN.
    t = np.arange(sr) / float(sr)
    trunc = 0.25 * np.minimum(1.0, t / 0.02) * np.sin(2 * math.pi * 440.0 * t)
    rep_trunc = report(trunc, sample_rate=sr)
    assert "tail_truncation" in rep_trunc.warned_checks

    # 4. Dead internal gap -> internal_silences WARN.
    n = 3 * sr
    t3 = np.arange(n) / float(sr)
    gapped = 0.25 * np.sin(2 * math.pi * 440.0 * t3) * np.minimum(1.0, t3 / 0.02) * np.minimum(1.0, (3.0 - t3) / 0.2)
    # Smoothly fade out and back in around a 0.6 s dead gap (0.8..1.4 s).
    gap_env = np.ones(n)
    a, b = round(0.8 * sr), round(1.4 * sr)
    ramp = round(0.03 * sr)
    gap_env[a - ramp : a] = np.linspace(1.0, 0.0, ramp)
    gap_env[a:b] = 0.0
    gap_env[b : b + ramp] = np.linspace(0.0, 1.0, ramp)
    rep_gap = report(gapped * gap_env, sample_rate=sr)
    assert "internal_silences" in rep_gap.warned_checks
    assert rep_gap.internal_silence_count >= 1

    # 5. Loudness target gate.
    clean = _clean_phrase(sr=sr, dur_s=1.5, amp=0.2, stereo=True)
    rep_lufs_fail = report(clean, sample_rate=sr, target_lufs=-10.0, lufs_tol=0.5)
    assert "integrated_lufs" in rep_lufs_fail.failed_checks
    rep_lufs_ok = report(clean, sample_rate=sr, target_lufs=rep_lufs_fail.integrated_lufs, lufs_tol=0.5)
    assert "integrated_lufs" not in rep_lufs_ok.failed_checks

    # 6. Empty audio does not crash.
    sheet_e = tmp_path / "empty.png"
    rep_empty = report(np.zeros((0, 2)), sample_rate=sr, sheet=sheet_e)
    assert rep_empty.verdict == "FAIL"
    assert "non_empty" in rep_empty.failed_checks
    assert _png_size(sheet_e) == (1440, 900)


def test_ab_identical_near_null_gain_offset_and_spectral_diff(tmp_path):
    sr = 48000
    a = _clean_phrase(sr=sr, dur_s=2.0, freq_hz=440.0, amp=0.25, stereo=True)

    # 1. Bit-identical.
    r_same = ab(a, a.copy(), ref_sr=sr, cand_sr=sr, label_a="ref", label_b="copy")
    assert r_same.bit_identical
    assert r_same.equivalent_90db
    assert r_same.raw_null_depth_db == -math.inf
    assert r_same.spectral_rmse_db < 1e-6

    # 2. Equivalent within -90 dB (tiny -100 dB perturbation).
    rng = np.random.default_rng(123)
    rms_a = math.sqrt(float(np.mean(a * a)))
    b_near = a + rng.normal(0.0, rms_a * 1e-5, size=a.shape)
    r_near = ab(a, b_near, ref_sr=sr, cand_sr=sr)
    assert not r_near.bit_identical
    assert r_near.equivalent_90db
    assert r_near.raw_null_depth_db is not None and r_near.raw_null_depth_db < -95.0

    # 3. Pure +6 dB gain offset: raw fails null & 0.5 LU, matched passes null & matches WAVs cleanly!
    b_loud = a * 2.0
    match_dir = tmp_path / "matched"
    sheet = tmp_path / "ab_gain.png"
    jout = tmp_path / "ab_gain.json"
    r_gain = ab(
        a, b_loud, ref_sr=sr, cand_sr=sr,
        label_a="ref", label_b="plus6db",
        match_out=match_dir, sheet=sheet, json_out=jout,
        target_lufs=-18.0, ceiling_dbtp=-1.0,
    )
    assert abs(r_gain.loudness_delta_lu - 6.02) < 0.1
    assert not r_gain.within_0_5_lu
    assert not r_gain.equivalent_90db
    assert r_gain.matched_null_depth_db is not None and r_gain.matched_null_depth_db < -40.0
    assert r_gain.spectral_rmse_db < 0.1
    assert _png_size(sheet) == (1440, 900)
    assert json.loads(jout.read_text())["within_0_5_lu"] is False

    # Verify exported matched WAVs are actually loudness-matched and respect ceiling.
    ma_rep = report(r_gain.matched_paths["a"])
    mb_rep = report(r_gain.matched_paths["b"])
    assert ma_rep.integrated_lufs is not None and mb_rep.integrated_lufs is not None
    assert abs(ma_rep.integrated_lufs - mb_rep.integrated_lufs) < 0.15
    assert ma_rep.true_peak_dbtp <= -0.95
    assert mb_rep.true_peak_dbtp <= -0.95

    # 4. Distinct timbre (440 Hz vs 1760 Hz) shows clear spectral delta.
    b_hi = _clean_phrase(sr=sr, dur_s=2.0, freq_hz=1760.0, amp=0.25, stereo=True)
    r_diff = ab(a, b_hi, ref_sr=sr, cand_sr=sr, label_a="440Hz", label_b="1760Hz")
    assert not r_diff.equivalent_90db
    assert r_diff.octave_delta_db["2kHz"] > 20.0
    assert r_diff.octave_delta_db["500Hz"] < -20.0
    assert r_diff.centroid_delta_hz > 1000.0

    # 5. Short clips (< 0.4 s) use active_rms fallback cleanly.
    s_a = _clean_phrase(sr=sr, dur_s=0.15, freq_hz=440.0, amp=0.25, stereo=False)
    s_b = _clean_phrase(sr=sr, dur_s=0.15, freq_hz=440.0, amp=0.50, stereo=False)
    r_short = ab(s_a, s_b, ref_sr=sr, cand_sr=sr)
    assert r_short.match_mode == "active_rms"
    assert abs(r_short.loudness_delta_lu - 6.02) < 0.15
