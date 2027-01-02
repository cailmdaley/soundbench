"""Oblique end-blown reedless cane flutes: Egyptian nay and folk kawala.

Self-sustained oblique-rim air jet coupled to an open cylindrical cane bore.
Both ends are open (full-period positive return, complete harmonic series);
the player overblows to the octave (2nd register) and twelfth (3rd register)
by shifting jet speed and lip-to-rim transit time.

Distinctive oblique-rim cane acoustics:
- Band-limited rim turbulence injected directly inside the jet-bore feedback
  loop, so the open cane bore itself filters breath eddies and generates the
  hollow sub-octave breath halo when overblowing the 2nd/3rd registers.
- Half-hole shading (automatic on quarter-tone maqam/pitchwheel offsets and
  directly controllable via CC20): partially covering a tone hole increases
  viscous bore damping and lowers the loop cutoff while raising rim-edge
  turbulence, without pulling the note out of tune.
- Pitch-tracked ZDF SVF rim edge-tone resonators at f0 and 2*f0 plus a warm
  oblique lip-air band and fresh-attack rim sigh (clamped to ~30% on slurs),
  adapting oblique-rim edge-tone concepts from Anomaly's `blood-sound` (MIT).
- Open cane-node and vocal-throat formants with a sub-fundamental highpass
  capped low enough to preserve the upper-register mid-band breath halo.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any
import numpy as np
from numba import njit
from scipy.signal import butter, lfilter, sosfilt, sosfilt_zi

from soundbench.scripts.models import maqam
from soundbench.scripts.models.mallorca_winds import _cc_lane, bag_tremor, reed_formant
from soundbench.scripts.models.note_random import wind_noise
from soundbench.scripts.paths import preset_path, read_preset

SR = 48000

REQUIRED_KEYS = {
    "sample_rate", "seed", "output_gain", "compass", "register_breaks",
    "pressure", "pressure_slope", "register_pressure",
    "jet_ratio", "register_jet_ratio", "jet_gain", "jet_offset", "jet_asym", "jet_lowpass",
    "loss_hz", "loss_gain", "bore_bleed",
    "jet_noise", "breath_noise", "chiff_noise", "chiff_ms",
    "edge1_gain", "edge2_gain", "edge1_q", "edge2_q",
    "air_hz", "air_q", "air_pitch_slope",
    "half_hole_auto", "half_hole_damp", "half_hole_lp_drop", "half_hole_air",
    "formant1", "formant2", "lowpass_hz", "highpass_hz",
    "attack_s", "release_s", "slur_s", "tail_seconds",
    "vibrato_cents", "vibrato_hz", "tremor_cents", "pressure_pitch_cents",
    "tuning_cents",
}

OPTIONAL_KEYS = {"gesture"}

NAY_GESTURE_BOUNDS = {
    "attack_curve": (0.3, 4.0),
    "swell_depth": (-0.5, 0.7),
    "swell_peak": (0.1, 0.9),
    "slur_dip": (0.0, 0.6),
    "vibrato_delay_s": (0.0, 2.0),
    "vibrato_ramp_s": (0.02, 2.0),
    "vibrato_cents": (0.0, 50.0),
    "vibrato_hz": (2.5, 9.0),
    "vibrato_breath": (0.0, 0.35),
    "onset_scoop_cents": (-40.0, 40.0),
    "onset_scoop_ms": (5.0, 120.0),
    "release_sag_cents": (0.0, 40.0),
}


def _finite(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float, np.number)) and math.isfinite(float(v))


def load_config(path=None) -> dict[str, Any]:
    """Load and validate a nay or kawala preset table."""
    c = read_preset(path or preset_path("nay"))
    allowed = REQUIRED_KEYS | OPTIONAL_KEYS
    if not (REQUIRED_KEYS <= set(c) <= allowed):
        raise ValueError(
            f"nay preset keys mismatch; missing {sorted(REQUIRED_KEYS - set(c))}, "
            f"extra {sorted(set(c) - allowed)}"
        )
    if c["sample_rate"] != SR:
        raise ValueError("nay renders at 48 kHz")
    if isinstance(c["seed"], bool) or not isinstance(c["seed"], int) or c["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    low, high = c["compass"]
    if (isinstance(low, bool) or isinstance(high, bool)
            or not (isinstance(low, int) and isinstance(high, int) and 36 <= low < high <= 108)):
        raise ValueError("compass must be [low, high] integers within 36..108")
    if len(c["tuning_cents"]) != (high - low + 1) or not all(map(_finite, c["tuning_cents"])):
        raise ValueError("tuning_cents needs one finite entry per note of the compass")
    rb = c["register_breaks"]
    if not (isinstance(rb, list) and len(rb) == 2
            and all(isinstance(x, int) and not isinstance(x, bool) for x in rb)
            and low < rb[0] < rb[1] <= high + 1):
        raise ValueError("register_breaks must be two ordered MIDI integers inside compass")
    for k in ("register_pressure", "register_jet_ratio"):
        v = c[k]
        if not (isinstance(v, list) and len(v) == 3 and all(_finite(x) and x > 0 for x in v)):
            raise ValueError(f"{k} must be 3 positive numbers for registers 1..3")
    if not (isinstance(c["pressure"], list) and len(c["pressure"]) == 2
            and all(_finite(x) and x > 0 for x in c["pressure"]) and c["pressure"][1] >= c["pressure"][0]):
        raise ValueError("pressure must be [pp, ff] positive numbers with ff >= pp")
    for fk in ("formant1", "formant2"):
        v = c[fk]
        if not (isinstance(v, list) and len(v) == 3 and all(map(_finite, v))
                and 80.0 <= v[0] <= 12000.0 and abs(v[1]) <= 24.0 and 0.25 <= v[2] <= 10.0):
            raise ValueError(f"{fk} must be [hz, db, q]")
    if not (0.5 <= c["loss_gain"] < 0.995 and 300.0 <= c["loss_hz"] <= 18000.0):
        raise ValueError("loss_gain must be in [0.5, 0.995) and loss_hz in [300, 18000]")
    if not (0.0 <= c["bore_bleed"] <= 0.5):
        raise ValueError("bore_bleed must be in [0, 0.5]")
    if not (0.0 <= c["half_hole_auto"] <= 1.0 and 0.0 <= c["half_hole_damp"] <= 0.35
            and 0.0 <= c["half_hole_lp_drop"] <= 0.6 and 0.0 <= c["half_hole_air"] <= 3.0):
        raise ValueError("half_hole parameters out of physical range")
    if not (0.0 < c["output_gain"] <= 20.0 and 20.0 <= c["highpass_hz"] <= 400.0
            and 1500.0 <= c["lowpass_hz"] <= 20000.0):
        raise ValueError("invalid gain or filter cutoff")
    for pk in ("jet_ratio", "jet_gain", "jet_lowpass", "edge1_q", "edge2_q", "air_hz", "air_q",
               "attack_s", "release_s", "slur_s", "tail_seconds", "chiff_ms", "vibrato_hz"):
        if not (_finite(c[pk]) and float(c[pk]) > 0.0):
            raise ValueError(f"{pk} must be finite and positive")
    for nk in ("jet_noise", "breath_noise", "chiff_noise", "edge1_gain", "edge2_gain",
               "vibrato_cents", "tremor_cents"):
        if not (_finite(c[nk]) and float(c[nk]) >= 0.0):
            raise ValueError(f"{nk} must be finite and nonnegative")
    for fk in ("pressure_slope", "jet_offset", "jet_asym", "air_pitch_slope", "pressure_pitch_cents"):
        if not _finite(c[fk]):
            raise ValueError(f"{fk} must be finite")
    if "gesture" in c:
        g = c["gesture"]
        if not isinstance(g, dict):
            raise ValueError("gesture must be a table")
        extra = set(g) - set(NAY_GESTURE_BOUNDS)
        if extra:
            raise ValueError(f"unknown nay gesture keys: {sorted(extra)}")
        for k, v in g.items():
            lo, hi = NAY_GESTURE_BOUNDS[k]
            if not _finite(v) or not lo <= float(v) <= hi:
                raise ValueError(f"gesture.{k} must be finite in [{lo}, {hi}]")
    return c


def fingering(pitch: int, c: Mapping[str, Any]) -> tuple[int, float]:
    """Return `(mode, bore_pitch)` for a nay/kawala note across registers 1..3.

    Mode 1 (dem/qarar): fundamental open-open cylindrical bore.
    Mode 2 (neva/nawa): overblown octave on the bore (`bore_hz = note_hz / 2`).
    Mode 3 (tiz/jawab): overblown twelfth (`bore_hz = note_hz / 3`).
    """
    r2, r3 = c["register_breaks"]
    k = 1 if pitch < r2 else (2 if pitch < r3 else 3)
    return k, float(pitch) - 12.0 * math.log2(k)


def _calibration_cents(pitch: float | np.ndarray, c: Mapping[str, Any]) -> float | np.ndarray:
    """Interpolate preset per-semitone bore calibration cents at continuous MIDI pitch."""
    low, high = c["compass"]
    table = np.asarray(c["tuning_cents"], dtype=np.float64)
    grid = np.arange(low, high + 1, dtype=np.float64)
    return np.interp(pitch, grid, table)


def frequency(pitch: int | float, c: Mapping[str, Any], tuning: maqam.MaqamTuning | None = None) -> float:
    """Calibrated sounding frequency (Hz) including preset tuning table and maqam offset."""
    sounding = maqam.note_pitch(pitch, tuning)
    cal = float(_calibration_cents(sounding, c))
    return 440.0 * (2.0 ** ((sounding - 69.0 + cal / 100.0) / 12.0))


def glide(lane: np.ndarray, seconds: float, sr: int) -> np.ndarray:
    """One-pole control glide preserving initial state."""
    if seconds <= 0.0 or len(lane) == 0:
        return lane.copy()
    alpha = 1.0 - math.exp(-1.0 / (seconds * sr))
    return lfilter([alpha], [1.0, alpha - 1.0], lane, zi=[lane[0] * (1.0 - alpha)])[0]


def _one_pole_phase_delay(pole: np.ndarray, hz: np.ndarray, sr: float) -> np.ndarray:
    """Exact phase delay (samples) of H(z) = (1 - g) / (1 - g * z^-1) at frequency hz."""
    w = 2.0 * np.pi * hz / sr
    return np.arctan2(pole * np.sin(w), 1.0 - pole * np.cos(w)) / np.maximum(w, 1e-9)


def _dc_phase_delay(pole: float, hz: np.ndarray, sr: float) -> np.ndarray:
    """Exact phase delay (samples) of H(z) = (1 - z^-1) / (1 - p * z^-1)."""
    w = 2.0 * np.pi * hz / sr
    z = np.exp(-1j * w)
    return -np.angle((1.0 - z) / (1.0 - pole * z)) / np.maximum(w, 1e-9)


def _quarter_tone_shading(micro_cents: np.ndarray, auto_scale: float) -> np.ndarray:
    """Smooth [0, 1] half-hole shading depth peaking at quarter-tone offsets (+/-50c)."""
    if auto_scale <= 0.0:
        return np.zeros_like(micro_cents, dtype=np.float64)
    rem = np.abs(micro_cents) % 100.0
    frac = np.minimum(rem, 100.0 - rem) / 50.0  # 0 at 0/100c, 1 at 50c
    active = np.clip((frac - 0.24) / 0.76, 0.0, 1.0)
    return auto_scale * np.sin(0.5 * np.pi * active)


def _normalize_bends(bends: Any) -> tuple[dict[int, list[tuple[float, float]]], bool]:
    """Normalize pitch-wheel input into `({ch: [(t_s, cents), ...]}, channel_scoped)`."""
    if not bends:
        return {}, False
    if isinstance(bends, Mapping):
        return {int(ch): sorted(((float(t), float(v)) for t, v in evs), key=lambda x: x[0]) for ch, evs in bends.items()}, True
    has_channel = any("channel" in ev for ev in bends)
    by_ch: dict[int, list[tuple[float, float]]] = {}
    for ev in bends:
        ch = int(ev.get("channel", 0))
        by_ch.setdefault(ch, []).append((float(ev["time"]), float(ev["cents"])))
    return {ch: sorted(evs, key=lambda x: x[0]) for ch, evs in by_ch.items()}, has_channel


def plan(
    rows: list[dict[str, Any]],
    seconds: float,
    c: Mapping[str, Any],
    controls: Sequence[dict[str, Any]] = (),
    track_id: int = 0,
    bends: Any = (),
    tuning: maqam.MaqamTuning | None = None,
) -> dict[str, np.ndarray]:
    """Build sample-rate control lanes for one monophonic nay/kawala stem.

    `bends` carries persistent per-channel pitch-wheel events (either `{ch: [(t, cents), ...]}`
    from `maqam.read_pitchwheels` or a flat sequence of `{time, cents}` dicts).
    Controls: CC1 vibrato, CC2 breath pressure (96 nominal), CC11 expression (127),
    CC20 half-hole shading (0..127 -> 0..1), CC68 legato slur (>=64), CC74 brightness (64).
    """
    sr = int(c["sample_rate"])
    n = round(seconds * sr)
    if not math.isfinite(seconds) or n <= 0:
        raise ValueError("nay render duration must be finite and positive")
    rows = sorted(rows, key=lambda r: r["time"])
    low, high = c["compass"]
    for r in rows:
        if not (0.0 <= r["time"] < r["off"] <= seconds and low <= r["pitch"] <= high and 1 <= r["velocity"] <= 127):
            raise ValueError(f"invalid nay note {r}; compass is MIDI {low}..{high}")
    if any(a["time"] == b["time"] for a, b in zip(rows, rows[1:])):
        raise ValueError("the nay is monophonic; simultaneous notes are not allowed")

    bends_by_ch, channel_scoped = _normalize_bends(bends)
    first_pitch = rows[0]["pitch"] if rows else low
    if rows:
        first_ch = int(rows[0].get("channel", 0))
        first_ch_bends = bends_by_ch.get(first_ch, ()) if channel_scoped else bends_by_ch.get(0, ())
        first_init_p = maqam.pitch_curve_for_note(
            first_pitch, rows[0]["time"], rows[0]["off"], first_ch_bends, tuning
        )[0][1]
        first_hz = 440.0 * (2.0 ** ((first_init_p - 69.0 + float(_calibration_cents(first_init_p, c)) / 100.0) / 12.0))
    else:
        first_hz = frequency(first_pitch, c, tuning)
    first_mode, _ = fingering(first_pitch, c)
    note_hz = np.full(n, first_hz, dtype=np.float64)
    bore_hz = np.full(n, first_hz / first_mode, dtype=np.float64)
    mode_lane = np.full(n, float(first_mode), dtype=np.float64)
    jet_ratio_lane = np.full(n, float(c["jet_ratio"] * c["register_jet_ratio"][first_mode - 1]), dtype=np.float64)
    breath = np.zeros(n, dtype=np.float64)
    chiff = np.zeros(n, dtype=np.float64)
    micro_cents_lane = np.zeros(n, dtype=np.float64)
    gesture_cents = np.zeros(n, dtype=np.float64)
    fresh_onsets: list[int] = []

    slur_cc = _cc_lane(controls, 68, n, sr, 0)
    gesture = c.get("gesture") or {}
    has_g = bool(gesture)
    g_atk_curve = float(gesture.get("attack_curve", 1.0))
    g_swell = float(gesture.get("swell_depth", 0.0))
    g_peak = float(np.clip(gesture.get("swell_peak", 0.45), 0.1, 0.9))
    g_slur_dip = float(gesture.get("slur_dip", 0.0))
    g_vib_delay = float(gesture.get("vibrato_delay_s", 0.28))
    g_vib_ramp = max(float(gesture.get("vibrato_ramp_s", 0.25)), 0.02)
    g_vib_cents = float(gesture.get("vibrato_cents", 0.0))
    g_vib_hz = float(gesture.get("vibrato_hz", c["vibrato_hz"]))
    g_vib_breath = float(gesture.get("vibrato_breath", 0.0))
    g_scoop = float(gesture.get("onset_scoop_cents", 0.0))
    g_scoop_s = max(float(gesture.get("onset_scoop_ms", 35.0)) * 1e-3, 0.005)
    g_rel_sag = float(gesture.get("release_sag_cents", 0.0))
    chiff_tau = max(float(c["chiff_ms"]) * 1e-3, 0.005)

    reg_p = c["register_pressure"]
    reg_jr = c["register_jet_ratio"]
    p0, p1 = float(c["pressure"][0]), float(c["pressure"][1])

    for k, r in enumerate(rows):
        a = round(r["time"] * sr)
        b = round(r["off"] * sr)
        nxt = round(rows[k + 1]["time"] * sr) if k + 1 < len(rows) else n
        ch = int(r.get("channel", 0))
        ch_bends = bends_by_ch.get(ch, ()) if channel_scoped else bends_by_ch.get(0, ())
        curve = maqam.pitch_curve_for_note(r["pitch"], r["time"], r["off"], ch_bends, tuning)

        prev = rows[k - 1] if k else None
        nxt_row = rows[k + 1] if k + 1 < len(rows) else None
        legato = prev is not None and (
            prev["off"] > r["time"] or (slur_cc[min(a, n - 1)] >= 64 and r["time"] - prev["off"] <= c["slur_s"])
        )
        slur_out = nxt_row is not None and (
            r["off"] > nxt_row["time"] or (slur_cc[min(nxt, n - 1)] >= 64 and nxt_row["time"] - r["off"] <= c["slur_s"])
        )
        span_end = min(n, nxt)
        end = span_end if slur_out else min(span_end, b + round(c["release_s"] * sr))
        span_t = np.arange(span_end - a, dtype=np.float64) / sr
        age = span_t[:end - a]

        # Sounding MIDI pitch curve with 8 ms smooth head-tilt mid-note glides and held release pitch.
        pitch_span = maqam.sample_pitch_curve(curve, span_t, smooth_ms=8.0)
        cal_span = _calibration_cents(pitch_span, c)
        hz_span = 440.0 * (2.0 ** ((pitch_span - 69.0 + cal_span / 100.0) / 12.0))
        m, _ = fingering(r["pitch"], c)

        note_hz[a:span_end] = hz_span
        bore_hz[a:span_end] = hz_span / m
        mode_lane[a:span_end] = float(m)
        jet_ratio_lane[a:span_end] = float(c["jet_ratio"]) * float(reg_jr[m - 1])
        micro_cents_lane[a:span_end] = (pitch_span - float(r["pitch"])) * 100.0

        f_nom = float(hz_span[0])
        level = p0 * ((p1 / p0) ** (r["velocity"] / 127.0))
        level *= ((f_nom / 440.0) ** float(c["pressure_slope"])) * float(reg_p[m - 1])

        if legato:
            start_b = breath[a - 1] if a > 0 else 0.0
            env = level + (start_b - level) * np.exp(-age / max(float(c["slur_s"]), 0.005))
            if has_g and g_slur_dip > 0.0:
                env = env * (1.0 - g_slur_dip * np.exp(-((age / 0.018) ** 2)))
            # Slurred finger change emits ~30% finger-change puff rather than full rim sigh.
            chiff[a:end] = 0.30 * np.exp(-age / (0.65 * chiff_tau))
        else:
            if a > 0:
                fresh_onsets.append(a)
            atk = 1.0 - np.exp(-age / max(float(c["attack_s"]), 0.003))
            if has_g and g_atk_curve != 1.0:
                atk = np.power(np.maximum(atk, 0.0), g_atk_curve)
            env = level * atk
            chiff[a:end] = np.exp(-age / chiff_tau)
            if has_g and g_scoop != 0.0:
                gesture_cents[a:end] += g_scoop * np.exp(-age / g_scoop_s)

        if has_g:
            dur = max(r["off"] - r["time"], 1e-3)
            u = np.clip(age / dur, 0.0, 1.0)
            u_warp = np.where(u <= g_peak, 0.5 * u / g_peak, 0.5 + 0.5 * (u - g_peak) / (1.0 - g_peak))
            dur_gate = float(np.clip((dur - 0.18) / 0.35, 0.0, 1.0))
            if g_swell != 0.0 and dur_gate > 0.0:
                env = env * (1.0 + dur_gate * g_swell * (np.sin(np.pi * u_warp) - 0.5))
            in_rel = (np.arange(a, end) >= b).astype(np.float64) if not slur_out else np.zeros(end - a)
            if g_vib_cents > 0.0 or g_vib_breath > 0.0:
                v_env = np.clip((age - g_vib_delay) / g_vib_ramp, 0.0, 1.0) * (1.0 - in_rel)
                v_wave = v_env * np.sin(2.0 * np.pi * g_vib_hz * np.maximum(0.0, age - g_vib_delay))
                gesture_cents[a:end] += g_vib_cents * v_wave
                if g_vib_breath != 0.0:
                    env = env * (1.0 + g_vib_breath * v_wave)
            if g_rel_sag > 0.0 and not slur_out:
                fall_g = np.maximum(0.0, (np.arange(a, end) - b) / sr)
                gesture_cents[a:end] -= g_rel_sag * in_rel * np.clip(fall_g / max(float(c["release_s"]), 1e-3), 0.0, 1.0)

        if not slur_out:
            fall = np.maximum(0.0, (np.arange(a, end) - b) / sr)
            env = env * np.where(fall > 0.0, np.exp(-fall / (max(float(c["release_s"]), 0.01) / 4.0)), 1.0)
        breath[a:end] = env

    pressure_cc = _cc_lane(controls, 2, n, sr, 96) / 96.0
    vib_cc = _cc_lane(controls, 1, n, sr, 0) / 127.0
    t = np.arange(n, dtype=np.float64) / sr
    vib_wave = np.sin(2.0 * np.pi * float(c["vibrato_hz"]) * t)
    vib_cents = float(c["vibrato_cents"]) * vib_cc * vib_wave + gesture_cents
    tremor = float(c["tremor_cents"]) * bag_tremor(n, sr, c["seed"], track_id) if c["tremor_cents"] else 0.0

    alpha_p = 1.0 - math.exp(-1.0 / (0.002 * sr))
    breath_sm = lfilter([alpha_p], [1.0, alpha_p - 1.0], breath * pressure_cc)
    cc2_pull = float(c["pressure_pitch_cents"]) * (pressure_cc - 1.0)
    cents = vib_cents + tremor + cc2_pull

    # Half-hole shading: automatic on quarter-tone maqam/pitchwheel offsets + manual CC20 override.
    auto_shade = _quarter_tone_shading(micro_cents_lane, float(c["half_hole_auto"]))
    cc20 = _cc_lane(controls, 20, n, sr, 0) / 127.0
    shading = glide(np.clip(np.maximum(auto_shade, cc20), 0.0, 1.0), 0.006, sr)

    bright_cc = glide((_cc_lane(controls, 74, n, sr, 64) - 64.0) / 64.0, 0.01, sr)

    level = _cc_lane(controls, 11, n, sr, 127) / 127.0
    if any(e["control"] == 11 for e in controls):
        sos = butter(1, 12, fs=sr, output="sos")
        level, _ = sosfilt(sos, level, zi=sosfilt_zi(sos) * level[0])

    return dict(
        note_hz=note_hz,
        bore_hz=bore_hz,
        mode=mode_lane,
        jet_ratio=jet_ratio_lane,
        breath=breath_sm,
        chiff=chiff,
        cents=cents,
        vib_cents=vib_cents,
        shading=shading,
        bright=bright_cc,
        level=level,
        fresh_onsets=np.asarray(sorted(set(fresh_onsets)), dtype=np.int64),
    )


@njit(cache=True)
def _nay_core(
    delay: np.ndarray,
    jet_delay: np.ndarray,
    jet_smooth: np.ndarray,
    speed: np.ndarray,
    jet_turb: np.ndarray,
    air_white: np.ndarray,
    loss_pole: np.ndarray,
    loss_gain: np.ndarray,
    edge_hz: np.ndarray,
    edge_scale: np.ndarray,
    sr: float,
    jet_gain: float,
    jet_offset: float,
    jet_asym: float,
    bore_bleed: float,
    edge1_gain: float,
    edge2_gain: float,
    edge1_q: float,
    edge2_q: float,
) -> np.ndarray:
    """Self-sustained oblique-rim cane flute waveguide + pitch-tracked rim edge-tone SVFs.

    Exact sample-for-sample Numba twin of `nay_fit.nay_scan_jax`.
    """
    size = 2048
    mask = size - 1
    bore = np.zeros(size)
    jet = np.zeros(size)
    n = len(delay)
    out = np.zeros(n)

    ly1 = 0.0
    dcx = 0.0
    dcy = 0.0
    deflect = 0.0
    ic1_1 = 0.0
    ic2_1 = 0.0
    ic1_2 = 0.0
    ic2_2 = 0.0
    k1 = 1.0 / edge1_q
    k2 = 1.0 / edge2_q
    bias = math.tanh(jet_offset)
    max_fc = 0.42 * sr
    inv_sr = 1.0 / sr

    for i in range(n):
        pos = i & mask
        d_i = delay[i]
        d_int = int(math.floor(d_i))
        frac = d_i - d_int
        idx1 = (pos - d_int) & mask
        idx0 = (idx1 - 1) & mask
        arriving = bore[idx0] * frac + bore[idx1] * (1.0 - frac)

        g_i = loss_pole[i]
        lg_i = loss_gain[i]
        r = lg_i * (1.0 - g_i) * arriving + g_i * ly1
        ly1 = r

        bore_out = arriving - (1.0 - bore_bleed) * r

        dcy = r - dcx + 0.995 * dcy
        dcx = r
        incoming = dcy

        u = speed[i] if speed[i] > 1e-6 else 1e-6
        deflect += jet_smooth[i] * (jet_gain * incoming / math.sqrt(u) + jet_turb[i] - deflect)
        jet[pos] = deflect

        jd_i = jet_delay[i]
        jd_int = int(math.floor(jd_i))
        jfrac = jd_i - jd_int
        jidx1 = (pos - jd_int) & mask
        jidx0 = (jidx1 - 1) & mask
        eta = jet[jidx0] * jfrac + jet[jidx1] * (1.0 - jfrac)

        t_eta = math.tanh(eta)
        jet_flow = (math.tanh(eta + jet_offset) - bias) + jet_asym * (t_eta * t_eta)
        bore[pos] = incoming - u * jet_flow

        fc1 = edge_hz[i]
        if fc1 > max_fc:
            fc1 = max_fc
        elif fc1 < 60.0:
            fc1 = 60.0
        g1 = math.tan(math.pi * fc1 * inv_sr)
        a1_1 = 1.0 / (1.0 + g1 * (g1 + k1))
        a2_1 = g1 * a1_1
        a3_1 = g1 * a2_1
        wn = air_white[i]
        v3_1 = wn - ic2_1
        v1_1 = a1_1 * ic1_1 + a2_1 * v3_1
        v2_1 = ic2_1 + a2_1 * ic1_1 + a3_1 * v3_1
        ic1_1 = 2.0 * v1_1 - ic1_1
        ic2_1 = 2.0 * v2_1 - ic2_1
        bp1 = k1 * v1_1

        fc2 = 2.0 * fc1
        if fc2 > max_fc:
            fc2 = max_fc
        g2 = math.tan(math.pi * fc2 * inv_sr)
        a1_2 = 1.0 / (1.0 + g2 * (g2 + k2))
        a2_2 = g2 * a1_2
        a3_2 = g2 * a2_2
        v3_2 = wn - ic2_2
        v1_2 = a1_2 * ic1_2 + a2_2 * v3_2
        v2_2 = ic2_2 + a2_2 * ic1_2 + a3_2 * v3_2
        ic1_2 = 2.0 * v1_2 - ic1_2
        ic2_2 = 2.0 * v2_2 - ic2_2
        bp2 = k2 * v1_2

        out[i] = bore_out + edge_scale[i] * (edge1_gain * bp1 + edge2_gain * bp2)
    return out


def _bandpass_biquad(hz: float, q: float, sr: float) -> tuple[np.ndarray, np.ndarray]:
    """Constant-0-dB-peak-gain bandpass biquad for warm oblique lip-air shaping."""
    w = 2.0 * math.pi * hz / sr
    alpha = math.sin(w) / (2.0 * q)
    a0 = 1.0 + alpha
    b = np.array([alpha / a0, 0.0, -alpha / a0], dtype=np.float64)
    a = np.array([1.0, -2.0 * math.cos(w) / a0, (1.0 - alpha) / a0], dtype=np.float64)
    return b, a


def _glide_across_slurs(lane: np.ndarray, fresh_onsets: np.ndarray, seconds: float, sr: int) -> np.ndarray:
    """Glide smoothly across slurs and bends, snapping cleanly at fresh tongued note onsets."""
    if len(fresh_onsets) == 0:
        return glide(lane, seconds, sr)
    parts = np.split(lane, fresh_onsets)
    return np.concatenate([glide(part, seconds, sr) if len(part) else part for part in parts])


def render(
    rows: list[dict[str, Any]],
    seconds: float,
    c: Mapping[str, Any],
    controls: Sequence[dict[str, Any]] = (),
    track_id: int = 0,
    bends: Any = (),
    tuning: maqam.MaqamTuning | None = None,
) -> np.ndarray:
    """Render finite mono 48 kHz audio for one monophonic nay or kawala part."""
    sr = int(c["sample_rate"])
    p = plan(rows, seconds, c, controls=controls, track_id=track_id, bends=bends, tuning=tuning)
    n = len(p["breath"])
    bend_ratio = 2.0 ** (p["cents"] / 1200.0)
    fresh = p["fresh_onsets"]

    note_hz = _glide_across_slurs(p["note_hz"] * bend_ratio, fresh, 0.005, sr)
    bore_hz = _glide_across_slurs(p["bore_hz"] * bend_ratio, fresh, 0.005, sr)
    jet_ratio = _glide_across_slurs(p["jet_ratio"], fresh, 0.005, sr)
    shading = p["shading"]
    bright = p["bright"]

    loss_hz_eff = np.clip(
        float(c["loss_hz"]) * (1.0 - float(c["half_hole_lp_drop"]) * shading),
        250.0, 20000.0,
    )
    loss_pole = np.exp(-2.0 * np.pi * loss_hz_eff / sr)
    loss_gain = np.clip(float(c["loss_gain"]) * (1.0 - float(c["half_hole_damp"]) * shading), 0.50, 0.992)

    pd_loss = _one_pole_phase_delay(loss_pole, note_hz, float(sr))
    pd_dc = _dc_phase_delay(0.995, note_hz, float(sr))
    delay = np.clip(sr / bore_hz - pd_loss - pd_dc, 4.0, 2040.0)

    speed = np.sqrt(np.maximum(p["breath"] * (1.0 + p["vib_cents"] / 360.0), 0.0))
    jet_delay = np.clip(jet_ratio * sr / note_hz, 2.0, 2040.0)
    jet_smooth = 1.0 - np.exp(-2.0 * np.pi * float(c["jet_lowpass"]) * note_hz / sr)

    # Band-limited rim turbulence coupled directly into the jet-bore waveguide loop.
    raw_jt = wind_noise(rows, n, sr, c["seed"], track_id, 1, normal=True)
    jt_sos = butter(2, [280.0, 7200.0], btype="bandpass", fs=sr, output="sos")
    shaped_jt = sosfilt(jt_sos, raw_jt) / 0.538
    air_reg = np.clip((440.0 / note_hz) ** float(c["air_pitch_slope"]), 0.35, 2.5)
    hh_air = 1.0 + float(c["half_hole_air"]) * shading
    turb_gate = np.minimum(speed / 0.05, 1.0)
    jet_turb = float(c["jet_noise"]) * shaped_jt * turb_gate * hh_air * (1.0 + 1.8 * p["chiff"])

    air_white = wind_noise(rows, n, sr, c["seed"], track_id, 8171, normal=True)
    edge_scale = speed * air_reg * hh_air * (1.0 + float(c["chiff_noise"]) * 12.0 * p["chiff"])

    audio = _nay_core(
        delay, jet_delay, jet_smooth, speed, jet_turb, air_white,
        loss_pole, loss_gain, note_hz, edge_scale,
        float(sr),
        float(c["jet_gain"]), float(c["jet_offset"]), float(c["jet_asym"]), float(c["bore_bleed"]),
        float(c["edge1_gain"]), float(c["edge2_gain"]), float(c["edge1_q"]), float(c["edge2_q"]),
    )

    # Escaping warm oblique lip-air stream (shaped bandpass, non-hissy).
    air_stream = wind_noise(rows, n, sr, c["seed"], track_id, 8293, normal=True)
    ab, aa = _bandpass_biquad(float(c["air_hz"]), float(c["air_q"]), float(sr))
    lip_air = lfilter(ab, aa, air_stream)
    air_norm = math.sqrt(max(math.pi * float(c["air_hz"]) / (sr * float(c["air_q"])), 1e-4))
    lip_air = lip_air / air_norm
    audio = audio + lip_air * speed * air_reg * hh_air * (
        float(c["breath_noise"]) + float(c["chiff_noise"]) * p["chiff"]
    )

    hp_hz = min(float(c["highpass_hz"]), 240.0)
    audio = sosfilt(butter(2, hp_hz, btype="highpass", fs=sr, output="sos"), audio)
    for fk in ("formant1", "formant2"):
        hz, db, q = c[fk]
        if abs(float(db)) > 1e-4:
            audio = lfilter(*reed_formant(float(hz), float(db), sr, float(q)), audio)
    audio = sosfilt(butter(3, float(c["lowpass_hz"]), btype="lowpass", fs=sr, output="sos"), audio)
    if np.any(bright != 0.0):
        low_band = sosfilt(butter(1, 1000.0, btype="lowpass", fs=sr, output="sos"), audio)
        audio = low_band + (audio - low_band) * np.power(10.0, (9.0 * bright) / 20.0)
    audio = audio * float(c["output_gain"]) * p["level"]

    if not np.isfinite(audio).all():
        raise ValueError("unstable nay render")
    return audio
