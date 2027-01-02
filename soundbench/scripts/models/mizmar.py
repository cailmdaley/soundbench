"""Egyptian mizmar (conical double-reed shawm) and arghul (dual cylindrical cane single-reed).

Self-sustained implicit Bernoulli beating-reed waveguide coupled to either:
- a conical wooden bore (`bore_type = "conical"`, full-period in-phase return,
  complete harmonic series, flared-bell high-pass radiation, 3-band nasal
  double-reed formant cluster) for the Sa'idi `mizmar`, or
- a pair of cylindrical cane bores (`bore_type = "cylindrical"`, half-period
  inverted return, odd-harmonic-weighted buzzing timbre) for the Egyptian
  `arghul`: one fingered melody pipe plus a continuous low drone pipe sharing
  circular-breathing pressure and subtle mouth-cavity acoustic coupling.

Circular-breathing non-periodic `1:phi` modulation and asymmetric reed-valve
coloration draw conceptually on Anomaly's `blood-sound` (MIT) without copying
code. Supports standard MIDI pitchwheel (+/-200 cents default, persistent per
channel) and Arabic maqam / Nubian pentatonic tuning tables (`maqam.py`).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import re
from typing import Any

import numpy as np
from numba import njit
from scipy.signal import butter, lfilter, sosfilt, sosfilt_zi

from soundbench.scripts.models import maqam
from soundbench.scripts.models.mallorca_winds import _cc_lane, bag_tremor, reed_formant
from soundbench.scripts.models.note_random import wind_noise
from soundbench.scripts.paths import preset_path, read_preset

SR = 48000
DEFAULT_BEND_RANGE = maqam.DEFAULT_BEND_RANGE
PHI = 0.5 * (1.0 + math.sqrt(5.0))
_NOTE_OCT_RE = re.compile(r"^([a-g])([#b]?)(-?\d+)$")

REQUIRED_KEYS = frozenset({
    "sample_rate", "seed", "output_gain", "compass", "bore_type",
    "pressure", "pressure_slope", "embouchure",
    "zeta", "loss_pole", "refl_gain", "radiation", "rad_smooth_hz", "reed_asym",
    "bell_hp_hz", "bell_hp_order", "formants", "lowpass_hz",
    "noise", "reed_turbulence", "breath_noise",
    "attack_s", "release_s", "slur_s", "finger_s", "tail_seconds",
    "circular_breathing", "circular_gap_s", "scoop_cents", "scoop_s",
    "vibrato_cents", "vibrato_hz", "vibrato_breath",
    "wobble_cents", "tremor_cents", "pressure_pitch_cents",
    "bore_correction", "tuning_cents",
    "drone_gain", "drone_midi", "drone_zeta", "drone_loss_pole",
    "drone_refl_gain", "drone_radiation", "drone_reed_asym",
    "drone_bell_hp_hz", "drone_formants", "drone_lowpass_hz",
    "drone_coupling", "drone_beating_hz", "drone_bore_correction",
})

OPTIONAL_KEYS = frozenset({
    "maqam", "tonic", "nuance", "bend_range", "repeat_cut_ms",
})


def _is_finite_num(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float, np.number)) and math.isfinite(float(v))


def parse_midi_or_note(value: Any, *, tonic_pc: int = 2) -> int:
    """Parse drone pitch as integer MIDI 36..72, note name ('D3', 'Eb3'), or 'tonic'."""
    if isinstance(value, bool):
        raise ValueError("drone_midi must be MIDI 36..72, note name like 'D3', or 'tonic'")
    if isinstance(value, (int, np.integer)):
        m = int(value)
        if not 36 <= m <= 72:
            raise ValueError(f"drone_midi must be within 36..72, got {m}")
        return m
    if isinstance(value, str):
        s = value.strip().lower().replace("♯", "#").replace("♭", "b")
        if s == "tonic":
            return 48 + (int(tonic_pc) % 12)
        if re.fullmatch(r"\d+", s):
            m = int(s)
            if 36 <= m <= 72:
                return m
        match = _NOTE_OCT_RE.match(s)
        if match:
            letter, acc, oct_s = match.groups()
            m = (int(oct_s) + 1) * 12 + maqam.parse_tonic(letter + acc)
            if 36 <= m <= 72:
                return m
        try:
            return 48 + maqam.parse_tonic(s)
        except ValueError:
            pass
    raise ValueError(f"invalid drone_midi {value!r}; expected MIDI 36..72, note name like 'D3', or 'tonic'")


def _validate_formants(formants: Any, label: str) -> None:
    if not isinstance(formants, list) or not 1 <= len(formants) <= 6:
        raise ValueError(f"{label} must be a list of 1..6 [hz, db, q] triples")
    for row in formants:
        if (not isinstance(row, list) or len(row) != 3 or not all(_is_finite_num(x) for x in row)
                or not 80.0 <= float(row[0]) <= 14000.0
                or not -24.0 <= float(row[1]) <= 24.0
                or not 0.3 <= float(row[2]) <= 12.0):
            raise ValueError(f"invalid formant triple in {label}: {row!r}")


def validate_config(c: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and return a copy of a mizmar/arghul preset dictionary."""
    if not isinstance(c, Mapping):
        raise ValueError("mizmar config must be a mapping")
    cfg = dict(c)
    missing = REQUIRED_KEYS - set(cfg)
    extra = set(cfg) - (REQUIRED_KEYS | OPTIONAL_KEYS)
    if missing or extra:
        raise ValueError(f"mizmar config key mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    if cfg["sample_rate"] != SR or isinstance(cfg["seed"], bool) or not isinstance(cfg["seed"], int) or cfg["seed"] < 0:
        raise ValueError("mizmar requires 48 kHz and nonnegative integer seed")
    if cfg["bore_type"] not in ("conical", "cylindrical"):
        raise ValueError(f"bore_type must be 'conical' or 'cylindrical', got {cfg['bore_type']!r}")
    if (not isinstance(cfg["compass"], list) or len(cfg["compass"]) != 2
            or any(isinstance(p, bool) or not isinstance(p, int) for p in cfg["compass"])
            or not 36 <= cfg["compass"][0] < cfg["compass"][1] <= 96):
        raise ValueError(f"invalid compass: {cfg['compass']!r}")
    if (not isinstance(cfg["pressure"], list) or len(cfg["pressure"]) != 2
            or not all(_is_finite_num(v) for v in cfg["pressure"])
            or not 0.25 <= cfg["pressure"][0] <= cfg["pressure"][1] <= 2.0):
        raise ValueError(f"invalid pressure pair: {cfg['pressure']!r}")
    for key in ("bore_correction", "drone_bore_correction"):
        v = cfg[key]
        if not isinstance(v, list) or len(v) not in (2, 3) or not all(_is_finite_num(x) for x in v):
            raise ValueError(f"{key} must be [intercept_cents, cents_per_hz[, cents_per_khz2]]")
    if (not isinstance(cfg["tuning_cents"], list) or len(cfg["tuning_cents"]) != 12
            or not all(_is_finite_num(x) and abs(float(x)) <= 200.0 for x in cfg["tuning_cents"])):
        raise ValueError("tuning_cents must be a 12-element list within +/-200c")
    _validate_formants(cfg["formants"], "formants")
    _validate_formants(cfg["drone_formants"], "drone_formants")
    if not isinstance(cfg["circular_breathing"], bool):
        raise ValueError("circular_breathing must be a boolean")
    if cfg["bell_hp_order"] not in (1, 2):
        raise ValueError("bell_hp_order must be 1 or 2")
    if not (_is_finite_num(cfg["output_gain"]) and 0.0 < float(cfg["output_gain"]) <= 10.0):
        raise ValueError("output_gain must be finite in (0, 10]")
    for zk in ("zeta", "drone_zeta"):
        if not (_is_finite_num(cfg[zk]) and 0.10 <= float(cfg[zk]) <= 0.95):
            raise ValueError(f"{zk} must be in [0.10, 0.95]")
    for pk in ("loss_pole", "drone_loss_pole"):
        if not (_is_finite_num(cfg[pk]) and 0.0 <= float(cfg[pk]) < 0.96):
            raise ValueError(f"{pk} must be in [0, 0.96)")
    for rk in ("refl_gain", "drone_refl_gain"):
        if not (_is_finite_num(cfg[rk]) and 0.60 <= float(cfg[rk]) <= 0.995):
            raise ValueError(f"{rk} must be in [0.60, 0.995]")
    for radk in ("radiation", "drone_radiation"):
        if not (_is_finite_num(cfg[radk]) and 0.0 <= float(cfg[radk]) <= 8.0):
            raise ValueError(f"{radk} must be in [0, 8]")
    for ak in ("reed_asym", "drone_reed_asym"):
        if not (_is_finite_num(cfg[ak]) and 0.0 <= float(cfg[ak]) <= 0.8):
            raise ValueError(f"{ak} must be in [0, 0.8]")
    if not (_is_finite_num(cfg["rad_smooth_hz"]) and 500.0 <= float(cfg["rad_smooth_hz"]) <= 18000.0):
        raise ValueError("rad_smooth_hz must be in [500, 18000]")
    for hk in ("bell_hp_hz", "drone_bell_hp_hz"):
        if not (_is_finite_num(cfg[hk]) and 15.0 <= float(cfg[hk]) <= 2500.0):
            raise ValueError(f"{hk} must be in [15, 2500]")
    for lk in ("lowpass_hz", "drone_lowpass_hz"):
        if not (_is_finite_num(cfg[lk]) and 800.0 <= float(cfg[lk]) <= 20000.0):
            raise ValueError(f"{lk} must be in [800, 20000]")
    if not (_is_finite_num(cfg["attack_s"]) and 0.002 <= float(cfg["attack_s"]) <= 0.5):
        raise ValueError("attack_s must be in [0.002, 0.5]")
    if not (_is_finite_num(cfg["release_s"]) and 0.01 <= float(cfg["release_s"]) <= float(cfg["tail_seconds"]) <= 5.0):
        raise ValueError("release_s must be in [0.01, tail_seconds] and tail_seconds <= 5")
    if not (_is_finite_num(cfg["drone_gain"]) and 0.0 <= float(cfg["drone_gain"]) <= 2.0):
        raise ValueError("drone_gain must be in [0, 2]")
    if not (_is_finite_num(cfg["drone_coupling"]) and 0.0 <= float(cfg["drone_coupling"]) <= 0.12):
        raise ValueError("drone_coupling must be in [0, 0.12]")
    if not (_is_finite_num(cfg["embouchure"]) and 0.0 <= float(cfg["embouchure"]) <= 1.2):
        raise ValueError("embouchure must be in [0, 1.2]")
    for nk in ("noise", "reed_turbulence", "breath_noise", "slur_s", "finger_s",
               "circular_gap_s", "scoop_s", "vibrato_cents", "vibrato_hz", "vibrato_breath",
               "wobble_cents", "tremor_cents", "drone_beating_hz"):
        if not (_is_finite_num(cfg[nk]) and float(cfg[nk]) >= 0.0):
            raise ValueError(f"{nk} must be finite and nonnegative")
    for fk in ("pressure_slope", "scoop_cents", "pressure_pitch_cents"):
        if not _is_finite_num(cfg[fk]):
            raise ValueError(f"{fk} must be finite")
    if "repeat_cut_ms" in cfg and not (_is_finite_num(cfg["repeat_cut_ms"]) and 0.0 <= float(cfg["repeat_cut_ms"]) <= 120.0):
        raise ValueError("repeat_cut_ms must be in [0, 120]")
    parse_midi_or_note(cfg["drone_midi"])
    return cfg


def load_config(preset: str | None = None, path=None) -> dict[str, Any]:
    """Load and validate a bundled or custom mizmar/arghul preset TOML."""
    target = path if path is not None else preset_path("mizmar", preset)
    return validate_config(read_preset(target))


def note_frequency(midi_note: int | float, config: Mapping[str, Any], tuning: maqam.MaqamTuning | None = None) -> float:
    """Compute sounding frequency in Hz combining preset base tuning and maqam tuning."""
    base = float(config["tuning_cents"][int(round(float(midi_note))) % 12])
    maqam_off = maqam.note_offset_cents(midi_note, tuning)
    return 440.0 * (2.0 ** ((float(midi_note) - 69.0 + (base + maqam_off) / 100.0) / 12.0))


# --- Non-periodic circular-breathing modulation --------------------------

def circular_wander(n: int, sr: int, seed: int, track_id: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Non-periodic `1:phi` breath wander in [-1, 1] and gentle cheek-refill dip in [0, 1].

    Uses incommensurate sine rates (ratio = golden ratio) so sustained
    circular-breathing phrases and drones stay organic without sounding like a
    periodic LFO.
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, track_id, 6131]))
    t = np.arange(n, dtype=np.float64) / float(sr)
    ph1 = rng.uniform(0.0, 2.0 * math.pi)
    ph2 = rng.uniform(0.0, 2.0 * math.pi)
    ph3 = rng.uniform(0.0, 2.0 * math.pi)
    f1 = 0.37
    f2 = f1 * PHI
    f3 = 0.19
    wander = (
        0.52 * np.sin(2.0 * math.pi * f1 * t + ph1)
        + 0.33 * np.sin(2.0 * math.pi * f2 * t + ph2)
        + 0.15 * np.sin(2.0 * math.pi * f3 * t + ph3)
    )
    cb_phase = (0.24 * t + 0.08 * wander + rng.uniform(0.0, 1.0)) % 1.0
    dip = np.where(cb_phase < 0.06, np.sin(math.pi * cb_phase / 0.06) ** 2, 0.0)
    return wander, dip


def glide_lane(lane: np.ndarray, tau_s: float, sr: int) -> np.ndarray:
    """One-pole causal smoother initialized to `lane[0]`."""
    if tau_s <= 1e-6 or len(lane) == 0:
        return lane.copy()
    alpha = 1.0 - math.exp(-1.0 / (tau_s * sr))
    out, _ = lfilter([alpha], [1.0, alpha - 1.0], lane, zi=[lane[0] * (1.0 - alpha)])
    return out


# --- Core physical reed-waveguide kernel (exact twin of JAX `mizmar_reed_scan`) ---

@njit(cache=True)
def _read_pow2(buf, pos, delay, mask):
    d_int = int(math.floor(delay))
    frac = delay - d_int
    idx1 = (pos - d_int) & mask
    idx0 = (idx1 - 1) & mask
    return buf[idx0] * frac + buf[idx1] * (1.0 - frac)


@njit(cache=True)
def _reed_bisect(gamma, incoming, zeta):
    """Implicit Bernoulli closing-reed flow solved by 20-step bisection."""
    target = gamma - 2.0 * incoming
    lo = -4.0
    hi = 4.0
    for _ in range(20):
        dp = 0.5 * (lo + hi)
        adp = abs(dp)
        if dp >= 0.0:
            flow = zeta * (1.0 - dp if dp < 1.0 else 0.0) * math.sqrt(adp)
        else:
            flow = -zeta * (1.0 - dp) * math.sqrt(adp)
        if dp + flow > target:
            hi = dp
        else:
            lo = dp
    dp = 0.5 * (lo + hi)
    adp = abs(dp)
    flow_mag = zeta * (1.0 - dp if dp < 1.0 else 0.0) * math.sqrt(adp)
    wave = gamma - dp - incoming
    return wave, flow_mag


@njit(cache=True)
def _mizmar_reed_kernel(
    delay,
    mouth,
    noise,
    turb,
    pole,
    refl_gain,
    zeta,
    cone,
    radiation,
    rad_smooth_pole,
    reed_asym,
):
    """Self-sustained beating-reed waveguide (conical full-period or cylindrical half-period).

    Exact numerical twin of `mizmar_fit.mizmar_reed_scan` (power-of-2 circular
    delay buffer of size 4096, smooth embouchure-tracking `gamma` saturation so
    extreme breath pressure never chokes the reed, flow-modulated reed-channel
    turbulence, and open-hole/bell transmitted high-pass radiation).
    Returns `(radiated, internal_bore_pressure)`.
    """
    n = len(delay)
    size = 4096
    mask = size - 1
    bore = np.zeros(size)
    out = np.zeros(n)
    internal = np.zeros(n)

    dc_a = 0.995 if cone else 0.999
    dc_b = 0.5 * (1.0 + dc_a)
    one_m_pole = 1.0 - pole
    one_m_rad = 1.0 - rad_smooth_pole
    inv_rad_norm = 1.0 / (1.0 + 0.1 * radiation)
    sign = 1.0 if cone else -1.0

    lp = 0.0
    hp = 0.0
    dc = 0.0
    prev = 0.0
    flow = 0.0

    for i in range(n):
        pos = i & mask
        returned = _read_pow2(bore, pos, delay[i], mask)
        lp = one_m_pole * returned + pole * lp
        incoming = sign * refl_gain * lp

        m_pos = mouth[i] if mouth[i] > 0.0 else 0.0
        gamma_base = 0.94 * math.tanh(m_pos / 0.94)
        flow_mod = flow if flow < 0.25 else 0.25
        gamma = gamma_base * (1.0 + noise[i] + turb[i] * flow_mod / 0.19)
        if gamma < 0.0:
            gamma = 0.0

        wave, flow = _reed_bisect(gamma, incoming, zeta)
        dc = dc_b * (wave - prev) + dc_a * dc
        prev = wave
        bore[pos] = dc

        hp = one_m_rad * (returned - lp) + rad_smooth_pole * hp
        bite = gamma_base / 0.72
        rad_scale = 0.45 + 0.55 * (bite * bite)
        raw_rad = (returned + radiation * rad_scale * hp) * inv_rad_norm
        out[i] = raw_rad + (reed_asym * bite) * (raw_rad * raw_rad)
        internal[i] = returned

    return out, internal


def loop_delay_samples(
    freq_hz: np.ndarray,
    sr: int,
    pole: float,
    cone: bool,
    bore_correction: Sequence[float],
) -> np.ndarray:
    """Phase-compensated round-trip delay in samples for conical or cylindrical bore."""
    a_c, b_c = float(bore_correction[0]), float(bore_correction[1])
    c_c = float(bore_correction[2]) if len(bore_correction) == 3 else 0.0
    shift_c = a_c + b_c * freq_hz + c_c * (freq_hz * 1e-3) ** 2
    f_corr = np.maximum(freq_hz / (2.0 ** (shift_c / 1200.0)), 25.0)
    w = 2.0 * math.pi * f_corr / float(sr)
    pd_lp = np.arctan2(pole * np.sin(w), 1.0 - pole * np.cos(w)) / w
    dc_a = 0.995 if cone else 0.999
    z = np.exp(-1j * w)
    pd_dc = -np.angle((1.0 - z) / (1.0 - dc_a * z)) / w
    period = (float(sr) / f_corr) * (1.0 if cone else 0.5)
    return np.clip(period - pd_lp - pd_dc, 3.0, 4090.0)


def apply_radiation_chain(
    raw: np.ndarray,
    mouth: np.ndarray,
    onset_env: np.ndarray,
    air_noise: np.ndarray,
    sr: int,
    *,
    bell_hp_hz: float,
    bell_hp_order: int,
    formants: Sequence[Sequence[float]],
    lowpass_hz: float,
    breath_noise: float,
    p_ref: float,
    embouchure: float,
) -> np.ndarray:
    """Apply flared-bell high-pass, nasal/cane formant cluster, escaped breath, and low-pass.

    Matches `mizmar_fit.apply_radiation_chain_jax` via cascaded 1st-order
    bilinear Butterworth high-pass, Audio EQ Cookbook peaking biquads, and
    3rd-order Butterworth low-pass.
    """
    y = raw.astype(np.float64, copy=True)
    b_hp, a_hp = butter(1, min(bell_hp_hz, 0.45 * sr), btype="highpass", fs=sr)
    for _ in range(int(bell_hp_order)):
        y = lfilter(b_hp, a_hp, y)
    for hz, db, q in formants:
        if abs(float(db)) > 1e-6:
            b_f, a_f = reed_formant(float(hz), float(db), sr, q=float(q))
            y = lfilter(b_f, a_f, y)
    m_pos = np.maximum(mouth, 0.0)
    m_ratio = m_pos / max(float(p_ref), 0.1)
    m_emb = np.power(m_ratio, float(embouchure)) if embouchure > 1e-6 else np.ones_like(m_pos)
    if embouchure > 1e-6:
        y = y * m_emb
        b_br, a_br = butter(1, 1200.0, btype="highpass", fs=sr)
        y_hi = lfilter(b_br, a_br, y)
        drive = np.clip(m_ratio - 0.72, -0.45, 0.65)
        y = y + (1.35 * float(embouchure)) * drive * y_hi
    if breath_noise > 0.0:
        y = y + float(breath_noise) * air_noise * (m_pos * m_emb) * (1.0 + 2.5 * onset_env)
    y = sosfilt(butter(3, min(lowpass_hz, 0.45 * sr), btype="lowpass", fs=sr, output="sos"), y)
    return y


def _apply_brightness_tilt(audio: np.ndarray, cc74_lane: np.ndarray, sr: int) -> np.ndarray:
    """Smooth CC74 brightness tilt (+/-6 dB shelf above 1.4 kHz; identity when CC74 == 64)."""
    if np.all(np.abs(cc74_lane - 64.0) < 0.25):
        return audio
    tilt = glide_lane((cc74_lane - 64.0) / 63.0, 0.012, sr)
    b_hi, a_hi = butter(1, 1400.0, btype="highpass", fs=sr)
    hi = lfilter(b_hi, a_hi, audio)
    gain_hi = np.power(10.0, (6.0 * tilt) / 20.0) - 1.0
    return audio + gain_hi * hi


# --- Score & MIDI control planning ---------------------------------------

def _normalize_bends(bends: Any) -> dict[int, list[tuple[float, float]]]:
    """Normalize pitch-bend input to `{channel: [(time_s, cents), ...]}`."""
    if not bends:
        return {}
    if isinstance(bends, Mapping):
        out: dict[int, list[tuple[float, float]]] = {}
        for ch, evs in bends.items():
            out[int(ch)] = sorted(((float(t), float(c)) for t, c in evs), key=lambda x: x[0])
        return out
    out = {}
    for ev in bends:
        if isinstance(ev, Mapping):
            ch = int(ev.get("channel", 0))
            out.setdefault(ch, []).append((float(ev["time"]), float(ev["cents"])))
        else:
            t, c = ev
            out.setdefault(0, []).append((float(t), float(c)))
    for ch in out:
        out[ch].sort(key=lambda x: x[0])
    return out


def plan(
    rows: Sequence[Mapping[str, Any]],
    seconds: float,
    config: Mapping[str, Any],
    controls: Sequence[Mapping[str, Any]] = (),
    bends: Any = (),
    *,
    tuning: maqam.MaqamTuning | None = None,
    track_id: int = 0,
) -> dict[str, np.ndarray]:
    """Build 48 kHz physical control lanes from notes, MIDI CCs, pitchwheel bends, and maqam tuning.

    Monophonic melody pipe with circular-breathing legato, micro-pitch grace
    scoops, persistent per-channel pitchwheel state across notes, and an
    optional continuous cane single-reed drone pipe (`arghul`).
    """
    sr = int(config["sample_rate"])
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise ValueError("seconds must be finite and positive")
    n = round(seconds * sr)
    if n <= 0:
        raise ValueError("render duration must be positive")

    for ev in controls:
        if not (math.isfinite(ev["time"]) and ev["time"] >= 0.0
                and isinstance(ev["control"], int) and 0 <= ev["control"] <= 127
                and 0 <= ev["value"] <= 127):
            raise ValueError(f"invalid control event: {ev!r}")
        if ev["control"] == 21 and not 36 <= ev["value"] <= 72:
            raise ValueError(f"drone pitch CC21 must be MIDI 36..72, got {ev['value']}")

    low, high = int(config["compass"][0]), int(config["compass"][1])
    notes = sorted(rows, key=lambda r: float(r["time"]))
    for r in notes:
        if not (math.isfinite(r["time"]) and math.isfinite(r["off"])
                and 0.0 <= r["time"] < r["off"] <= seconds
                and isinstance(r["pitch"], (int, np.integer)) and not isinstance(r["pitch"], bool)
                and low <= int(r["pitch"]) <= high
                and 1 <= int(r["velocity"]) <= 127):
            raise ValueError(f"invalid mizmar note {r!r}; compass is MIDI {low}..{high}")
    if any(abs(float(a["time"]) - float(b["time"])) <= 1e-9 for a, b in zip(notes, notes[1:])):
        raise ValueError("mizmar is monophonic; simultaneous notes are not allowed")

    chan_bends = _normalize_bends(bends)
    first_pitch = int(notes[0]["pitch"]) if notes else low
    note_hz = np.full(n, note_frequency(first_pitch, config, tuning), dtype=np.float64)
    bend_cents = np.zeros(n, dtype=np.float64)
    scoop_lane = np.zeros(n, dtype=np.float64)
    breath = np.zeros(n, dtype=np.float64)
    onset_env = np.zeros(n, dtype=np.float64)

    slur_cc = _cc_lane(controls, 68, n, sr, 0)
    scoop_scale_cc = _cc_lane(controls, 22, n, sr, 64) / 64.0
    bright_cc = _cc_lane(controls, 74, n, sr, 64)
    p0, p1 = float(config["pressure"][0]), float(config["pressure"][1])
    p_slope = float(config["pressure_slope"])
    atk_s = float(config["attack_s"])
    rel_s = float(config["release_s"])
    slur_s = float(config["slur_s"])
    circ = bool(config["circular_breathing"])
    circ_gap_s = float(config["circular_gap_s"])
    scoop_cents = float(config["scoop_cents"])
    scoop_s = max(float(config["scoop_s"]), 1e-3)
    repeat_cut_ms = float(config.get("repeat_cut_ms", 0.0))

    if notes and any(chan_bends.values()):
        ch0 = int(notes[0].get("channel", 0))
        bend_cents[:] = maqam.bend_cents_at(chan_bends.get(ch0, ()), float(notes[0]["time"]))

    for k, r in enumerate(notes):
        t_on = float(r["time"])
        t_off = float(r["off"])
        a = round(t_on * sr)
        b = round(t_off * sr)
        nxt_row = notes[k + 1] if k + 1 < len(notes) else None
        nxt = round(float(nxt_row["time"]) * sr) if nxt_row is not None else n
        prev_row = notes[k - 1] if k > 0 else None

        f = note_frequency(int(r["pitch"]), config, tuning)
        note_hz[a:nxt] = f

        gap_in = (t_on - float(prev_row["off"])) if prev_row is not None else math.inf
        gap_out = (float(nxt_row["time"]) - t_off) if nxt_row is not None else math.inf
        legato_in = prev_row is not None and (
            gap_in <= 0.0
            or (slur_cc[min(a, n - 1)] >= 64 and gap_in <= slur_s)
            or (circ and gap_in <= circ_gap_s)
        )
        legato_out = nxt_row is not None and (
            gap_out <= 0.0
            or (slur_cc[min(nxt, n - 1)] >= 64 and gap_out <= slur_s)
            or (circ and gap_out <= circ_gap_s)
        )

        # Rapid folk grace cut parting repeated pitches under continuous breath.
        if legato_in and repeat_cut_ms > 0.0 and prev_row is not None and int(prev_row["pitch"]) == int(r["pitch"]):
            cut_p = int(r["pitch"]) + 2 if int(r["pitch"]) + 2 <= high else int(r["pitch"]) - 2
            cut_len = min(round(repeat_cut_ms * 1e-3 * sr), max(1, (nxt - a) // 3))
            note_hz[a:a + cut_len] = note_frequency(cut_p, config, tuning)

        # Persistent per-channel pitchwheel curve (strict `< t_off` protects release tail).
        ch = int(r.get("channel", 0))
        cb = chan_bends.get(ch, ())
        init_c = maqam.bend_cents_at(cb, t_on)
        bend_cents[a:nxt] = init_c
        bend_end_s = min(t_off, float(nxt_row["time"])) if nxt_row is not None else t_off
        for bt, bc in cb:
            if t_on + 1e-9 < bt < bend_end_s - 1e-9:
                bi = min(nxt, max(a, round(bt * sr)))
                bend_cents[bi:nxt] = bc

        level = p0 * ((p1 / p0) ** (float(r["velocity"]) / 127.0))
        level *= (f / 440.0) ** p_slope

        end = min(n, nxt) if legato_out else min(n, nxt, b + round(rel_s * sr))
        if end <= a:
            continue
        age = np.arange(end - a, dtype=np.float64) / float(sr)

        if legato_in:
            start_b = breath[a - 1] if a > 0 else level
            env = level + (start_b - level) * np.exp(-age / max(slur_s, 0.005))
            onset_env[a:end] = 0.25 * np.exp(-age / 0.012)
        else:
            env = level * (1.0 - np.exp(-age / max(atk_s, 0.002)))
            onset_env[a:end] = np.exp(-age / 0.015)
            if scoop_cents != 0.0:
                sc = scoop_scale_cc[min(a, n - 1)]
                scoop_lane[a:end] = -scoop_cents * sc * np.exp(-age / scoop_s)

        if not legato_out:
            fall = np.maximum(0.0, (np.arange(a, end, dtype=np.float64) - b) / float(sr))
            env *= np.where(fall > 0.0, np.exp(-fall / max(rel_s / 4.5, 0.005)), 1.0)

        breath[a:end] = env

    if any(chan_bends.values()):
        bend_cents = glide_lane(bend_cents, 0.003, sr)

    finger_s = float(config["finger_s"])
    if finger_s > 0.0:
        note_hz = glide_lane(note_hz, finger_s, sr)

    cc2 = _cc_lane(controls, 2, n, sr, 96) / 96.0
    cc1 = _cc_lane(controls, 1, n, sr, 0) / 127.0
    t = np.arange(n, dtype=np.float64) / float(sr)

    wander, cb_dip = circular_wander(n, sr, int(config["seed"]), track_id)
    tremor = bag_tremor(n, sr, int(config["seed"]), track_id) if float(config["tremor_cents"]) > 0.0 else np.zeros(n)

    vib_wave = cc1 * np.sin(2.0 * math.pi * float(config["vibrato_hz"]) * t)
    vib_cents = float(config["vibrato_cents"]) * vib_wave
    p_mod = 1.0 + 0.035 * wander - (0.045 * cb_dip if circ else 0.0) + float(config["vibrato_breath"]) * vib_wave
    pressure_lane = cc2 * np.maximum(p_mod, 0.2)

    press_cents = float(config["pressure_pitch_cents"]) * (pressure_lane - 1.0)
    total_cents = (
        bend_cents
        + scoop_lane
        + vib_cents
        + float(config["wobble_cents"]) * wander
        + float(config["tremor_cents"]) * tremor
        + press_cents
    )
    sounding_hz = note_hz * (2.0 ** (total_cents / 1200.0))
    mouth = glide_lane(breath * pressure_lane, 0.0015, sr)

    # Continuous cane single-reed drone pipe (`arghul`, or whenever drone_gain > 0).
    tonic_pc = int(tuning.tonic) if tuning is not None else 2
    drone_midi_default = parse_midi_or_note(config["drone_midi"], tonic_pc=tonic_pc)
    drone_pitch_lane = _cc_lane(controls, 21, n, sr, drone_midi_default)
    drone_hz = np.full(n, note_frequency(drone_midi_default, config, tuning), dtype=np.float64)
    for mp in np.unique(drone_pitch_lane):
        drone_hz[drone_pitch_lane == mp] = note_frequency(int(round(mp)), config, tuning)
    if any(e["control"] == 21 for e in controls):
        drone_hz = glide_lane(drone_hz, 0.006, sr)
    beating_hz = float(config["drone_beating_hz"])
    drone_drift_cents = (
        float(config["wobble_cents"]) * wander
        + 0.7 * float(config["tremor_cents"]) * tremor
        + 0.6 * press_cents
        + (2.5 * np.sin(2.0 * math.pi * beating_hz * t) if beating_hz > 0.0 else 0.0)
    )
    drone_hz = drone_hz * (2.0 ** (drone_drift_cents / 1200.0))

    # CC20 scales radiated drone level smoothly while keeping the reed fed above threshold when > 0.
    drone_level_cc = _cc_lane(controls, 20, n, sr, 127 if float(config["drone_gain"]) > 0.0 else 0) / 127.0
    drone_on = (drone_level_cc > 0.02).astype(np.float64)
    drone_level = glide_lane(drone_level_cc, 0.010, sr)
    drone_env = np.zeros(n, dtype=np.float64)
    if notes and float(config["drone_gain"]) > 0.0:
        first_i = round(float(notes[0]["time"]) * sr)
        last_i = round(max(float(r["off"]) for r in notes) * sr)
        d_end = min(n, last_i + round(rel_s * sr))
        if d_end > first_i:
            d_age = np.arange(d_end - first_i, dtype=np.float64) / float(sr)
            d_atk = 1.0 - np.exp(-d_age / max(0.035, atk_s))
            d_fall = np.maximum(0.0, (np.arange(first_i, d_end, dtype=np.float64) - last_i) / float(sr))
            d_rel = np.where(d_fall > 0.0, np.exp(-d_fall / max(rel_s / 4.0, 0.01)), 1.0)
            d_nom = 0.5 * (p0 + p1)
            drone_env[first_i:d_end] = d_nom * d_atk * d_rel
    drone_mouth = glide_lane(drone_env * drone_on * pressure_lane, 0.004, sr)

    level = _cc_lane(controls, 11, n, sr, 127) / 127.0
    if any(e["control"] == 11 for e in controls):
        sos = butter(1, 12.0, fs=sr, output="sos")
        level, _ = sosfilt(sos, level, zi=sosfilt_zi(sos) * level[0])

    return {
        "note_hz": note_hz,
        "sounding_hz": sounding_hz,
        "mouth": mouth,
        "onset_env": onset_env,
        "drone_hz": drone_hz,
        "drone_mouth": drone_mouth,
        "drone_level": drone_level,
        "bright_cc": bright_cc,
        "level": level,
        "bend_cents": bend_cents,
    }


# --- Main Render Entry Point ---------------------------------------------

def render(
    rows: Sequence[Mapping[str, Any]],
    seconds: float,
    config: Mapping[str, Any] | None = None,
    controls: Sequence[Mapping[str, Any]] = (),
    bends: Any = (),
    *,
    tuning: maqam.MaqamTuning | None = None,
    track_id: int = 0,
    details: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
    """Render finite mono float64 audio at 48 kHz for one mizmar or arghul part."""
    c = validate_config(config if config is not None else load_config())
    sr = int(c["sample_rate"])
    if tuning is None and any(k in c for k in ("maqam", "tonic", "nuance", "bend_range")):
        tuning = maqam.parse_tuning({k: c[k] for k in ("maqam", "tonic", "nuance", "bend_range") if k in c})

    lanes = plan(rows, seconds, c, controls, bends, tuning=tuning, track_id=track_id)
    n = len(lanes["mouth"])

    raw_n = wind_noise(rows, n, sr, int(c["seed"]), track_id, 0)
    t_alpha = 1.0 - math.exp(-2.0 * math.pi * 600.0 / sr)
    mouth_noise = lfilter([t_alpha], [1.0, t_alpha - 1.0], raw_n) / math.sqrt(t_alpha / (2.0 - t_alpha))
    mel_noise = float(c["noise"]) * mouth_noise
    mel_turb = float(c["reed_turbulence"]) * wind_noise(rows, n, sr, int(c["seed"]), track_id, 3)

    air_sos = butter(2, [1400.0, 9500.0], btype="bandpass", fs=sr, output="sos")
    air_raw = sosfilt(air_sos, wind_noise(rows, n, sr, int(c["seed"]), track_id, 8171, normal=True))
    air_noise = air_raw / math.sqrt(0.35)

    drone_audio = np.zeros(n, dtype=np.float64)
    drone_internal = np.zeros(n, dtype=np.float64)
    drone_gain = float(c["drone_gain"])
    if drone_gain > 0.0 and np.max(lanes["drone_mouth"]) > 1e-6:
        d_pole = float(c["drone_loss_pole"])
        d_delay = loop_delay_samples(lanes["drone_hz"], sr, d_pole, False, c["drone_bore_correction"])
        d_noise_raw = wind_noise(rows, n, sr, int(c["seed"]), track_id, 2)
        d_noise = float(c["noise"]) * lfilter([t_alpha], [1.0, t_alpha - 1.0], d_noise_raw) / math.sqrt(t_alpha / (2.0 - t_alpha))
        d_turb = float(c["reed_turbulence"]) * wind_noise(rows, n, sr, int(c["seed"]), track_id, 4)
        d_rad_pole = math.exp(-2.0 * math.pi * float(c["rad_smooth_hz"]) / sr)
        d_raw, drone_internal = _mizmar_reed_kernel(
            d_delay,
            lanes["drone_mouth"],
            d_noise,
            d_turb,
            d_pole,
            float(c["drone_refl_gain"]),
            float(c["drone_zeta"]),
            False,
            float(c["drone_radiation"]),
            d_rad_pole,
            float(c["drone_reed_asym"]),
        )
        drone_audio = apply_radiation_chain(
            d_raw,
            lanes["drone_mouth"],
            np.zeros(n, dtype=np.float64),
            air_noise * 0.35,
            sr,
            bell_hp_hz=float(c["drone_bell_hp_hz"]),
            bell_hp_order=1,
            formants=c["drone_formants"],
            lowpass_hz=float(c["drone_lowpass_hz"]),
            breath_noise=float(c["breath_noise"]) * 0.4,
            p_ref=float(c["pressure"][1]),
            embouchure=0.0,
        ) * lanes["drone_level"]

    coupling = float(c["drone_coupling"])
    if coupling > 0.0 and drone_gain > 0.0:
        coupled = np.clip(coupling * drone_internal * lanes["drone_level"], -0.08, 0.08)
        mel_noise = mel_noise + coupled

    cone = c["bore_type"] == "conical"
    pole = float(c["loss_pole"])
    rad_pole = math.exp(-2.0 * math.pi * float(c["rad_smooth_hz"]) / sr)
    mel_delay = loop_delay_samples(lanes["sounding_hz"], sr, pole, cone, c["bore_correction"])

    mel_raw, _ = _mizmar_reed_kernel(
        mel_delay,
        lanes["mouth"],
        mel_noise,
        mel_turb,
        pole,
        float(c["refl_gain"]),
        float(c["zeta"]),
        cone,
        float(c["radiation"]),
        rad_pole,
        float(c["reed_asym"]),
    )
    mel_audio = apply_radiation_chain(
        mel_raw,
        lanes["mouth"],
        lanes["onset_env"],
        air_noise,
        sr,
        bell_hp_hz=float(c["bell_hp_hz"]),
        bell_hp_order=int(c["bell_hp_order"]),
        formants=c["formants"],
        lowpass_hz=float(c["lowpass_hz"]),
        breath_noise=float(c["breath_noise"]),
        p_ref=float(c["pressure"][1]),
        embouchure=float(c["embouchure"]),
    )

    audio = _apply_brightness_tilt(mel_audio + drone_gain * drone_audio, lanes["bright_cc"], sr)
    audio = audio * float(c["output_gain"]) * lanes["level"]
    if not np.isfinite(audio).all():
        raise ValueError("unstable mizmar render (non-finite samples)")
    peak = float(np.max(np.abs(audio), initial=0.0))
    if peak >= 0.98:
        audio = 0.96 * np.tanh(audio / 0.96)
    if details:
        return audio, dict(lanes, melody=mel_audio, drone=drone_audio)
    return audio
