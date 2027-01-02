"""Fretless six-course Arabic oud: coupled waveguides, risha excitation, and pear-bowl body.

Courses are numbered 1..6 from highest to lowest (Egyptian default: C4, G3, D3,
A2, F2, C2). Courses 1..5 are paired double courses with risha crossing stagger,
subtle unison detuning, and reversed down/up crossing order; course 6 is a
single bass course with a weaker orthogonal polarization. Stopped notes damp
against the fretless ebony fingerboard rather than metal frets, and sympathetic
coupling across the bridge rings unplucked open courses.

The traveling-wave kernel is shared with `banjo._render`; the dual-band risha
snap and spruce-top attack tap draw conceptually on `blood-sound` (MIT, Anomaly)
with independent causal resonator synthesis. No samples enter synthesis.
"""
from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import lfilter

from soundbench.scripts.models.banjo import _output_guard, _render, _rich_coefficients
from soundbench.scripts.models.string_loss import PITCHES, design_loss
from soundbench.scripts.paths import preset_path, read_preset

ROOT = Path(__file__).resolve().parents[2]
CONFIG = preset_path("oud")
SR = 48000
MAX_OPEN_SLACK_ST = 2.5

# Standard regional six-course tunings, high course (1) to low bass (6).
TUNINGS: dict[str, list[int]] = {
    "egyptian": [60, 55, 50, 45, 41, 36],   # C4 G3 D3 A2 F2 C2
    "arabic": [60, 55, 50, 45, 41, 36],     # C4 G3 D3 A2 F2 C2
    "syrian": [60, 55, 50, 45, 43, 36],     # C4 G3 D3 A2 G2 C2
    "iraqi": [65, 60, 55, 50, 45, 41],      # F4 C4 G3 D3 A2 F2
    "turkish": [62, 57, 52, 47, 42, 37],    # D4 A3 E3 B2 F#2 C#2
    "istanbul": [62, 57, 52, 47, 42, 37],   # D4 A3 E3 B2 F#2 C#2
}


def load_config(path=CONFIG):
    """Load and validate an oud preset TOML."""
    c = read_preset(path)
    expected = {"engine", "strings", "excitation", "body", "bridge"}
    if set(c) != expected:
        raise ValueError(f"oud preset tables must be {sorted(expected)}")
    s, x, b, bridge, e = (c[k] for k in ("strings", "excitation", "body", "bridge", "engine"))

    s.setdefault("course_paired", [True, True, True, True, True, False])
    s.setdefault("inharmonicity", [0.0] * 6)
    s.setdefault("dispersion_stages", None)
    s.setdefault("release_hz", [65.0, 180.0, 480.0, 1200.0])
    s.setdefault("release_t60", [0.42, 0.34, 0.26, 0.20])
    s.setdefault("release_residual_multiplier", 2.0)
    s.setdefault("damping_glide_ms", 1.2)
    s.setdefault("refret_ms", 18.0)
    s.setdefault("refret_t60", 0.035)
    s.setdefault("stopped_rate_add", 0.65)
    s.setdefault("slide_damping_t60", 0.45)

    x.setdefault("position_from", "nut")
    x.setdefault("pluck_comb", 0.78)
    x.setdefault("contact_ms", 1.4)
    x.setdefault("restrike_keep", 0.55)
    x.setdefault("slide_noise", 0.0018)
    x.setdefault("string_corner", [1.0] * 6)
    x.setdefault("velocity_width_exponent", 0.22)
    x.setdefault("up_gain", 0.88)
    x.setdefault("up_corner_scale", 1.16)
    x.setdefault("stopped_corner_scale", 0.84)
    x.setdefault("course_delay_ms", 2.1)
    x.setdefault("course_position_spread", 0.014)
    x.setdefault("tap_hz", 1180.0)
    x.setdefault("tap_t60", 0.009)
    x.setdefault("tap_gain", 0.012)
    x.setdefault("snap_hz", 3450.0)
    x.setdefault("snap_t60", 0.0045)
    x.setdefault("snap_gain", 0.009)
    x.setdefault("hammer_gain", 0.32)
    x.setdefault("pull_gain", 0.44)

    for table in c.values():
        for key, value in table.items():
            if value is None or isinstance(value, str):
                continue
            if isinstance(value, list) and all(isinstance(v, bool) for v in value):
                continue
            if not np.all(np.isfinite(np.asarray(value, dtype=float))):
                raise ValueError(f"non-finite oud parameter: {key}")

    if e["sample_rate"] != SR or e["output_gain"] <= 0 or not 0 <= e["tail_seconds"] <= 10:
        raise ValueError("invalid engine configuration")
    if isinstance(e["seed"], bool) or not isinstance(e["seed"], int) or e["seed"] < 0 or not 0 < e["silence_threshold"] <= 1e-8:
        raise ValueError("invalid seed or silence threshold")

    count = len(s["open_midi"])
    if count != 6:
        raise ValueError("oud requires 6 courses")
    for key in (
        "open_midi", "t60", "loss_mix", "dispersion",
        "polarization_mix", "polarization_rate", "polarization_cents", "inharmonicity",
    ):
        if np.shape(s[key]) != (6,):
            raise ValueError(f"strings.{key} needs 6 values")
    if len(s["course_paired"]) != 6 or not all(isinstance(v, bool) for v in s["course_paired"]):
        raise ValueError("strings.course_paired needs 6 booleans")
    if any(not 28 <= p <= 84 for p in s["open_midi"]) or not 0 <= s["max_fret"] <= 24:
        raise ValueError("invalid course open pitches or max_fret")
    if (
        any(t <= 0 for t in s["t60"])
        or any(not 0 <= m <= 0.5 for m in s["loss_mix"])
        or any(not -0.5 <= d <= 0 for d in s["dispersion"])
        or any(not 0 <= v <= 5e-4 for v in s["inharmonicity"])
    ):
        raise ValueError("invalid waveguide string parameters")
    if s["dispersion_stages"] is not None:
        stages = np.asarray(s["dispersion_stages"], dtype=float)
        if stages.shape != (6, 3) or np.any(stages < -0.98) or np.any(stages > 0.0):
            raise ValueError("strings.dispersion_stages needs shape (6, 3) in [-0.98, 0]")

    hz, times = np.asarray(s["decay_hz"], dtype=float), np.asarray(s["decay_t60"], dtype=float)
    if (
        hz.ndim != 1 or len(hz) < 2 or hz[0] <= 0 or hz[-1] > 24000
        or np.any(np.diff(hz) <= 0) or times.shape != (6, len(hz)) or np.any(times <= 0)
    ):
        raise ValueError("invalid string decay curves")
    if (
        any(not 0 <= m <= 0.5 for m in s["polarization_mix"])
        or any(r <= 0 for r in s["polarization_rate"])
        or any(abs(v) > 25 for v in s["polarization_cents"])
    ):
        raise ValueError("invalid course pairing/polarization parameters")
    if (
        len(s["release_hz"]) != len(s["release_t60"])
        or len(s["release_hz"]) < 2
        or np.any(np.diff(s["release_hz"]) <= 0)
        or min(s["release_hz"] + s["release_t60"]) <= 0
        or s["release_residual_multiplier"] < 1
    ):
        raise ValueError("invalid release curve")
    if (
        min(s["pitch_smoothing_ms"], s["damping_glide_ms"]) <= 0
        or min(s["choke_seconds"], s["refret_t60"], *s["release_t60"]) < 0.005
        or s["refret_ms"] < 0
        or s["stopped_rate_add"] < 0
        or s["slide_damping_t60"] < 0.02
    ):
        raise ValueError("invalid damping/smoothing parameters")

    if (
        not 0 < x["position"] < 0.5
        or not 0 <= x["jitter"] < 0.5
        or not 0 < x["pick_ms"] <= 5
        or not 0 < x["lowpass_hz"] < 24000
        or not 0 < x["contact_ms"] <= 5
        or not 0 <= x["restrike_keep"] <= 1
        or not 0 <= x["slide_noise"] <= 0.03
        or np.shape(x["string_corner"]) != (6,)
        or min(x["string_corner"]) <= 0
        or x["position_from"] not in ("fret", "nut")
        or not 0 <= x["pluck_comb"] <= 1
        or x["velocity_exponent"] <= 0
        or x["velocity_corner_exponent"] < 0
        or not 0 <= x["velocity_width_exponent"] <= 1
        or not 0.3 <= x["up_gain"] <= 1.5
        or not 0.5 <= x["up_corner_scale"] <= 2.0
        or not 0.3 <= x["stopped_corner_scale"] <= 1.2
        or not 0 <= x["course_delay_ms"] <= 5
        or not 0 <= x["course_position_spread"] <= 0.08
        or not 200 <= x["tap_hz"] <= 6000
        or not 0.001 <= x["tap_t60"] <= 0.08
        or not 0 <= x["tap_gain"] <= 0.25
        or not 800 <= x["snap_hz"] <= 12000
        or not 0.0008 <= x["snap_t60"] <= 0.05
        or not 0 <= x["snap_gain"] <= 0.25
        or not 0 <= x["hammer_gain"] <= 1.5
        or not 0 <= x["pull_gain"] <= 1.5
    ):
        raise ValueError("invalid risha excitation parameters")

    if not (len(b["frequency_hz"]) == len(b["t60_seconds"]) == len(b["weights"])) or not len(b["weights"]):
        raise ValueError("body mode arrays must have equal nonzero length")
    if (
        any(not 20 < f < 20000 for f in b["frequency_hz"])
        or any(not 0 < t <= 0.5 for t in b["t60_seconds"])
        or any(abs(w) > 20.0 for w in b["weights"])
        or sum(abs(w) for w in b["weights"]) <= 0.0
    ):
        raise ValueError("invalid pear-bowl body modes")
    if not 0 <= bridge["coupling"] <= 0.02 or bridge["direct"] < 0:
        raise ValueError("invalid bridge parameters")
    return c


def configure(config, tuning="egyptian"):
    """Apply a named regional tuning or 6 open MIDI pitches (high course 1 to low bass 6)."""
    c = json.loads(json.dumps(config))
    if tuning is None:
        return c
    if isinstance(tuning, str):
        key = tuning.strip().lower()
        opens = TUNINGS.get(key)
        if opens is None:
            raise ValueError(f"unknown oud tuning {tuning!r}; choose from {', '.join(sorted(TUNINGS))}")
    else:
        opens = list(tuning)
    if np.shape(opens) != (6,):
        raise ValueError("oud tuning needs 6 open MIDI pitches (course 1..6)")
    c["strings"]["open_midi"] = [float(p) for p in opens]
    if any(not 28 <= p <= 84 for p in c["strings"]["open_midi"]):
        raise ValueError("open pitches must be in MIDI 28..84")
    return c


def assign_course(pitch, config, explicit=None, sounding=None, started=None, slack=MAX_OPEN_SLACK_ST):
    """Choose a playable course 0..5, gracefully handling negative microtonal bends near open strings.

    Prefers courses where `0 <= pitch - open <= max_fret` (lowest fingerboard position first).
    When a negative pitchwheel bend or maqam half-flat drops a note slightly below the open
    pitch of a pinned course or the lowest course (up to `slack` semitones), assigns that
    course without failing.
    """
    opens = config["strings"]["open_midi"]
    max_fret = config["strings"]["max_fret"]
    if explicit is not None and (not isinstance(explicit, int) or explicit not in range(1, len(opens) + 1)):
        raise ValueError(f"course numbers are 1..{len(opens)}")
    candidates = [explicit - 1] if explicit is not None else list(range(len(opens)))
    exact = [s for s in candidates if -1e-6 <= pitch - opens[s] <= max_fret + 1e-6]
    if exact:
        choices = exact
    else:
        # Allow negative microtonal bend / maqam half-flat slack below an open course.
        relaxed = [s for s in candidates if -slack <= pitch - opens[s] <= max_fret + 1e-6]
        if not relaxed:
            raise ValueError(f"MIDI {pitch:.2f} is outside the playable oud range")
        # Prefer the course whose open pitch sits closest above `pitch`.
        choices = [min(relaxed, key=lambda s: abs(pitch - opens[s]))]
    free = [s for s in choices if sounding is None or not sounding[s]]
    if free:
        return min(free, key=lambda s: (max(0.0, pitch - opens[s]), abs(pitch - opens[s]), s))
    return min(choices, key=lambda s: (started[s], s))


@lru_cache(maxsize=12)
def _bank(serialized):
    s = json.loads(serialized)
    count = len(s["open_midi"])
    bank = np.empty((2 * count, len(PITCHES), 65))
    for lane in range(2 * count):
        course = lane % count
        rates = np.log(1000.0) / np.asarray(s["decay_t60"][course], dtype=float)
        if lane >= count:
            rates = rates * float(s["polarization_rate"][course])
        for i, pitch in enumerate(PITCHES):
            bank[lane, i] = design_loss(s["decay_hz"], rates, 440.0 * 2.0 ** ((pitch - 69.0) / 12.0))
    return bank


def _allpass_phase(a, w):
    return np.angle((a + np.exp(-1j * w)) / (1.0 + a * np.exp(-1j * w)))


@lru_cache(maxsize=12)
def _stages(serialized):
    """Three stiff-string allpass stages per lane, either explicit or solved from inharmonicity B."""
    s = json.loads(serialized)
    count = len(s["open_midi"])
    if s.get("dispersion_stages") is not None:
        base = np.asarray(s["dispersion_stages"], dtype=float)
        return np.tile(base, (2, 1))
    bank = _bank(serialized)
    stages = np.zeros((2 * count, 3))
    w = np.linspace(1e-4, 2.0 * np.pi * 4500.0 / SR, 16000)
    for course, (pitch, B) in enumerate(zip(s["open_midi"], s["inharmonicity"])):
        if B <= 0:
            continue
        f0 = 440.0 * 2.0 ** ((pitch - 69.0) / 12.0)
        n = np.arange(1, max(2, int(4000.0 / f0) + 1))
        target = 1200.0 * np.log2(np.sqrt(1.0 + B * n * n) / np.sqrt(1.0 + B))

        def error(a):
            integer, thiran, h = _rich_coefficients(
                pitch, SR, s["dispersion"][course], bank, course, np.full(3, a)
            )
            phase = (
                -w * integer
                + _allpass_phase(thiran, w)
                + _allpass_phase(s["dispersion"][course], w)
                + 3.0 * _allpass_phase(a, w)
                + np.angle(np.polyval(h[::-1], np.exp(-1j * w)))
            )
            cents = 1200.0 * np.log2(np.interp(2.0 * np.pi * n, np.unwrap(-phase), w) * SR / (2.0 * np.pi) / (n * f0))
            return float(np.sum((cents - target) ** 2 / (n * n)))

        a = minimize_scalar(error, bounds=(-0.9, 0.0), method="bounded", options=dict(xatol=1e-3)).x
        stages[course] = stages[course + count] = a
    return stages


def _bandpass_impulse(hz, t60, length):
    """Peak-normalized causal 2nd-order bandpass impulse for risha snap / spruce tap."""
    r = math.exp(-math.log(1000.0) / (SR * t60))
    w = 2.0 * math.pi * hz / SR
    b0 = (1.0 - r) * abs(1.0 - r * complex(math.cos(-2.0 * w), math.sin(-2.0 * w))) / max(abs(1.0 - complex(math.cos(-2.0 * w), math.sin(-2.0 * w))), 1e-6)
    imp = np.zeros(length, dtype=np.float64)
    imp[0] = 1.0
    return lfilter([b0, 0.0, -b0], [1.0, -2.0 * r * math.cos(w), r * r], imp)


def _risha_pulse(velocity, course, beta, pitch, direction, is_stopped, config, pulse_len=256):
    """Build one flexible risha excitation pulse with fractional bridge-reflection comb."""
    x = config["excitation"]
    v = max(velocity / 127.0, 0.01)
    up = bool(direction)
    width_ms = min(4.5, max(0.04, x["pick_ms"] * (v ** -x["velocity_width_exponent"])))
    pole = math.exp(-2.0 / (SR * width_ms / 1000.0))
    raw = (1.0 - pole) * (pole ** np.arange(pulse_len))
    cutoff = x["lowpass_hz"] * x["string_corner"][course] * (v ** x["velocity_corner_exponent"])
    if up:
        cutoff *= x["up_corner_scale"]
    if is_stopped:
        cutoff *= x["stopped_corner_scale"]
    cutoff = min(20000.0, max(120.0, cutoff))
    alpha = 1.0 - math.exp(-2.0 * math.pi * cutoff / SR)
    pulse = lfilter([alpha], [1.0, -(1.0 - alpha)], raw)
    amp = (velocity / 127.0) ** x["velocity_exponent"]
    if up:
        amp *= x["up_gain"]
    return amp * pulse


def render(events, seconds, owners=1, config=None, *, member_stems=False, excite_member=None):
    """Render 11-column oud events across 6 coupled fretless courses (12 waveguide lanes).

    Event columns:
      0: sample index
      1: kind (0 pluck, 1 release, 2 pitch ramp, 3 hammer-on, 4 pull-off, 5 damp/choke)
      2: course index 0..5 (0 = high C4, 5 = low C2)
      3: owner stem index
      4: sounding MIDI pitch (float, supports quarter tones & microtonal bends)
      5: velocity 0..127
      6: ramp duration in samples (for kind 2)
      7: on attacks: 0 downstroke (sadda) / 1 upstroke (radda); on ramps: 0 linear / 1 ease
      8: on attacks: pluck position beta (0 = preset nominal); on releases: 0 normal / 1 let ring / 2 force damp
      9: on attacks: 0 normal; on kind 5: T60 override in seconds (0 = preset choke)
     10: unique integer note token
    """
    c = config or load_config()
    if excite_member not in (None, 0, 1):
        raise ValueError("excite_member must be None, 0, or 1")
    sr = c["engine"]["sample_rate"]
    count = len(c["strings"]["open_midi"])
    if not math.isfinite(seconds) or seconds < 0 or not isinstance(owners, int) or owners < 1:
        raise ValueError("invalid duration or owner count")
    total_samples = round(seconds * sr)
    rows = np.asarray(events, dtype=float).reshape(-1, 11)
    if not np.all(np.isfinite(rows)):
        raise ValueError("events must be finite")
    for row in rows:
        if (
            row[0] < 0
            or row[1] not in range(6)
            or row[2] not in range(count)
            or row[3] not in range(owners)
            or not 0 <= row[5] <= 127
            or row[10] < 0
            or row[10] != round(row[10])
            or row[6] < 0
            or row[7] not in (0, 1)
            or (row[9] not in (0, 1, 2) if row[1] != 5 else not (row[9] == 0 or 0.005 <= row[9] <= 100.0))
        ):
            raise ValueError("invalid oud event")
        if row[1] == 1 and row[8] not in (0, 1, 2):
            raise ValueError("release policy must be 0, 1, or 2")
        if row[1] in (0, 2, 3, 4):
            assign_course(row[4], c, int(row[2]) + 1)

    rows = rows[np.argsort(rows[:, 0], kind="stable")].copy() if len(rows) else rows
    s, x, b, bridge, e = (c[k] for k in ("strings", "excitation", "body", "bridge", "engine"))
    opens = np.asarray(s["open_midi"], dtype=float)
    paired = list(s["course_paired"])
    stopped_rate_add = float(s["stopped_rate_add"])

    current, choked, kept, moves, held = {}, set(), [], {}, {}
    for row in rows:
        token = int(row[10])
        course = int(row[2])
        if row[1] == 2:
            moves[(int(row[0]), token)] = abs(row[4] - current.get(token, row[4]))
        if row[1] == 0 and course in held:
            start, old_tok, old_owner = held[course]
            if abs(current[old_tok] - row[4]) > 0.01:
                kept.append(
                    np.array([
                        max(start + 1, row[0] - round(s["refret_ms"] * sr / 1000.0)),
                        5, course, old_owner, 0, 0, 0, 0, 0, s["refret_t60"], old_tok,
                    ])
                )
        if row[1] in (0, 3, 4):
            held[course] = (row[0], token, row[3])
        if row[1] in (0, 2, 3, 4):
            current[token] = row[4]
        elif row[1] == 5:
            choked.add(token)
        elif row[1] == 1:
            p = current.get(token, opens[course] + 1.0)
            is_open = abs(p - opens[course]) < 0.15
            if token in choked or (is_open and row[8] == 1):
                continue
            f = 440.0 * 2.0 ** ((p - 69.0) / 12.0)
            row[9] = float(np.interp(np.log(f), np.log(s["release_hz"]), s["release_t60"]))
        kept.append(row)
        # Fretless fingertip termination damping for stopped notes (never suppresses later release).
        if row[1] in (0, 3, 4) and stopped_rate_add > 0.0 and (row[4] - opens[course]) > 0.15:
            finger_t60 = min(95.0, max(0.05, math.log(1000.0) / stopped_rate_add))
            kept.append(
                np.array([row[0] + 1, 5, course, row[3], 0, 0, 0, 0, 0, finger_t60, token])
            )

    rows = np.asarray(kept, dtype=float).reshape(-1, 11)
    rows = rows[np.argsort(rows[:, 0], kind="stable")]

    fret = np.maximum(0.0, rows[:, 4] - opens[rows[:, 2].astype(int)]) if x["position_from"] == "nut" else np.zeros(len(rows))
    nominal_positions = np.where(rows[:, 8] > 0, rows[:, 8], np.minimum(x["position"] * (2.0 ** (fret / 12.0)), 0.45))

    pulse_len = 256
    base_pulses = np.zeros((len(rows), pulse_len), dtype=np.float64)
    extras = np.zeros((owners, total_samples), dtype=np.float64)

    # Precompute risha snap and spruce-top tap causal impulses (short, zero-aliasing).
    tap_len = min(4096, max(128, round(x["tap_t60"] * sr * 1.5)))
    snap_len = min(2048, max(64, round(x["snap_t60"] * sr * 1.5)))
    tap_ir = _bandpass_impulse(x["tap_hz"], x["tap_t60"], tap_len) if x["tap_gain"] > 0 else None
    snap_ir = _bandpass_impulse(x["snap_hz"], x["snap_t60"], snap_len) if x["snap_gain"] > 0 else None

    for i, row in enumerate(rows):
        course = int(row[2])
        owner = int(row[3])
        if row[1] == 2 and x["slide_noise"] > 0.0:
            delta = moves.get((int(row[0]), int(row[10])), 0.0)
            if delta >= 0.4:
                rng = np.random.default_rng(np.random.SeedSequence([e["seed"], int(row[10]), int(row[0]), 91]))
                length = min(3200, max(144, int(row[6])))
                # Soft nylon/ebony fingertip whisper (warm mid-band, no metallic fret scrape).
                wn = rng.normal(size=length)
                burst = lfilter([0.25, 0.0, -0.25], [1.0, -1.35, 0.62], wn)
                burst *= np.sin(np.pi * (np.arange(length) + 0.5) / length) ** 2
                burst /= max(math.sqrt(float(np.sum(burst * burst))), 1e-12)
                speed = min(1.8, math.sqrt(delta / max(length / sr, 0.005) / 8.0))
                onset = int(row[0])
                end = min(total_samples, onset + length)
                if end > onset:
                    extras[owner, onset:end] += burst[: end - onset] * x["slide_noise"] * speed
        if row[1] not in (0, 3, 4):
            continue
        rng = np.random.default_rng(np.random.SeedSequence([e["seed"], int(row[10]), course, owner]))
        is_paired = paired[course]
        spread = x["course_position_spread"] if is_paired and x["course_delay_ms"] > 0 else 0.0
        pos_val = (nominal_positions[i] - spread / 2.0) * rng.uniform(1.0 - x["jitter"], 1.0 + x["jitter"])
        row[8] = min(0.48, max(0.02, pos_val))
        is_stopped = (row[4] - opens[course]) > 0.15
        pulse = _risha_pulse(row[5], course, row[8], row[4], row[7], is_stopped, c, pulse_len=pulse_len)
        if row[1] == 3:
            pulse *= x["hammer_gain"]
        elif row[1] == 4:
            pulse *= x["pull_gain"]
        base_pulses[i] = pulse

        # Add risha quill snap and spruce-top tap transient on picked attacks (not hammer/pull).
        if row[1] == 0 and not member_stems and excite_member is None:
            v = max(row[5] / 127.0, 0.01)
            up = bool(row[7])
            onset = int(row[0])
            if tap_ir is not None:
                g_tap = x["tap_gain"] * (v ** 1.5) * (0.78 if up else 1.0)
                end = min(total_samples, onset + tap_len)
                if end > onset:
                    extras[owner, onset:end] += tap_ir[: end - onset] * g_tap
            if snap_ir is not None:
                g_snap = x["snap_gain"] * (v ** 1.8) * (1.15 if up else 1.0)
                end = min(total_samples, onset + snap_len)
                if end > onset:
                    extras[owner, onset:end] += snap_ir[: end - onset] * g_snap

    secondary = rows.copy()
    secondary[:, 2] += count
    secondary[secondary[:, 1] == 1, 9] *= s["release_residual_multiplier"]
    cents = np.asarray(s["polarization_cents"], dtype=float)
    weights = np.asarray(s["polarization_mix"], dtype=float)[rows[:, 2].astype(int)]
    # Paired double courses detune symmetrically (+/-cents/2) around nominal pitch;
    # single bass courses keep primary on pitch and shift the orthogonal polarization.
    paired_rows = np.asarray(paired, dtype=bool)[rows[:, 2].astype(int)]
    pitch_rows = np.isin(rows[:, 1], (0, 2, 3, 4))
    full_shift = cents[rows[:, 2].astype(int)] / 100.0
    half_shift = np.where(paired_rows, 0.5 * full_shift, 0.0)
    rows[pitch_rows, 4] -= half_shift[pitch_rows]
    secondary[pitch_rows, 4] += (full_shift - half_shift)[pitch_rows]

    # Paired double courses get risha crossing stagger + independent pluck position jitter.
    crossing_ms = float(x["course_delay_ms"])
    spread = float(x["course_position_spread"])
    if crossing_ms > 0.0:
        offsets = {}
        for i, row in enumerate(rows):
            course = int(row[2])
            if row[1] == 0 and paired[course]:
                rng = np.random.default_rng(
                    np.random.SeedSequence([e["seed"], int(row[10]), course + count, int(row[3])])
                )
                pos2 = (nominal_positions[i] + spread / 2.0) * rng.uniform(1.0 - x["jitter"], 1.0 + x["jitter"])
                secondary[i, 8] = min(0.48, max(0.02, pos2))
                delay = round(sr * crossing_ms / 1000.0)
                # Downstroke hits primary first, upstroke hits companion first.
                offsets[int(row[10])] = (delay, 0) if row[7] else (0, delay)
        for i, row in enumerate(rows):
            d1, d2 = offsets.get(int(row[10]), (0, 0))
            rows[i, 0] += d1
            secondary[i, 0] += d2

    pulses = np.concatenate((base_pulses * (1.0 - weights[:, None]), base_pulses * weights[:, None]))
    rows = np.concatenate((rows, secondary))
    if excite_member is not None:
        pulses[(rows[:, 2] >= count) != bool(excite_member)] = 0.0
    if member_stems:
        rows[rows[:, 2] >= count, 3] += owners
        owners *= 2
    if member_stems or excite_member is not None:
        extras = np.zeros((owners, total_samples), dtype=np.float64)

    order = np.argsort(rows[:, 0], kind="stable")
    rows, pulses = rows[order], pulses[order]

    # Allocate waveguide delay budget with headroom for negative microtonal bends on the bass course.
    pitch_mask = np.isin(rows[:, 1], (0, 2, 3, 4))
    min_pitch = min(
        float(np.min(opens)),
        float(np.min(rows[pitch_mask, 4])) if np.any(pitch_mask) else float(np.min(opens)),
    )
    buffer_opens = opens.copy()
    default_size = int(sr / (440.0 * 2.0 ** ((float(np.min(opens)) - 69.0) / 12.0))) + 128
    needed_period = int(sr / (440.0 * 2.0 ** ((min_pitch - 69.0) / 12.0)))
    if needed_period + 24 >= default_size:
        low_i = int(np.argmin(buffer_opens))
        buffer_opens[low_i] = min_pitch - 0.5
    max_period = max(needed_period, int(sr / (440.0 * 2.0 ** ((float(np.min(buffer_opens)) - 69.0) / 12.0))))
    waveguide_size = int(sr / (440.0 * 2.0 ** ((float(np.min(buffer_opens)) - 69.0) / 12.0))) + 128

    # Fractional pluck-position comb reflection (matches the differentiable JAX twin exactly).
    comb_gain = float(x["pluck_comb"])
    max_comb = int(math.ceil(0.49 * max_period)) + 2
    whole_len = min(waveguide_size - 2, pulse_len + max_comb)
    whole = np.zeros((len(pulses), whole_len), dtype=np.float64)
    for i, row in enumerate(rows):
        if row[1] not in (0, 3, 4):
            continue
        f0 = 440.0 * 2.0 ** ((row[4] - 69.0) / 12.0)
        period = sr / f0
        travel = max(1.0, row[8] * period)
        c_int = int(math.floor(travel))
        frac = travel - c_int
        p_vec = pulses[i]
        whole[i, :pulse_len] += p_vec
        if comb_gain > 0.0:
            t1 = min(pulse_len, whole_len - c_int)
            if t1 > 0:
                whole[i, c_int : c_int + t1] -= comb_gain * (1.0 - frac) * p_vec[:t1]
            t2 = min(pulse_len, whole_len - (c_int + 1))
            if t2 > 0:
                whole[i, c_int + 1 : c_int + 1 + t2] -= comb_gain * frac * p_vec[:t2]

    frequency = np.asarray(b["frequency_hz"], dtype=float)
    times = np.asarray(b["t60_seconds"], dtype=float)
    radii = np.exp(-np.log(1000.0) / (sr * times))
    angles = 2.0 * np.pi * frequency / sr
    modal_in = (1.0 - radii) * np.abs(1.0 - radii * np.exp(-2j * angles))

    serialized = json.dumps(
        {k: s[k] for k in ("open_midi", "decay_hz", "decay_t60", "polarization_rate", "dispersion", "inharmonicity", "dispersion_stages")},
        sort_keys=True,
    )
    paired_arr = np.asarray(paired, dtype=bool)
    half_open = np.where(paired_arr, 0.5 * cents / 100.0, 0.0)
    audio = _render(
        rows,
        whole,
        total_samples,
        owners,
        sr,
        np.r_[buffer_opens - half_open, buffer_opens + (cents / 100.0 - half_open)],
        np.tile(s["t60"], 2),
        np.tile(s["loss_mix"], 2),
        np.tile(s["dispersion"], 2),
        s["release_t60"][0],
        s["choke_seconds"],
        1.0 - math.exp(-1.0 / (s["pitch_smoothing_ms"] * sr / 1000.0)),
        bridge["coupling"],
        0.0,
        2.0 * radii * np.cos(angles),
        radii ** 2,
        modal_in,
        np.asarray(b["weights"], dtype=float),
        1.0,
        bridge["direct"],
        e["output_gain"],
        e["silence_threshold"],
        _bank(serialized),
        _stages(serialized),
        continuous=True,
        glide=1.0 - math.exp(-1.0 / (s["damping_glide_ms"] * sr / 1000.0)),
        contact=round(x["contact_ms"] * sr / 1000.0),
        contact_keep=x["restrike_keep"],
        reflected=True,
    )
    # Body radiates no DC force; apply 10 Hz 1-pole highpass identical to the JAX twin.
    pole_hp = math.exp(-2.0 * math.pi * 10.0 / sr)
    audio = lfilter([(1.0 + pole_hp) / 2.0, -(1.0 + pole_hp) / 2.0], [1.0, -pole_hp], audio)
    return _output_guard(audio + extras * e["output_gain"], 0.85, 0.98)


def note(
    on,
    off,
    pitch,
    velocity,
    course,
    token,
    sr=SR,
    owner=0,
    kind=0,
    direction="down",
    position=0.0,
    let_ring=False,
):
    """Emit attack and release event rows for one oud note, times in seconds, course 1..6."""
    if direction not in ("down", "up"):
        raise ValueError("risha stroke direction must be 'down' or 'up'")
    if not 0.0 <= position < 0.5:
        raise ValueError("pluck position must be 0 (preset) or in (0, 0.5)")
    return [
        [round(on * sr), kind, course - 1, owner, float(pitch), velocity, round(0.008 * sr), int(direction == "up"), float(position), 0, token],
        [round(off * sr), 1, course - 1, owner, 0.0, 0, 0, 0, 1 if let_ring else 2, 0, token],
    ]


def slide(on, points, course, token, sr=SR, owner=0, ease=False):
    """Continuous fretless pitch trajectory as `[(dt_seconds, midi_pitch), ...]`."""
    if len(points) < 2 or points[0][0] != 0:
        raise ValueError("slide points must start at dt=0 with at least one destination")
    rows = []
    for (a, p), (b, q) in zip(points, points[1:]):
        if not all(math.isfinite(v) for v in (on, a, b, p, q)) or b <= a:
            raise ValueError("slide times must strictly increase and pitches must be finite")
        rows.append([round((on + a) * sr), 2, course - 1, owner, float(q), 0, max(1, round((b - a) * sr)), int(bool(ease)), 0, 0, token])
    return rows


def rash(
    on,
    off,
    pitch,
    velocity,
    course,
    token,
    rate=11.5,
    evenness=0.88,
    accent=1.12,
    position=0.0,
    seed=817,
    owner=0,
    let_ring=False,
):
    """Arabic oud risha tremolo (rash): alternating down/up strokes with human drift and accent."""
    if (
        not all(math.isfinite(v) for v in (on, off, rate, evenness, accent, position))
        or not 4.0 <= rate <= 24.0
        or not 0.0 <= evenness <= 1.0
        or not 1.0 <= accent <= 1.5
        or not 0.0 <= position < 0.5
        or off <= on
    ):
        raise ValueError("invalid rash tremolo controls")
    rng = np.random.default_rng(seed + token)
    rows, t, i = [], on, 0
    phase = rng.uniform(0.0, 2.0 * math.pi)
    drift = 0.0
    base_pos = position if position > 0 else 0.19
    while t < off:
        drift = 0.90 * drift + 0.10 * rng.uniform(-1.0, 1.0)
        drift_depth = (0.025 + 0.045 * (1.0 - evenness)) if evenness < 1.0 else 0.0
        slow = drift_depth * (0.65 * math.sin(2.0 * math.pi * 0.40 * (t - on) + phase) + 0.35 * drift)
        step = (1.0 + slow + rng.uniform(-0.16, 0.16) * (1.0 - evenness)) / rate
        down = (i % 2 == 0)
        gain = (accent if down else 1.0) * rng.uniform(1.0 - 0.18 * (1.0 - evenness), 1.0)
        vel = min(127, max(1, round(velocity * gain)))
        pos_i = min(0.45, max(0.05, base_pos + (-0.010 if down else 0.012)))
        stroke = note(
            t,
            min(off, t + step),
            pitch,
            vel,
            course,
            token + i,
            owner=owner,
            direction="down" if down else "up",
            position=pos_i,
            let_ring=let_ring,
        )
        rows.append(stroke[0])
        if t + step >= off:
            rows.append(stroke[1])
        t += step
        i += 1
    return rows


def katm(on, pitch, velocity, course, token, choke_ms=25.0, owner=0, direction="down", position=0.0):
    """Muted risha strike (katm): quick palm/fingerboard arrest right after attack."""
    rows = note(on, on + 0.08, pitch, velocity, course, token, owner=owner, direction=direction, position=position)
    rows.append([round((on + choke_ms / 1000.0) * SR), 5, course - 1, owner, 0.0, 0, 0, 0, 0, 0.0, token])
    return rows
