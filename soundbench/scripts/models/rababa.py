"""Two bowed horsehair/gut velocity waveguides coupled to a stretched skin membrane and shell resonator.

Models the Egyptian and Nubian rababa (spiked skin-resonator folk fiddle):
- Two coupled strings tuned in a 4th or 5th at a 96 kHz oversampled hyperbolic
  Stribeck stick-slip bow junction with rosin grain and arm sway.
- Post-bridge dynamic bow-ribbon corner rounding and a slip-modulated horsehair
  rosin friction noise bed.
- Stretched circular goatskin/fishskin drumhead modes (Bessel eigenmodes) summed
  with shell cavity/nasal formant modes and a minimum-phase radiation envelope.
- Fretless microtonal pitch bends, continuous portamento slides, and calibrated
  Helmholtz corridor rehearsal.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import copy
import json
import math
import os
from pathlib import Path

import numpy as np
from numba import njit
from scipy.signal import butter, firwin, firwin2, freqz, lfilter, minimum_phase, oaconvolve, sosfilt
from scipy.special import jn_zeros, jv

from soundbench.scripts.models import fiddle_player
from soundbench.scripts.models.fiddle_player import bow_shape, grit_controls, helmholtz, helmholtz_score, normal_force
from soundbench.scripts.models.string_loss import design_loss
from soundbench.scripts.paths import preset_path, read_preset

CONFIG = preset_path("rababa")
N_STRINGS = 2
OVERSAMPLE = 2
RATE = 48000 * OVERSAMPLE

PLAYER = dict(
    calibration="rababa",
    vibrato_cents=16.0,
    vibrato_after=0.55,
    vibrato_delay=0.20,
    vibrato_ramp=0.18,
    vibrato_rate=5.6,
    stroke_seconds=3.2,
    change_dip=0.03,
    drift=0.14,
    drift_hz=[0.30, 2.0],
    dynamics_speed=1.6,
    dynamics_position=0.55,
    dynamics_force=0.0,
    pluck_seconds=0.003,
    pluck_release_ratio=0.25,
    pluck_lowpass_hz=1800.0,
    pluck_position=0.22,
    pluck_force=0.28,
    portamento_ms=85.0,
    preview=True,
)

MEMBRANE_KEYS = {
    "fundamental_hz",
    "bridge_radius",
    "radius_m",
    "max_hz",
    "t60_fundamental",
    "damping_exponent",
    "weight_tilt",
    "gain",
}

GESTURE_BOUNDS = {
    "bite_overshoot": (0.0, 1.5),
    "onset_beta_shift": (0.0, 0.8),
    "swell_depth": (-0.6, 0.8),
    "swell_peak": (0.05, 0.95),
    "turn_force_lift": (0.0, 0.9),
    "slur_ease": (0.0, 0.8),
    "dynamics_force": (-1.0, 1.5),
    "vibrato_delay_s": (0.0, 2.0),
    "vibrato_ramp_s": (0.01, 2.0),
    "vibrato_cents": (0.0, 45.0),
    "vibrato_rate": (3.5, 8.5),
    "release_lift_power": (0.5, 8.0),
}


def _finite(table):
    for value in table.values():
        if isinstance(value, dict):
            _finite(value)
        elif not isinstance(value, str) and not np.all(np.isfinite(np.asarray(value, dtype=float))):
            raise ValueError("parameters must be finite")


def skin_membrane_modes(mem):
    """Bridge-driven, radiating circular goatskin/fishskin membrane eigenmodes.

    Computes Bessel zeros j_mn of J_m up to the frequency roll-off ceiling,
    weights each mode by bridge drive |J_m(j_mn*r)/J_(m+1)(j_mn)| and multipole
    radiation efficiency sqrt((ka)^(2m) / (1 + (ka)^(2m))) with head radius
    `radius_m`, and returns arrays `(freqs_hz, t60_seconds, amps)`.
    """
    f1 = float(mem["fundamental_hz"])
    r_b = float(mem["bridge_radius"])
    radius_m = float(mem["radius_m"])
    max_hz = float(mem["max_hz"])
    t1 = float(mem["t60_fundamental"])
    damp_exp = float(mem["damping_exponent"])
    tilt = float(mem["weight_tilt"])
    gain = float(mem["gain"])
    if gain <= 0.0:
        return np.zeros(0), np.zeros(0), np.zeros(0)

    j01 = float(jn_zeros(0, 1)[0])
    ceiling = min(2.0 * max_hz, (max_hz + 24000.0) / 2.0)
    limit = ceiling / f1
    zero_limit = limit * j01
    radial_count = math.ceil(zero_limit / math.pi + 1)
    modes = []
    for m in range(math.ceil(zero_limit) + 1):
        zeros = jn_zeros(m, radial_count) / j01
        if zeros[0] > limit:
            break
        for ratio, zero in zip(zeros, zeros * j01):
            if ratio > limit:
                break
            freq = f1 * float(ratio)
            ka = 2.0 * math.pi * freq * radius_m / 343.0
            radiation = 1.0 if m == 0 else math.exp(-0.5 * float(np.logaddexp(0.0, -2.0 * m * math.log(max(ka, 1e-9)))))
            drive = abs(float(jv(m, float(zero) * r_b) / jv(m + 1, float(zero))))
            taper = 1.0 if freq <= max_hz else 0.5 * (
                1.0 + math.cos(math.pi * (freq - max_hz) / max(ceiling - max_hz, 1.0))
            )
            weight = drive * radiation * (float(ratio) ** tilt) * taper
            t60 = max(0.004, t1 * (float(ratio) ** -damp_exp))
            if weight > 1e-5:
                modes.append((freq, t60, weight))
    modes.sort(key=lambda item: item[0])
    if not modes:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    freqs = np.array([m[0] for m in modes], dtype=np.float64)
    t60s = np.array([m[1] for m in modes], dtype=np.float64)
    weights = np.array([m[2] for m in modes], dtype=np.float64)
    # Normalize modal sum so `gain` stays invariant to mode count.
    amps = gain * 4.0 * weights / max(float(np.sum(weights)), 1e-9)
    return freqs, t60s, amps


def load_config(path=CONFIG, tuning="standard"):
    """Load and validate a rababa preset with optional tuning name or two MIDI pitches high to low."""
    c = read_preset(path)
    if not {"engine", "strings", "bow", "body"} <= set(c) <= {"engine", "strings", "bow", "body", "player", "gesture"}:
        raise ValueError("expected engine, strings, bow, body, and optionally player, gesture")
    _finite(c)
    c["player"] = dict(PLAYER, **c.get("player", {}))
    e, s, b, body, p = (c[k] for k in ("engine", "strings", "bow", "body", "player"))

    if e["sample_rate"] != 48000 or e["output_gain"] <= 0 or not 0.5 <= e["tail_seconds"] <= 10 or type(e["seed"]) is not int or e["seed"] < 0:
        raise ValueError("invalid engine")

    tunings = s.pop("tunings", {})
    if isinstance(tuning, str) and tuning != "standard" and tuning not in tunings:
        raise ValueError(f"tuning must be standard, {', '.join(tunings)} or two MIDI pitches")
    s["open_midi"] = list(tuning if not isinstance(tuning, str) else s["open_midi"] if tuning == "standard" else tunings[tuning])
    if len(s["open_midi"]) != N_STRINGS or any(type(m) is not int or not 45 <= m <= 84 for m in s["open_midi"]):
        raise ValueError("two open strings, MIDI 45..84")
    if np.shape(s["impedance"]) != (N_STRINGS,) or min(s["impedance"]) <= 0 or not 0 <= s["coupling"] <= 0.08 or not -0.3 <= s["dispersion"] <= 0 or not 0.03 <= s["release_seconds"] <= 1.0 or not 0 <= s["max_semitones"] <= 28:
        raise ValueError("invalid strings")
    if "loss_taps" in s and (type(s["loss_taps"]) is not int or not 33 <= s["loss_taps"] <= 1025):
        raise ValueError("loss_taps: an integer 33..1025")
    if len(s["decay_hz"]) != len(s["decay_t60"]) or len(s["decay_hz"]) < 2 or min(s["decay_hz"] + s["decay_t60"]) <= 0 or np.any(np.diff(s["decay_hz"]) <= 0):
        raise ValueError("invalid loss curve")

    if not 0 < b["mu_dynamic"] < b["mu_static"] <= 2 or not 0.002 <= b["stribeck_velocity"] <= 0.5 or b.get("friction", "hyperbolic") not in ("gaussian", "hyperbolic") or not 0.002 <= b["force"] <= 1 or not 0.01 <= b["speed"] <= 0.5 or not 0.04 <= b["position"] <= 0.3 or not 0.001 <= b["attack_seconds"] <= 0.15 or not 0.001 <= b["change_seconds"] <= 0.06:
        raise ValueError("invalid bow")
    if "bite_seconds" in b and not 0.001 <= b["bite_seconds"] <= 0.15:
        raise ValueError("invalid bow bite_seconds")
    if "ribbon_hz" in b and not 0.0 <= b["ribbon_hz"] <= 20000.0:
        raise ValueError("invalid bow ribbon_hz")
    if "ribbon_dynamics" in b and not 0.0 <= b["ribbon_dynamics"] <= 5.0:
        raise ValueError("invalid bow ribbon_dynamics")
    if not 0 <= b["roughness"] <= 0.25 or not 200 <= b["roughness_hz"] <= 12000:
        raise ValueError("invalid bow roughness")
    if not 0 <= b["pressure_wobble"] <= 0.3 or not 0 <= b["speed_wobble"] <= 0.2 or not 1 <= b["wobble_hz"][0] < b["wobble_hz"][1] <= 400:
        raise ValueError("invalid bow wobble")
    if not 0.0 <= b.get("rosin_noise_gain", 0.0) <= 0.4:
        raise ValueError("invalid bow rosin_noise_gain")
    if not 500.0 <= b.get("rosin_noise_hz", 3200.0) <= 12000.0 or not 0.25 <= b.get("rosin_noise_q", 0.9) <= 6.0:
        raise ValueError("invalid bow rosin_noise_hz / rosin_noise_q")

    f_env, db_env = np.asarray(body["envelope_hz"]), np.asarray(body["envelope_db"])
    if f_env.ndim != 1 or len(f_env) < 4 or f_env.shape != db_env.shape or np.any(np.diff(f_env) <= 0) or f_env[0] < 50 or f_env[-1] > 20000 or np.any(abs(db_env) > 60):
        raise ValueError("invalid body envelope")
    if not -8.0 <= body.get("tilt_db_per_octave", 0.0) <= 8.0:
        raise ValueError("invalid body tilt_db_per_octave")
    if "membrane" in body:
        mem = body["membrane"]
        if not isinstance(mem, dict) or set(mem) != MEMBRANE_KEYS:
            raise ValueError(f"body.membrane must have keys {sorted(MEMBRANE_KEYS)}")
        if not (100.0 <= mem["fundamental_hz"] <= 1600.0 and 0.02 <= mem["bridge_radius"] <= 0.95
                and 0.03 <= mem["radius_m"] <= 0.25 and mem["fundamental_hz"] < mem["max_hz"] < 20000.0
                and 0.004 <= mem["t60_fundamental"] <= 0.4 and 0.0 <= mem["damping_exponent"] <= 2.5
                and -3.0 <= mem["weight_tilt"] <= 3.0 and 0.0 <= mem["gain"] <= 4.0):
            raise ValueError("invalid body.membrane parameters")
    if "shell_modes" in body:
        for mode in body["shell_modes"]:
            if len(mode) != 3 or not (60.0 <= mode[0] <= 16000.0 and 0.004 <= mode[1] <= 0.5 and abs(mode[2]) <= 10.0):
                raise ValueError("invalid body.shell_modes entry [hz, t60, amp]")

    if not (0 <= p["vibrato_cents"] <= 45 and 0 <= p["vibrato_delay"] <= 2 and 0.01 <= p["vibrato_ramp"] <= 2 and 3.5 <= p["vibrato_rate"] <= 8.5
            and p["vibrato_after"] >= 0 and (p["stroke_seconds"] == 0 or 0.3 <= p["stroke_seconds"] <= 20) and 0.005 <= p["change_dip"] <= 0.2
            and 0 <= p["drift"] <= 0.5 and 0 < p["drift_hz"][0] < p["drift_hz"][1] <= 5 and p["dynamics_speed"] >= 0 and p["dynamics_position"] >= 0
            and -1.0 <= p["dynamics_force"] <= 1.5
            and 0.0005 <= p["pluck_seconds"] <= 0.03 and 0.05 <= p["pluck_release_ratio"] <= 1.5 and 0 <= p["pluck_lowpass_hz"] <= 20000
            and 0.04 <= p["pluck_position"] <= 0.5 and p["pluck_force"] > 0
            and 5.0 <= p["portamento_ms"] <= 500.0 and type(p["preview"]) is bool):
        raise ValueError("invalid player")
    p["table"] = fiddle_player.calibration(p["calibration"])

    if "gesture" in c:
        g = c["gesture"]
        if not isinstance(g, dict):
            raise ValueError("gesture must be a table")
        extra = set(g) - set(GESTURE_BOUNDS)
        if extra:
            raise ValueError(f"unknown rababa gesture keys: {sorted(extra)}")
        for k, v in g.items():
            lo, hi = GESTURE_BOUNDS[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
                raise ValueError(f"gesture.{k} must be a finite number in [{lo}, {hi}]")
    return c


def assign_string(pitch, config, explicit=None, occupied=(), slack=0.0):
    """Assign a note to string 1 (high) or 2 (low/drone), honoring negative-bend slack below open."""
    if explicit is not None and (type(explicit) is not int or explicit not in (1, 2)):
        raise ValueError("string must be 1..2, high to low")
    opens = config["strings"]["open_midi"]
    pool = [explicit - 1] if explicit is not None else list(range(N_STRINGS))
    choices = [s for s in pool if 0 <= pitch - opens[s] <= config["strings"]["max_semitones"]]
    free = [s for s in choices if s not in occupied]
    if free:
        return min(free, key=lambda s: (pitch - opens[s], s))
    if slack > 0.0:
        relaxed = [s for s in pool if s not in occupied and -slack <= pitch - opens[s] < 0]
        if relaxed:
            return min(relaxed, key=lambda s: (opens[s] - pitch, s))
    raise ValueError(f"no free playable string for MIDI {pitch}; pin double stops")


def _assign_note_string(pitch_start, pitch_min, pitch_max, config, explicit=None, occupied=(), slack=0.0):
    """Pick a free string covering a note's bend range, falling back to `slack` below open."""
    if pitch_min == pitch_max:
        return assign_string(pitch_start, config, explicit, occupied, slack=slack)
    if explicit is not None and (type(explicit) is not int or explicit not in (1, 2)):
        raise ValueError("string must be 1..2, high to low")
    opens = config["strings"]["open_midi"]
    max_st = config["strings"]["max_semitones"]
    pool = [explicit - 1] if explicit is not None else list(range(N_STRINGS))
    full = [s for s in pool if s not in occupied and opens[s] <= pitch_min and pitch_max <= opens[s] + max_st]
    if full:
        return min(full, key=lambda s: (pitch_start - opens[s], s))
    return assign_string(pitch_start, config, explicit, occupied, slack=slack)


@lru_cache(maxsize=8)
def _loss(serialized):
    """Contractive loop filters and phase delays per semitone, with 3-semitone headroom at both ends."""
    s = json.loads(serialized)
    low = min(s["open_midi"]) - 3
    high = max(s["open_midi"]) + s["max_semitones"] + 3
    rates = np.log(1000.0) / np.array(s["decay_t60"], dtype=np.float64)
    bank, delay = [], []
    for p in range(low, high + 1):
        f = 440.0 * 2.0 ** ((p - 69.0) / 12.0)
        if "loss_taps" in s:
            at = float(np.interp(math.log(f), np.log(s["decay_hz"]), rates))
            h = design_loss(s["decay_hz"], np.maximum(rates - at, 0.0), f, taps=s["loss_taps"], fs=RATE)
            _, response = freqz(h, worN=[2.0 * np.pi * f / RATE])
            h *= math.exp(-at / f) / abs(response[0])
            _, response = freqz(h, worN=32768, whole=True)
            h *= min(1.0, (1.0 - 1e-6) / float(np.max(np.abs(response))))
        else:
            h = design_loss(s["decay_hz"], rates, f, fs=RATE)
        _, response = freqz(h, worN=[2.0 * np.pi * f / RATE])
        a = s["dispersion"]
        z = np.exp(-2j * np.pi * f / RATE)
        ap = (a + z) / (1.0 + a * z)
        bank.append(h)
        delay.append(-float(np.angle(response[0] * ap)) / (2.0 * np.pi * f / RATE))
    return np.array(bank), np.array(delay), low


@njit(cache=True, nogil=True)
def _read(buf, index, delay):
    pos = index - delay
    i = int(math.floor(pos))
    frac = pos - i
    return (1.0 - frac) * buf[i & 2047] + frac * buf[(i + 1) & 2047]


@njit(cache=True, nogil=True)
def _kernel(pitches, force, speed, beta, damping, rough, excite, bank, phase, low,
            impedance, dispersion, coupling, mu_s, mu_d, vs, hyperbolic, rate, state=None):
    """Two-string coupled bowed waveguide kernel at 96 kHz."""
    n = pitches.shape[1]
    if state is None:
        left, right = np.zeros((2, 2048)), np.zeros((2, 2048))
        hist = np.zeros((2, bank.shape[1]))
        apx, apy, previous = np.zeros(2), np.zeros(2), np.zeros(2)
        adhered = np.ones(2, dtype=np.uint8)
        start = 0
    else:
        left, right, hist = state[0].copy(), state[1].copy(), state[2].copy()
        apx, apy, previous = state[3].copy(), state[4].copy(), state[5].copy()
        adhered, start = state[6].copy(), state[7]
    out = np.zeros((2, n))
    stick = np.zeros((2, n), dtype=np.uint8)
    for local in range(n):
        i = start + local
        common = 0.5 * (previous[0] + previous[1])
        next_bridge = np.zeros(2)
        for s in range(2):
            pitch = pitches[s, local]
            f = 440.0 * 2.0 ** ((pitch - 69.0) / 12.0)
            k = min(len(bank) - 2, max(0, int(math.floor(pitch)) - low))
            frac = min(1.0, max(0.0, pitch - (k + low)))
            comp = phase[k] * (1.0 - frac) + phase[k + 1] * frac
            period = rate / f
            dl = max(2.0, beta[s, local] * period)
            dr = max(2.0, (1.0 - beta[s, local]) * period - comp - 0.15)
            a = -_read(left[s], i, dl)
            bridge = _read(right[s], i, dr)
            taps = hist.shape[1]
            newest = i % taps
            hist[s, newest] = (1.0 - coupling) * bridge + coupling * common
            filtered = 0.0
            for j in range(newest + 1):
                filtered += ((1.0 - frac) * bank[k, j] + frac * bank[k + 1, j]) * hist[s, newest - j]
            for j in range(newest + 1, taps):
                filtered += ((1.0 - frac) * bank[k, j] + frac * bank[k + 1, j]) * hist[s, newest + taps - j]
            dispersed = dispersion * filtered + apx[s] - dispersion * apy[s]
            apx[s], apy[s] = filtered, dispersed
            b = -dispersed
            free = a + b
            relative = speed[s, local] - free
            normal = force[s, local]
            required = 2.0 * impedance[s] * relative
            friction = 0.0
            grain = 1.0 + rough[s, local]
            ms, md = mu_s * grain, mu_d * grain
            if normal > 1e-10 and hyperbolic:
                y, r = 2.0 * impedance[s], abs(relative)
                stuck = abs(required) <= ms * normal
                if not adhered[s] or not stuck:
                    B = y * (r - vs) - normal * md
                    C = vs * (y * r - normal * ms)
                    disc = B * B + 4.0 * y * C
                    v = (B + math.sqrt(disc)) / (2.0 * y) if disc >= 0.0 else 0.0
                    stuck = v <= 0.0
                if stuck:
                    friction = required
                    stick[s, local] = 1
                    adhered[s] = 1
                else:
                    adhered[s] = 0
                    friction = (1.0 if relative >= 0.0 else -1.0) * y * (r - v)
            elif normal > 1e-10:
                if abs(required) <= (ms if adhered[s] else md) * normal:
                    friction = required
                    stick[s, local] = 1
                    adhered[s] = 1
                else:
                    adhered[s] = 0
                    sign = 1.0 if relative >= 0.0 else -1.0
                    lo, hi = md * normal, min(ms * normal, abs(required))
                    for _ in range(12):
                        mid = 0.5 * (lo + hi)
                        slip = max(0.0, abs(relative) - mid / (2.0 * impedance[s]))
                        mu = md + (ms - md) * math.exp(-((slip / vs) ** 2))
                        if mid > normal * mu:
                            hi = mid
                        else:
                            lo = mid
                    friction = sign * 0.5 * (lo + hi)
            added = (friction + excite[s, local]) / (2.0 * impedance[s])
            gain = damping[s, local]
            left[s, i & 2047] = (b + added) * gain
            right[s, i & 2047] = (a + added) * gain
            next_bridge[s] = bridge
            out[s, local] = bridge
        previous = next_bridge
    return out, stick, (left, right, hist, apx, apy, previous, adhered, start + n)


@njit(cache=True)
def _ribbon_smooth(raw, pole_arr, state):
    """Amplitude-bounded post-bridge 1-pole bow-ribbon corner-rounding smoother at 48 kHz."""
    out = np.empty_like(raw)
    st = state.copy()
    for s in range(raw.shape[0]):
        y = st[s]
        for i in range(raw.shape[1]):
            p = pole_arr[s, i]
            y = (1.0 - p) * raw[s, i] + p * y
            out[s, i] = y
        st[s] = y
    return out, st


@njit(cache=True)
def _modal_bank(signal, b0, a1, a2, state):
    """Parallel Direct-Form II Transposed 2nd-order modal resonator bank added to `signal`."""
    n_sig, n_samp = signal.shape
    n_modes = b0.shape[0]
    out = signal.copy()
    st = state.copy()
    for s in range(n_sig):
        for m in range(n_modes):
            bm = b0[m]
            a1m = a1[m]
            a2m = a2[m]
            z0 = st[s, m, 0]
            z1 = st[s, m, 1]
            for i in range(n_samp):
                x = signal[s, i]
                y = bm * x + z0
                z0 = -a1m * y + z1
                z1 = -a2m * y
                out[s, i] += y
            st[s, m, 0] = z0
            st[s, m, 1] = z1
    return out, st


@lru_cache(maxsize=8)
def _body(serialized):
    """Build minimum-phase radiation envelope plus skin-membrane and shell modal resonators."""
    b = json.loads(serialized)
    knots, db = np.log(b["envelope_hz"]), np.asarray(b["envelope_db"], float)
    grid = np.linspace(0.0, 24000.0, 8193)
    x = np.log(np.maximum(grid, 20.0))
    level = np.interp(x, knots, db) - 12.0 * (np.maximum(0.0, knots[0] - x) + np.maximum(0.0, x - knots[-1])) / math.log(2.0)
    level += float(b.get("tilt_db_per_octave", 0.0)) * np.maximum(0.0, x - math.log(1000.0)) / math.log(2.0)
    level -= np.interp(math.log(1000.0), knots, db)
    fir = minimum_phase(firwin2(2047, grid, 10.0 ** (level / 10.0), fs=48000), n_fft=65536)

    b0_list, a1_list, a2_list = [], [], []
    if "membrane" in b:
        mem_hz, mem_t60, mem_amp = skin_membrane_modes(b["membrane"])
        for f_hz, t60, g in zip(mem_hz, mem_t60, mem_amp):
            r = math.exp(-math.log(1000.0) / (48000.0 * float(t60)))
            angle = 2.0 * math.pi * float(f_hz) / 48000.0
            numerator = (1.0 - r) * abs(1.0 - r * np.exp(-2j * angle))
            b0_list.append(float(g) * numerator)
            a1_list.append(-2.0 * r * math.cos(angle))
            a2_list.append(r * r)
    for f_hz, t60, g in b.get("shell_modes", []):
        r = math.exp(-math.log(1000.0) / (48000.0 * float(t60)))
        angle = 2.0 * math.pi * float(f_hz) / 48000.0
        numerator = (1.0 - r) * abs(1.0 - r * np.exp(-2j * angle))
        b0_list.append(float(g) * numerator)
        a1_list.append(-2.0 * r * math.cos(angle))
        a2_list.append(r * r)
    return (
        fir,
        np.asarray(b0_list, dtype=np.float64),
        np.asarray(a1_list, dtype=np.float64),
        np.asarray(a2_list, dtype=np.float64),
    )


class _SkinBody:
    """Streaming skin-membrane + shell resonator + minimum-phase envelope + 10 Hz high-pass."""

    def __init__(self, config, shape):
        self.fir, self.b0, self.a1, self.a2 = _body(json.dumps(config["body"], sort_keys=True))
        lead = tuple(shape[:-1])
        n_sig = int(np.prod(lead)) if lead else 1
        self.mode_state = np.zeros((n_sig, len(self.b0), 2), dtype=np.float64)
        self.tail = np.zeros(lead + (len(self.fir) - 1,))
        self.pole = math.exp(-2.0 * math.pi * 10.0 / 48000.0)
        self.highpass_state = np.zeros(lead + (1,))

    def __call__(self, signal):
        arr = np.asarray(signal, dtype=np.float64)
        orig_shape = arr.shape
        n = orig_shape[-1]
        if len(self.b0) > 0:
            sig2d = np.ascontiguousarray(arr.reshape(-1, n))
            y2d, self.mode_state = _modal_bank(sig2d, self.b0, self.a1, self.a2, self.mode_state)
            y = y2d.reshape(orig_shape)
        else:
            y = arr.copy()
        full = oaconvolve(y, self.fir.reshape((1,) * (y.ndim - 1) + (-1,)), axes=-1)
        full[..., :self.tail.shape[-1]] += self.tail
        y, self.tail = full[..., :n], full[..., n:].copy()
        y, self.highpass_state = lfilter([1.0, -1.0], [1.0, -self.pole], y, axis=-1, zi=self.highpass_state)
        return y


def body_filter(signal, config):
    """Apply the complete skin-membrane and shell resonator to a whole signal."""
    return _SkinBody(config, np.shape(signal))(signal)


@lru_cache(maxsize=16)
def _noise_filter(band, btype):
    sos = butter(2, band, btype=btype, fs=48000, output="sos")
    impulse = np.zeros(1 << 20)
    impulse[0] = 1.0
    return sos, math.sqrt(float(np.sum(sosfilt(sos, impulse) ** 2)))


class _Noise:
    """Seeded unit-variance filtered noise continuous across block boundaries."""

    def __init__(self, seed, band, btype):
        self.rng = np.random.default_rng(np.random.SeedSequence(seed))
        self.sos, self.scale = _noise_filter(band, btype)
        self.state = np.zeros((self.sos.shape[0], 2))

    def __call__(self, n):
        y, self.state = sosfilt(self.sos, self.rng.normal(size=n), zi=self.state)
        return y / self.scale


class _RosinBed:
    """Streaming slip-modulated horsehair rosin air/friction bed injected at the bridge."""

    def __init__(self, config, enabled=True):
        bow = config["bow"]
        self.gain = float(bow.get("rosin_noise_gain", 0.0)) if enabled else 0.0
        if self.gain > 0.0:
            center = float(bow.get("rosin_noise_hz", 3200.0))
            q = float(bow.get("rosin_noise_q", 0.9))
            lo = max(300.0, center / (1.0 + 0.5 / q))
            hi = min(18000.0, center * (1.0 + 0.5 / q))
            seed = config["engine"]["seed"]
            self.streams = [_Noise([seed, 1777, s], (lo, hi), "bandpass") for s in range(N_STRINGS)]
            self.ref_power = max(float(bow["force"]) * float(bow["speed"]), 1e-8)
        else:
            self.streams = []
            self.ref_power = 1.0

    def __call__(self, force, speed, dyn):
        if self.gain <= 0.0:
            return np.zeros_like(force)
        n = force.shape[1]
        out = np.empty_like(force)
        for s in range(N_STRINGS):
            active = (dyn[s] >= 0.0) & (force[s] > 1e-5) & (np.abs(speed[s]) > 1e-4)
            env = np.sqrt(np.maximum(force[s] * np.abs(speed[s]), 0.0) / self.ref_power) * active
            out[s] = self.gain * env * self.streams[s](n)
        return out


def _strokes(t, changes, width):
    sign, dip = np.ones_like(t), np.ones_like(t)
    for change in changes:
        sign[t >= change] *= -1.0
        dip = np.minimum(dip, np.clip(np.abs(t - change) / width, 0.0, 1.0))
    return sign, dip


def _pluck_slice(i, j, on, seconds, release_ratio=0.25, lowpass_hz=0.0):
    """Evaluate a fingertip pluck over samples [i, j), invariant to block boundaries."""
    if lowpass_hz <= 0.0:
        t = (np.arange(i, j) - on) / 48000.0
        rise = np.sin(np.pi / 2.0 * np.clip(t / seconds, 0.0, 1.0)) ** 2
        fall = np.cos(np.pi / 2.0 * np.clip((t - seconds) / (seconds * release_ratio), 0.0, 1.0)) ** 2
        return np.where(t < seconds, rise, fall) * (t >= 0.0)
    tail_s = max(0.02, 4.0 / max(lowpass_hz, 50.0))
    total_len = max(1, round((seconds * (1.0 + release_ratio) + tail_s) * 48000))
    end_idx = on + total_len
    a, b = max(i, on), min(j, end_idx)
    out = np.zeros(j - i)
    if a >= b:
        return out
    t_full = np.arange(total_len) / 48000.0
    rise = np.sin(np.pi / 2.0 * np.clip(t_full / seconds, 0.0, 1.0)) ** 2
    fall = np.cos(np.pi / 2.0 * np.clip((t_full - seconds) / (seconds * release_ratio), 0.0, 1.0)) ** 2
    pulse = np.where(t_full < seconds, rise, fall)
    sos = butter(2, lowpass_hz, btype="lowpass", fs=48000, output="sos")
    filtered = sosfilt(sos, pulse)
    out[a - i:b - i] = filtered[a - on:b - on]
    return out


def _curves(note, i, j):
    """Pitch, bow force, bow speed, contact point, pluck force and dynamics over [i, j)."""
    t = (np.arange(i, j) - note["on"]) / 48000.0
    # Smooth half-cosine ease for expressive fretless rababa portamento/slides.
    u_slide = np.clip(t / note["slide_seconds"], 0.0, 1.0)
    slide_curve = 0.5 * (1.0 + np.cos(np.pi * u_slide))
    pitch = note["base"] + note["slide"] * slide_curve

    bend0 = note.get("bend", 0.0)
    bend_events = [(a, value) for a, control, value in note["controls"] if control == "bend"]
    if bend0 != 0.0 or bend_events:
        bend = np.full(j - i, bend0)
        idx = np.arange(i, j)
        ramp = max(1, round(0.004 * 48000))
        prev = bend0
        for pos_idx, (a, value) in enumerate(bend_events):
            if a <= note["on"]:
                bend[:] = value
                prev = value
                continue
            next_a = bend_events[pos_idx + 1][0] if pos_idx + 1 < len(bend_events) else a + ramp
            span = max(1, min(ramp, next_a - a))
            u = np.clip((idx - a) / span, 0.0, 1.0)
            bend = np.where(idx >= a, prev + (value - prev) * u, bend)
            prev = value
        pitch = pitch + bend

    vibrato_env = np.clip((t - note["vibrato_delay"]) / note["vibrato_ramp"], 0.0, 1.0)
    pitch = pitch + (note["vibrato"] / 100.0) * np.sin(
        2.0 * np.pi * note["vibrato_rate"] * np.maximum(0.0, t - note["vibrato_delay"]) + note["phase"]
    ) * vibrato_env

    if note["pizz"]:
        zero = np.zeros(j - i)
        excite = note["pluck_force"] * _pluck_slice(
            i, j, note["on"], note["pluck_seconds"], note["pluck_release_ratio"], note["pluck_lowpass_hz"]
        )
        return pitch, zero, zero, np.full(j - i, note["position"]), excite, np.full(j - i, -1.0)

    force = np.full(j - i, note["force"])
    speed = np.full(j - i, note["direction"] * note["speed"])
    beta = np.full(j - i, note["position"])
    dynamics = None if note["dynamics"] is None else np.full(j - i, note["dynamics"])
    for a, control, value in note["controls"]:
        k = max(a, i) - i
        if control == "force":
            force[k:] = value
        elif control == "speed":
            speed[k:] = note["direction"] * value
        elif control == "dynamics":
            if dynamics is None:
                dynamics = np.full(j - i, 0.75)
            dynamics[k:] = value
        elif control == "position":
            beta[k:] = value

    if dynamics is not None:
        speed = np.clip(speed * np.exp(note["dynamics_speed"] * (dynamics - 0.75)), -0.5, 0.5)
        beta = np.clip(beta * np.exp(-note["dynamics_position"] * (dynamics - 0.75)), 0.04, 0.3)

    gesture = note.get("gesture")
    if gesture and gesture.get("onset_beta_shift", 0.0) > 0.0:
        beta = np.clip(beta * (1.0 + gesture["onset_beta_shift"] * np.exp(-np.maximum(t, 0.0) / 0.12)), 0.04, 0.3)

    if note["played"]:
        speed = speed * bow_shape(t, note["duration"], note["phrase_end"])
        if gesture and gesture.get("swell_depth", 0.0) != 0.0:
            u = np.clip(t / max(note["duration"], 1e-3), 0.0, 1.0)
            pk = float(np.clip(gesture.get("swell_peak", 0.5), 0.05, 0.95))
            u_w = np.where(u <= pk, 0.5 * u / pk, 0.5 + 0.5 * (u - pk) / (1.0 - pk))
            dur_g = float(np.clip((note["duration"] - 0.15) / 0.35, 0.0, 1.0))
            speed = speed * (1.0 + dur_g * gesture["swell_depth"] * (np.sin(np.pi * u_w) - 0.5))
        turn_f_mul = 1.0
        if note["strokes"]:
            sign, dip = _strokes(t, note["strokes"], note["change_dip"])
            speed = speed * sign * dip
            if gesture and gesture.get("turn_force_lift", 0.0) > 0.0:
                turn_f_mul = 1.0 - gesture["turn_force_lift"] * (1.0 - dip)
        if not note["manual_force"]:
            ratio_eff = note["ratio"]
            if dynamics is not None and note.get("dynamics_force", 0.0) != 0.0:
                ratio_eff = ratio_eff * np.exp(note["dynamics_force"] * (dynamics - 0.75))
            force = normal_force(ratio_eff, np.abs(speed), beta, note["impedance"]) * turn_f_mul
            if note["style"] == "surface":
                force = force * 0.15
            elif note["style"] == "crunch":
                force = np.minimum(1.0, force * 2.6)

    attack_env = np.ones(j - i) if note["slur"] else np.minimum(1.0, t / note["attack"])
    bite_env = attack_env if note["bite"] is None else (np.ones(j - i) if note["slur"] else np.minimum(1.0, t / note["bite"]))
    if gesture:
        if not note["slur"] and gesture.get("bite_overshoot", 0.0) > 0.0:
            bite_env = bite_env * (1.0 + gesture["bite_overshoot"] * np.exp(-np.maximum(t, 0.0) / 0.025))
        if note["slur"] and gesture.get("slur_ease", 0.0) > 0.0:
            bite_env = bite_env * (1.0 - gesture["slur_ease"] * np.exp(-((np.maximum(t, 0.0) / 0.022) ** 2)))
    release_env = np.ones(j - i) if note["continued"] else np.minimum(1.0, (note["duration"] - t) / note["change"])
    env = attack_env * release_env
    rel_pow = float(gesture.get("release_lift_power", 3.0)) if gesture else 3.0
    lift = bite_env * (release_env ** rel_pow)
    return pitch, force * lift, speed * env, beta, np.zeros(j - i), (np.full(j - i, 0.75) if dynamics is None else dynamics)


def plan(rows, seconds, config, owners, player=True):
    """Validate note rows and resolve strings, slurs, portamento, strokes, and envelopes."""
    c = config
    P, table = c["player"], c["player"]["table"]
    n = round(seconds * 48000)
    opens = c["strings"]["open_midi"]
    end = np.zeros(N_STRINGS)
    last_pitch_end = np.array(opens, dtype=float)
    last_was_bowed = np.zeros(N_STRINGS, dtype=bool)
    directions = np.ones(N_STRINGS)
    bow, stroke_start = 1.0, -1.0
    assignment, notes = [], []
    rng = np.random.default_rng(c["engine"]["seed"])
    ordered = sorted(rows, key=lambda r: r["time"])

    planned_end = np.zeros(N_STRINGS)
    planned_strings = []
    for row in ordered:
        b0 = float(row.get("bend", 0.0))
        if not math.isfinite(b0) or not -24.0 <= b0 <= 24.0:
            raise ValueError("bend must be finite and in -24..24 semitones")
        b_vals = [b0]
        b_init = b0
        for dt, control, value in row.get("controls", []):
            if control == "bend":
                if not np.isfinite(dt + value) or not -24.0 <= value <= 24.0:
                    raise ValueError("invalid bend control")
                if dt == 0:
                    b_init = float(value)
                b_vals.append(float(value))
        p_start = row["pitch"] + b_init
        p_min = row["pitch"] + min(b_vals)
        p_max = row["pitch"] + max(b_vals)
        micro_or_bent = abs(row["pitch"] - round(row["pitch"])) > 1e-6 or any(v != 0.0 for v in b_vals)
        micro_down = math.ceil(row["pitch"]) - row["pitch"]
        slack = min(3.0, max(0.75, -min(b_vals) + micro_down)) if micro_or_bent else 0.0
        s = _assign_note_string(
            p_start, p_min, p_max, c, row.get("string"),
            np.where(planned_end > row["time"] + 1e-6)[0], slack=slack,
        )
        planned_strings.append(s)
        planned_end[s] = row["off"]

    seg_end = np.zeros(N_STRINGS)
    meta = []
    for row, s in zip(ordered, planned_strings):
        style = row.get("bow_style", "normal")
        played = bool(row.get("player", player)) and style != "raw"
        pizz = bool(row.get("pizz", False))
        slur = not pizz and bool(row.get("slur", False)) and seg_end[s] > 0 and abs(seg_end[s] - row["time"]) <= 0.015
        crossing = not pizz and bool(row.get("slur", False)) and not slur and any(
            k != s and seg_end[k] > 0 and abs(seg_end[k] - row["time"]) <= 0.015 for k in range(N_STRINGS)
        )
        stroke = float(row.get("stroke_seconds", P["stroke_seconds"]))
        if stroke and not 0.3 <= stroke <= 20.0:
            raise ValueError("stroke_seconds must be 0 or 0.3..20")
        if not pizz:
            seg_end[s] = row["off"]
        meta.append((played and not pizz, slur, crossing, stroke))

    use_bow_timeline = any(bowed and stroke > 0 for bowed, _, _, stroke in meta)
    explicit_turns, global_turns = [], []
    if use_bow_timeline:
        onsets = []
        for row, (bowed, slur, crossing, _) in zip(ordered, meta):
            if bowed and not slur and not crossing:
                if not onsets or row["time"] - onsets[-1] > 0.015:
                    onsets.append(row["time"])
        for idx_o, t0 in enumerate(onsets):
            if idx_o > 0:
                explicit_turns.append(t0)
                global_turns.append(t0)
            t_next = onsets[idx_o + 1] if idx_o + 1 < len(onsets) else None
            turning_rows = [
                (r, st) for r, (bowed, _, _, st) in zip(ordered, meta)
                if bowed and st > 0 and r["off"] > t0 + 1e-6 and (t_next is None or r["time"] < t_next - 1e-6)
            ]
            if not turning_rows:
                continue
            max_off = max(r["off"] for r, _ in turning_rows)
            span_end = min(max_off, t_next) if t_next is not None else max_off
            stroke_len = next((st for r, st in turning_rows if abs(r["time"] - t0) <= 0.015), turning_rows[0][1])
            if stroke_len > 0 and span_end - t0 > stroke_len * 0.3:
                count = max(64, int(2 * max(1.0, span_end - t0) / stroke_len) + 16)
                lengths = np.random.default_rng([c["engine"]["seed"], 7919, round(t0 * 48000)]).lognormal(0.0, 0.15, count) * stroke_len
                global_turns.extend(float(t0 + x) for x in np.cumsum(lengths) if t0 + x < span_end - 0.3 * stroke_len)
        global_turns.sort()

    def bow_dir_at(t):
        return -1.0 if sum(turn <= t + 1e-6 for turn in global_turns) % 2 == 0 else 1.0

    slur_starts = [(row["time"], s) for row, s in zip(ordered, planned_strings) if row.get("slur", False)]
    following = [None] * len(ordered)
    next_on_string = {}
    for j in range(len(ordered) - 1, -1, -1):
        s = planned_strings[j]
        following[j] = next_on_string.get(s)
        next_on_string[s] = ordered[j]

    allowed = {
        "time", "off", "pitch", "velocity", "owner", "string", "slur", "force", "speed", "position",
        "vibrato", "vibrato_delay", "vibrato_rate", "slide", "slide_seconds", "portamento", "controls",
        "player", "bow_style", "phrase_end", "grit", "pizz", "dynamics", "stroke_seconds", "bend",
    }

    for row_index, row in enumerate(ordered):
        if set(row) - allowed:
            raise ValueError(f"unknown rababa note keys: {set(row) - allowed}")
        if any(not np.isfinite(row[k]) for k in ("time", "off", "pitch", "velocity")) or not 0 <= row["time"] < row["off"] <= seconds or not 1 <= row["velocity"] <= 127:
            raise ValueError("invalid note duration/pitch/velocity")
        owner = row.get("owner", 0)
        if type(owner) is not int or not 0 <= owner < owners:
            raise ValueError("invalid owner")
        s = planned_strings[row_index]
        on, off = round(row["time"] * 48000), round(row["off"] * 48000)
        if off - on < 1:
            raise ValueError("note shorter than one sample")
        pizz = bool(row.get("pizz", False))
        slur = not pizz and bool(row.get("slur", False)) and end[s] > 0 and abs(end[s] - row["time"]) <= 0.015
        crossing = not pizz and bool(row.get("slur", False)) and not slur and any(
            k != s and end[k] > 0 and abs(end[k] - row["time"]) <= 0.015 for k in range(N_STRINGS)
        )
        joined = not pizz and not slur and not crossing and end[s] > 0 and abs(end[s] - row["time"]) <= 0.015
        if use_bow_timeline:
            directions[s] = bow_dir_at(row["time"])
        elif crossing:
            directions[s] = bow
        elif not slur:
            if abs(stroke_start - row["time"]) > 0.015:
                bow, stroke_start = -bow, row["time"]
            directions[s] = bow

        bend0 = float(row.get("bend", 0.0))
        bend_init = bend0
        bend_vals = [bend0]
        for dt, control, value in row.get("controls", []):
            if control == "bend":
                if dt == 0:
                    bend_init = float(value)
                bend_vals.append(float(value))
        pitch_start = row["pitch"] + bend_init
        has_bend = any(v != 0.0 for v in bend_vals)
        micro_down = math.ceil(row["pitch"]) - row["pitch"]
        slack = min(3.0, max(0.75, -min(bend_vals) + micro_down)) if (abs(row["pitch"] - round(row["pitch"])) > 1e-6 or has_bend) else 0.0

        assignment.append({"time": row["time"], "pitch": pitch_start, "string": s + 1, "owner": owner, "slur": slur, "crossing": crossing})
        style = row.get("bow_style", "normal")
        if style not in ("normal", "surface", "crunch", "raw"):
            raise ValueError("bow_style must be normal, surface, crunch or raw")
        played = bool(row.get("player", player)) and style != "raw"
        gest = c.get("gesture") or {}
        g_vib_cents = float(gest.get("vibrato_cents", P["vibrato_cents"]))
        g_vib_delay = float(gest.get("vibrato_delay_s", P["vibrato_delay"]))
        g_vib_ramp = float(gest.get("vibrato_ramp_s", P["vibrato_ramp"]))
        g_vib_rate = float(gest.get("vibrato_rate", P["vibrato_rate"]))
        g_dyn_force = float(gest.get("dynamics_force", P["dynamics_force"]))
        vibrato = float(row.get("vibrato", g_vib_cents if played and not pizz and (off - on > round(P["vibrato_after"] * 48000) or "vibrato_cents" in gest) else 0.0))
        vibrato_delay = float(row.get("vibrato_delay", g_vib_delay))
        vibrato_rate = float(row.get("vibrato_rate", g_vib_rate))
        if not 0 <= vibrato_delay <= 2.0 or not 3.5 <= vibrato_rate <= 8.5:
            raise ValueError("vibrato delay 0..2 seconds and rate 3.5..8.5 Hz")

        slide = float(row.get("slide", 0.0))
        slide_s = float(row.get("slide_seconds", P["portamento_ms"] * 1e-3))
        if row.get("portamento", False) and slide == 0.0 and not pizz and last_was_bowed[s] and end[s] > 0 and 0.0 <= row["time"] - end[s] <= 0.06:
            delta = float(np.clip(last_pitch_end[s] - pitch_start, -4.0, 4.0))
            if pitch_start + delta < opens[s] - slack:
                delta = (opens[s] - slack) - pitch_start
            slide = delta
        if not 0 <= vibrato <= 45 or not -4.0 <= slide <= 4.0 or not 0.01 <= slide_s <= 1.0:
            raise ValueError("vibrato 0..45 cents; slide -4..4 semitones, 0.01..1 seconds")
        if pitch_start + slide < opens[s] - slack:
            raise ValueError("slide starts below open string")
        if abs(pitch_start - opens[s]) < 0.01 and not has_bend:
            vibrato = 0.0

        base = row["pitch"] + (fiddle_player.intonation(table, pitch_start) if played and not pizz else 0.0)
        f = row.get("force", c["bow"]["force"] * max(0.08, c["strings"]["impedance"][s]) / 0.08)
        v = row.get("speed", c["bow"]["speed"])
        grit = float(row.get("grit", 0.35))
        if not 0 <= grit <= 1:
            raise ValueError("grit 0..1")
        noise_scale, position_scale = grit_controls(grit)
        pos = row.get("position", P["pluck_position"] if pizz else c["bow"]["position"] * (position_scale if played else 1.0))
        if not np.isfinite(f + v + pos) or not 0.002 <= f <= 1.0 or not 0.01 <= v <= 0.5 or not 0.04 <= pos <= 0.3:
            raise ValueError("bow force 0.002..1 N, speed 0.01..0.5 m/s, position 0.04..0.3")

        events = []
        for dt, control, value in row.get("controls", []):
            if not np.isfinite(dt + value) or not 0 <= dt <= row["off"] - row["time"]:
                raise ValueError("invalid control time")
            if not (control == "force" and 0.002 <= value <= 1.0
                    or control == "speed" and 0.01 <= value <= 0.5
                    or control == "position" and 0.04 <= value <= 0.3
                    or control == "dynamics" and 0.0 <= value <= 1.0
                    or control == "bend" and -24.0 <= value <= 24.0):
                raise ValueError("invalid continuous bow control")
            events.append((min(off, on + round(dt * 48000)), control, value))
        manual_force = "force" in row or any(control == "force" for _, control, _ in events)
        dynamics = row.get("dynamics")
        if dynamics is not None and not 0 <= dynamics <= 1:
            raise ValueError("dynamics 0..1")

        assignment[-1].update(off=row["off"], adaptive=played and style == "normal" and not manual_force and not pizz)
        next_row = following[row_index]
        phrase_end = bool(row.get("phrase_end", next_row is None or next_row["time"] > row["off"] + 0.25))
        continued = bool(next_row and next_row.get("slur", False) and abs(next_row["time"] - row["off"]) <= 0.015)
        handed = bool(next_row and not continued and abs(next_row["time"] - row["off"]) <= 0.015)
        rolled = not continued and any(k != s and abs(t0 - row["off"]) <= 0.015 for t0, k in slur_starts)
        strokes = []
        if use_bow_timeline and played and not pizz:
            source_turns = global_turns if meta[row_index][3] > 0 else explicit_turns
            strokes = [turn - row["time"] for turn in source_turns if row["time"] + 1e-6 < turn < row["off"] - 1e-6]

        connected_in, connected_out = played and joined, played and handed
        attack = 0.008 if crossing else 0.015 if connected_in else max(c["bow"]["attack_seconds"], 0.035) if played else c["bow"]["attack_seconds"]
        bite = c["bow"].get("bite_seconds")
        if bite is not None:
            bite = 0.008 if crossing else min(bite, attack)
        change = 0.008 if rolled else 0.010 if connected_out else max(c["bow"]["change_seconds"], 0.025) if played else c["bow"]["change_seconds"]

        note = dict(
            string=s, on=on, off=off, duration=row["off"] - row["time"], pitch=row["pitch"], base=base,
            bend=bend0, slide=slide, slide_seconds=slide_s, vibrato=vibrato, vibrato_delay=vibrato_delay,
            vibrato_rate=vibrato_rate, phase=rng.uniform(-0.1, 0.1), force=f, speed=v, position=pos,
            direction=directions[s], controls=events, played=played, style=style,
            manual_force=manual_force, phrase_end=phrase_end, slur=slur, continued=continued,
            attack=attack, bite=bite, change=change, impedance=c["strings"]["impedance"][s],
            ratio=fiddle_player.force_ratio(table, pitch_start), vibrato_ramp=g_vib_ramp, pizz=pizz,
            pluck_seconds=P["pluck_seconds"], pluck_release_ratio=P["pluck_release_ratio"],
            pluck_lowpass_hz=P["pluck_lowpass_hz"], pluck_force=P["pluck_force"], dynamics=dynamics,
            dynamics_speed=P["dynamics_speed"], dynamics_position=P["dynamics_position"],
            dynamics_force=g_dyn_force, gesture=c.get("gesture"), strokes=strokes, change_dip=P["change_dip"],
        )
        pitch_end, force_end, speed_end, _, _, _ = _curves(note, off - 1, off)
        release = max(0.18, c["strings"]["release_seconds"]) if played else c["strings"]["release_seconds"]
        ring = 0.045 if played else 0.0
        stopped = abs(pitch_start - opens[s]) > 0.01 or has_bend
        note.update(
            pitch_end=pitch_end[0], force_end=force_end[0], speed_end=speed_end[0],
            gap_end=min(n, round(next_row["time"] * 48000)) if continued else off,
            ring_end=off + round(ring * 48000), tail=min(n, off + round((ring + release) * 48000)),
            damping=float(np.exp(-math.log(1000.0) / (release * (440.0 * 2.0 ** ((pitch_end[0] - 69.0) / 12.0))))) if stopped else 1.0,
            owner=owner, intensity=(row["velocity"] / 90.0) ** 1.2, grain=noise_scale,
            sway=noise_scale * (fiddle_player.steadiness(table, pitch_start) if played else 1.0),
        )
        if not pizz:
            end[s] = row["off"]
            last_pitch_end[s] = float(pitch_end[0])
            last_was_bowed[s] = True
        else:
            last_was_bowed[s] = False
        notes.append(note)
    return notes, assignment


def _fill(notes, a, b, c):
    m = b - a
    p = np.repeat(np.asarray(c["strings"]["open_midi"], float)[:, None], m, axis=1)
    force, speed, excite = np.zeros((N_STRINGS, m)), np.zeros((N_STRINGS, m)), np.zeros((N_STRINGS, m))
    beta = np.full((N_STRINGS, m), c["bow"]["position"])
    damping = np.ones((N_STRINGS, m))
    attribution = np.zeros((N_STRINGS, m), dtype=np.int32)
    intensity, grain, sway = np.ones((N_STRINGS, m)), np.ones((N_STRINGS, m)), np.ones((N_STRINGS, m))
    dyn_lane = np.full((N_STRINGS, m), 0.75)

    def put(x, s, i, j, value):
        i, j = max(i, a), min(j, b)
        if i < j:
            x[s, i - a:j - a] = value

    for note in notes:
        if note["on"] >= b:
            break
        s, on, off = note["string"], note["on"], note["off"]
        i, j = max(on, a), min(off, b)
        put(beta, s, on, b, note["position"])
        if i < j:
            p[s, i - a:j - a], force[s, i - a:j - a], speed[s, i - a:j - a], beta[s, i - a:j - a], excite[s, i - a:j - a], dyn_lane[s, i - a:j - a] = _curves(note, i, j)
        put(p, s, off, b, note["pitch_end"])
        put(force, s, off, note["gap_end"], note["force_end"])
        put(speed, s, off, note["gap_end"], note["speed_end"])
        put(damping, s, on, note["ring_end"], 1.0)
        put(damping, s, note["ring_end"], note["tail"], note["damping"])
        put(p, s, note["tail"], b, c["strings"]["open_midi"][s])
        put(attribution, s, on, b, note["owner"])
        put(intensity, s, on, b, note["intensity"])
        put(grain, s, on, b, note["grain"])
        put(sway, s, on, b, note["sway"])
        if note["pizz"]:
            put(dyn_lane, s, on, b, -1.0)
    return p, force, speed, beta, damping, attribution, intensity, grain, sway, excite, dyn_lane


class _Controls:
    """Streaming control signals for both strings across block boundaries."""

    def __init__(self, notes, config, noise=True):
        self.notes, self.c, self.noise = notes, config, noise
        self.state = {k: np.zeros((N_STRINGS, 1)) for k in ("intensity", "force", "speed")}
        if noise:
            seed, b = config["engine"]["seed"], config["bow"]
            self.grain = [_Noise([seed, 911, s], float(b["roughness_hz"]), "lowpass") for s in range(N_STRINGS)]
            self.sway = [[_Noise([seed, 1213, k, s], tuple(b["wobble_hz"]), "bandpass") for s in range(N_STRINGS)] for k in (0, 1)]
            if config["player"]["drift"]:
                self.drift = [[_Noise([seed, 1409, k, s], tuple(config["player"]["drift_hz"]), "bandpass") for s in range(N_STRINGS)] for k in (0, 1, 2)]

    def __call__(self, a, b):
        p, force, speed, beta, damping, attribution, intensity, grain, sway, excite, dyn_lane = _fill(self.notes, a, b, self.c)
        smooth = math.exp(-1.0 / 240.0)
        intensity, self.state["intensity"] = lfilter([1.0 - smooth], [1.0, -smooth], intensity, axis=-1, zi=self.state["intensity"])
        pole = math.exp(-1.0 / (0.002 * 48000.0))
        force, self.state["force"] = lfilter([1.0 - pole], [1.0, -pole], force, axis=-1, zi=self.state["force"])
        speed, self.state["speed"] = lfilter([1.0 - pole], [1.0, -pole], speed, axis=-1, zi=self.state["speed"])
        rough = np.zeros_like(force)
        if self.noise:
            bow = self.c["bow"]
            arm, hand = np.ones_like(force), np.ones_like(force)
            for s in range(N_STRINGS):
                moving = (force[s] > 1e-5) & (np.abs(speed[s]) > 1e-4)
                rough[s] = np.clip(bow["roughness"] * grain[s] * self.grain[s](b - a), -0.5, 0.5) * moving
                arm[s] = 1.0 + np.clip(bow["speed_wobble"] * np.sqrt(sway[s]) * self.sway[0][s](b - a), -0.5, 0.5)
                hand[s] = 1.0 + np.clip(bow["pressure_wobble"] * np.sqrt(sway[s]) * self.sway[1][s](b - a), -0.5, 0.5)
            force, speed = force * arm * hand, speed * arm
            drift = self.c["player"]["drift"]
            if drift:
                for s in range(N_STRINGS):
                    beta[s] = np.clip(beta[s] * np.exp(drift * self.drift[0][s](b - a)), 0.04, 0.3)
                    force[s] *= np.exp(drift * self.drift[1][s](b - a))
                    speed[s] *= np.exp(drift * self.drift[2][s](b - a))
        return dict(
            pitch=p, force=force, speed=speed, beta=beta, damping=damping, roughness=rough,
            attribution=attribution, intensity=intensity, excite=excite, dynamics=dyn_lane,
        )


def controls(rows, seconds, config, owners, player=True):
    """Smoothed control signals over a whole render without bow noise."""
    notes, assignment = plan(rows, seconds, config, owners, player)
    k = _Controls(notes, config, noise=False)(0, round(seconds * 48000))
    return (*(k[name] for name in ("pitch", "force", "speed", "beta", "damping", "attribution", "intensity")), assignment)


class _Queue:
    def __init__(self, shape, dtype=float):
        self.data = np.zeros(tuple(shape) + (0,), dtype)

    def put(self, x):
        self.data = np.concatenate([self.data, x], axis=-1)

    def take(self, k):
        x, self.data = self.data[..., :k], self.data[..., k:]
        return x

    def __len__(self):
        return self.data.shape[-1]


class _Decimator:
    def __init__(self, rows):
        self.delay = 10 * OVERSAMPLE
        self.h = firwin(2 * self.delay + 1, 1.0 / OVERSAMPLE, window=("kaiser", 5.0))
        self.state = np.zeros((rows, len(self.h) - 1))
        self.count = 0

    def __call__(self, x):
        y, self.state = lfilter(self.h, 1, x, axis=-1, zi=self.state)
        first = max(0, self.delay - self.count)
        first += (self.delay - self.count - first) % OVERSAMPLE
        self.count += x.shape[-1]
        return y[:, first::OVERSAMPLE]

    def flush(self):
        return self(np.zeros((self.state.shape[0], self.delay)))


HELMHOLTZ_FACTORS = (0.6, 0.75, 0.88, 1.0, 1.15, 1.33, 1.6)
BLOCK_SECONDS = 2.0
PREVIEW_SECONDS = 2.0


def _spans(assignment, total, adaptive, piece):
    boundaries = sorted({0, total, *(min(total, round(r[k] * RATE)) for r in assignment for k in ("time", "off"))})
    rows = [(round(r["time"] * RATE), round(r["off"] * RATE), r) for r in assignment if r["adaptive"]] if adaptive else []
    for on, off in zip(boundaries[:-1], boundaries[1:]):
        active = [r for a, b, r in rows if a <= on < b] if off - on >= 0.1 * RATE else []
        start = on
        if active:
            start = min(off, on + round(PREVIEW_SECONDS * RATE))
            yield on, start, active, True, off
        for begin in range(start, off, piece):
            yield begin, min(off, begin + piece), active, False, off


def _choose_force(x, force, active, parameters, state, decisions, on, off):
    n = force.shape[1]
    factors = []

    def attempt(s, factor):
        trial = force.copy()
        trial[s] = np.clip(trial[s] * factor, 0.0, 1.0)
        return trial, _kernel(x[0], trial, x[2], x[3], x[4], x[5], x[6], *parameters, state)[1]

    for row in active:
        s = row["string"] - 1
        best, candidates = None, []
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            attempts = list(pool.map(lambda factor: attempt(s, factor), HELMHOLTZ_FACTORS))
        for factor, (trial, adhered) in zip(HELMHOLTZ_FACTORS, attempts):
            checks = [
                helmholtz(adhered[s, round(a * n):round(b * n)], x[0][s, round(a * n):round(b * n)], RATE)
                for a, b in ((0.3, 0.6), (0.65, 0.94))
            ]
            score = helmholtz_score(checks) - 0.5 * abs(math.log(factor))
            candidates.append(dict(factor=factor, score=score, checks=checks))
            if best is None or score > best[0]:
                best = score, trial, factor
        force = best[1]
        factors.append((s, best[2]))
        decisions.append(dict(time=on / RATE, off=off / RATE, string=s + 1, pitch=row["pitch"], factor=best[2], candidates=candidates))
    return factors


def render(rows, seconds, owners=1, config=None, diagnostics=False, player=True, noise=True, feedback=True,
           trace=None, channels=2, block_seconds=BLOCK_SECONDS):
    """Render rababa note rows to per-owner audio `(owners, samples, channels)` (or `(owners, samples)` if `channels=1`)."""
    c = copy.deepcopy(config or load_config())
    if not math.isfinite(seconds) or seconds <= 0 or type(owners) is not int or owners < 1 or channels not in (1, 2):
        raise ValueError("invalid duration, owners or channels")
    trace = diagnostics if trace is None else trace
    notes, assignment = plan(rows, seconds, c, owners, player)
    n = round(seconds * 48000)
    block = max(1, round(block_seconds * 48000))
    source = _Controls(notes, c, noise)
    bank, phase, low = _loss(json.dumps(c["strings"], sort_keys=True))
    parameters = (
        bank, phase, low, np.array(c["strings"]["impedance"]), c["strings"]["dispersion"], c["strings"]["coupling"],
        c["bow"]["mu_static"], c["bow"]["mu_dynamic"], c["bow"]["stribeck_velocity"],
        c["bow"].get("friction", "hyperbolic") == "hyperbolic", float(RATE),
    )

    inputs = _Queue((7, N_STRINGS))
    weights = _Queue((N_STRINGS,))
    places = _Queue((N_STRINGS,), np.int32)
    bridge = _Queue((N_STRINGS,))
    dyn_q = _Queue((N_STRINGS,))
    force_q = _Queue((N_STRINGS,))
    speed_q = _Queue((N_STRINGS,))

    decimate = _Decimator(N_STRINGS)
    radiate = _SkinBody(c, (N_STRINGS, 1))
    rosin_bed = _RosinBed(c, enabled=noise)
    ribbon_hz = float(c["bow"].get("ribbon_hz", 0.0))
    ribbon_dyn = float(c["bow"].get("ribbon_dynamics", 0.0))
    ribbon_state = np.zeros(N_STRINGS)

    mono = np.zeros((owners, n))
    traced = {k: [] for k in ("bridge", "stick", "force", "speed", "pitch", "roughness")}
    produced = done = 0
    peak = 0.0
    state = None
    decisions = []

    def emit(final=False):
        nonlocal done, peak, ribbon_state
        if len(bridge) < block and not (final and len(bridge)):
            return
        raw = bridge.take(len(bridge))
        k = raw.shape[1]
        dyn_k = dyn_q.take(k)
        frc_k = force_q.take(k)
        spd_k = speed_q.take(k)
        if ribbon_hz > 0.0:
            fc = np.clip(ribbon_hz * np.exp(ribbon_dyn * (np.maximum(dyn_k, 0.0) - 0.75)), 350.0, 20000.0)
            poles = np.where(dyn_k >= 0.0, np.exp(-2.0 * math.pi * fc / 48000.0), 0.0)
            raw, ribbon_state = _ribbon_smooth(raw, poles, ribbon_state)
        raw = raw + rosin_bed(frc_k, spd_k, dyn_k)
        if trace:
            traced["bridge"].append(raw)
        tones = radiate(raw * weights.take(k))
        attribution = places.take(k)
        for owner in range(owners):
            mono[owner, done:done + k] = np.sum(tones * (attribution == owner), axis=0) * c["engine"]["output_gain"]
        peak = np.maximum(peak, np.max(np.abs(mono[:, done:done + k]), initial=0.0))
        done += k

    factors = []
    for on, off, active, first, end in _spans(assignment, n * OVERSAMPLE, player and feedback and c["player"]["preview"], block * OVERSAMPLE):
        while on + len(inputs) < off:
            k_ctrl = source(produced, min(n, produced + block))
            held = np.repeat(
                np.stack([k_ctrl[name] for name in ("pitch", "force", "speed", "beta", "damping", "roughness", "excite")]),
                OVERSAMPLE, axis=2,
            )
            held[4] **= 1.0 / OVERSAMPLE
            inputs.put(held)
            weights.put(k_ctrl["intensity"])
            places.put(k_ctrl["attribution"])
            dyn_q.put(k_ctrl["dynamics"])
            if trace:
                for name in ("speed", "pitch", "roughness"):
                    traced[name].append(k_ctrl[name])
            produced = min(n, produced + block)
        x = inputs.take(off - on)
        if active and first:
            factors = _choose_force(x, x[1].copy(), active, parameters, state, decisions, on, end)
        force = x[1]
        if active:
            force = force.copy()
            for s, factor in factors:
                force[s] = np.clip(force[s] * factor, 0.0, 1.0)
        result, adhered, state = _kernel(x[0], force, x[2], x[3], x[4], x[5], x[6], *parameters, state)
        # Queue 48 kHz committed bow force & speed aligned with decimated bridge samples.
        start_phase = (-on) % OVERSAMPLE
        force_q.put(force[:, start_phase::OVERSAMPLE])
        speed_q.put(x[2][:, start_phase::OVERSAMPLE])
        if trace:
            traced["stick"].append(adhered)
            traced["force"].append(force)
        bridge.put(decimate(result))
        emit()

    if n:
        bridge.put(decimate.flush()[:, :n - done - len(bridge)])
        emit(final=True)
    mono /= math.sqrt(2.0)
    if not peak / math.sqrt(2.0) < 0.98:
        raise ValueError("nonfinite or clipping output: reduce preset output_gain")
    audio = mono if channels == 1 else np.repeat(mono[:, :, None], 2, axis=2)
    if not diagnostics:
        return audio
    details = {"assignment": assignment, "player_decisions": decisions}
    if trace:
        joined = {k: np.concatenate(v, axis=1) if v else np.zeros((N_STRINGS, 0)) for k, v in traced.items()}
        joined["stick"] = joined["stick"][:, ::OVERSAMPLE].astype(np.uint8)
        joined["force"] = joined["force"][:, ::OVERSAMPLE]
        details.update(joined)
    return audio, details
