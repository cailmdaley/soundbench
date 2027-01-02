"""Nubian kisir / tanbura and Egyptian simsimiyya skin-headed lyre physical model.

Traveling-wave string loops couple through a shared bridge port to a circular
Bessel-mode stretched animal-skin membrane drumhead and shallow bowl Helmholtz
cavity. An envelope-relative soft-knee grazing contact at the bridge produces
the signature Nubian tanbura/kisir shimmer, and blocked-string sweeps model the
rhythmic Nubian strum-and-block groove.

Grazing-bridge soft-knee overhang and skin-slap transient ideas draw on
`blood-sound` (MIT License, Anomaly); all code and DSP are written natively for
Soundbench's 48 kHz Numba waveguide engine.
"""
from __future__ import annotations

from functools import lru_cache
import json
import math

import numpy as np
from numba import njit
from scipy.signal import lfilter
from scipy.special import jn_zeros, jv

from soundbench.scripts.models.string_loss import PITCHES, TAPS, design_loss
from soundbench.scripts.paths import preset_path, read_preset

SR = 48000
MEMBRANE_KEYS = {
    "fundamental_hz",
    "bridge_radius",
    "max_hz",
    "t60_fundamental",
    "damping_exponent",
    "weight_tilt",
}


def default_config_path(preset=None):
    return preset_path("kisir", preset)


def membrane_modes(head, radius_m=0.115):
    """Bridge-driven, radiating modes of a circular stretched animal-skin head.

    f_mn = f1 * j_mn / j_01 for zeros j_mn of J_m, with bridge drive
    |J_m(j_mn * r) / J_{m+1}(j_mn)| and multipole radiation efficiency
    eta_m = (ka)^(2m) / (1 + (ka)^(2m)). Default radius 0.115 m matches a
    ~23 cm Nubian kisir bowl resonator.
    """
    j01 = jn_zeros(0, 1)[0]
    ceiling = min(2.0 * head["max_hz"], (head["max_hz"] + 24000.0) / 2.0)
    limit = ceiling / head["fundamental_hz"]
    zero_limit = limit * j01
    radial_count = math.ceil(zero_limit / math.pi + 1)
    modes = []
    for m in range(math.ceil(zero_limit)):
        zeros = jn_zeros(m, radial_count) / j01
        if zeros[0] > limit:
            break
        for ratio, zero in zip(zeros, zeros * j01):
            if ratio > limit:
                break
            frequency = head["fundamental_hz"] * ratio
            ka = 2.0 * math.pi * frequency * radius_m / 343.0
            radiation = 1.0 if m == 0 else math.exp(-0.5 * np.logaddexp(0.0, -2.0 * m * math.log(max(ka, 1e-12))))
            drive = abs(jv(m, zero * head["bridge_radius"]) / jv(m + 1, zero))
            taper = (
                1.0
                if frequency <= head["max_hz"]
                else 0.5 * (1.0 + math.cos(math.pi * (frequency - head["max_hz"]) / (ceiling - head["max_hz"])))
            )
            weight = drive * radiation * (ratio ** head["weight_tilt"]) * taper
            modes.append(
                (
                    float(ratio),
                    float(weight),
                    float(head["t60_fundamental"] * (ratio ** -head["damping_exponent"])),
                )
            )
    modes.sort()
    fundamental_weight = modes[0][1]
    return (
        [r for r, _, _ in modes],
        [w / fundamental_weight for _, w, _ in modes],
        [t for _, _, t in modes],
    )


def _expand_per_string(values, count, name):
    arr = list(values)
    if len(arr) == count:
        return arr
    if len(arr) == 1:
        return arr * count
    raise ValueError(f"{name} needs {count} entries (got {len(arr)})")


def load_config(path=None):
    config = read_preset(default_config_path() if path is None else path)
    head = config.get("head", {})
    if isinstance(head, dict) and set(head) == MEMBRANE_KEYS:
        if not (
            0 < head["bridge_radius"] < 1
            and 0 < head["fundamental_hz"] < head["max_hz"] < 24000
            and head["t60_fundamental"] > 0
            and head["damping_exponent"] >= 0
        ):
            raise ValueError("invalid membrane head parameters")
        ratios, weights, t60 = membrane_modes(head)
        config["head"] = {
            "fundamental_hz": head["fundamental_hz"],
            "ratios": ratios,
            "weights": weights,
            "t60_seconds": t60,
        }
    schema = {
        "engine": "sample_rate seed tail_seconds output_gain silence_threshold",
        "strings": "open_midi max_stop t60 loss_mix dispersion release_seconds choke_seconds mute_t60 pitch_smoothing_ms",
        "excitation": "pluck_position position_jitter pick_ms lowpass_hz velocity_corner_exponent velocity_amplitude_exponent upstroke_position_scale upstroke_brightness_scale skin_thump_gain skin_thump_hz skin_thump_ms muted_gain",
        "head": "fundamental_hz ratios weights t60_seconds",
        "bowl": "frequency_hz t60_seconds weight",
        "bridge": "coupling head_feedback",
        "buzz": "amount threshold knee frequency_hz q low_string_bias",
        "pickups": "head string",
    }
    if set(config) != set(schema):
        raise ValueError(f"model tables must be {sorted(schema)}, got {sorted(config)}")
    optional_map = {
        "engine": {"peak_knee", "peak_ceiling"},
        "strings": {
            "decay_hz",
            "decay_t60",
            "polarization_mix",
            "polarization_rate",
            "polarization_cents",
            "dispersion_stages",
        },
        "excitation": {
            "exponential_pick",
            "pick_ms_strings",
            "lowpass_hz_strings",
            "pluck_position_strings",
            "fractional_pluck",
        },
    }
    for name, keys in schema.items():
        optional = optional_map.get(name, set())
        if (
            not isinstance(config[name], dict)
            or not set(keys.split()) <= set(config[name])
            or set(config[name]) - set(keys.split()) - optional
        ):
            raise ValueError(f"{name} parameters must be {keys}")
    for group_name, group in config.items():
        for key, value in group.items():
            if group_name == "excitation" and key == "fractional_pluck" and type(value) is bool:
                continue
            values = np.asarray(value).ravel().tolist() if isinstance(value, list) else [value]
            if not all(type(v) in (int, float) and math.isfinite(v) for v in values):
                raise ValueError(f"model parameters must be finite numbers ({group_name}.{key})")
    s, e, h, b, p, bz = (config[k] for k in ("strings", "excitation", "head", "bridge", "bowl", "buzz"))
    if config["engine"]["sample_rate"] != SR:
        raise ValueError("kisir uses 48000 Hz")
    n_strings = len(s["open_midi"])
    if not 3 <= n_strings <= 12:
        raise ValueError("kisir supports 3..12 strings")
    if any(not 21 <= float(x) <= 96 for x in s["open_midi"]):
        raise ValueError("open_midi pitches must be in 21..96")
    if not isinstance(s["max_stop"], int) or not 0 <= s["max_stop"] <= 36:
        raise ValueError("max_stop must be an integer in 0..36")
    for key in ("t60", "loss_mix", "dispersion"):
        if len(s[key]) != n_strings:
            raise ValueError(f"strings.{key} needs {n_strings} values")
    if any(not 0 <= x <= 0.5 for x in s["loss_mix"]):
        raise ValueError("loss_mix must be 0..0.5")
    if any(not -0.5 <= x <= 0 for x in s["dispersion"]):
        raise ValueError("dispersion must be -0.5..0")
    if ("decay_hz" in s) != ("decay_t60" in s):
        raise ValueError("decay_hz and decay_t60 must be supplied together")
    if "decay_hz" in s:
        hz, times = np.asarray(s["decay_hz"]), np.asarray(s["decay_t60"])
        if (
            hz.ndim != 1
            or len(hz) < 2
            or hz[0] <= 0
            or hz[-1] > 24000
            or np.any(np.diff(hz) <= 0)
            or times.shape != (n_strings, len(hz))
            or np.any(times <= 0)
        ):
            raise ValueError("invalid per-string decay curve")
    polar = {"polarization_mix", "polarization_rate", "polarization_cents"}
    if polar & set(s):
        if not polar <= set(s) or "decay_hz" not in s:
            raise ValueError("polarization requires all three arrays and a decay curve")
        if (
            any(np.shape(s[k]) != (n_strings,) for k in polar)
            or any(not 0 <= x <= 0.5 for x in s["polarization_mix"])
            or any(x <= 0 for x in s["polarization_rate"])
            or any(abs(x) > 25 for x in s["polarization_cents"])
        ):
            raise ValueError("invalid polarization parameters")
    if "dispersion_stages" in s:
        stages = np.asarray(s["dispersion_stages"])
        if "decay_hz" not in s or stages.shape != (n_strings, 3) or np.any(stages < -0.98) or np.any(stages > 0):
            raise ValueError("dispersion_stages needs N rows of three coefficients in -0.98..0")
    for key, low, high in [
        ("pick_ms_strings", 0, 5),
        ("lowpass_hz_strings", 0, 24000),
        ("pluck_position_strings", 0, 0.5),
    ]:
        if key in e and (np.shape(e[key]) != (n_strings,) or any(not low < x < high for x in e[key])):
            raise ValueError(f"invalid excitation.{key}")
    if e.get("exponential_pick", 0) not in (0, 1):
        raise ValueError("exponential_pick must be 0 or 1")
    if not 0 <= b["coupling"] <= 0.1 or not 0 <= b["head_feedback"] <= 0.01:
        raise ValueError("bridge coupling must be 0..0.1, feedback 0..0.01")
    if not (0 <= bz["amount"] <= 1.0 and 0 <= bz["threshold"] <= 1.0 and 0.01 <= bz["knee"] <= 2.0):
        raise ValueError("invalid buzz amount/threshold/knee")
    if not (400 <= bz["frequency_hz"] <= 12000 and 0.3 <= bz["q"] <= 12.0 and 0 <= bz["low_string_bias"] <= 3.0):
        raise ValueError("invalid buzz frequency/q/bias")
    if not 0 < e["pluck_position"] < 0.5 or not 0 <= e["position_jitter"] < 1:
        raise ValueError("invalid pluck position/jitter")
    if len(h["ratios"]) != len(h["weights"]) or len(h["ratios"]) != len(h["t60_seconds"]):
        raise ValueError("head modal arrays must have equal lengths")
    if any(h["fundamental_hz"] * r >= 24000 for r in h["ratios"]):
        raise ValueError("head modes must be below Nyquist")
    for value in [
        *s["t60"],
        *h["t60_seconds"],
        p["t60_seconds"],
        s["release_seconds"],
        s["choke_seconds"],
        s["mute_t60"],
        s["pitch_smoothing_ms"],
        e["pick_ms"],
        e["lowpass_hz"],
        e["skin_thump_hz"],
        e["skin_thump_ms"],
    ]:
        if value <= 0:
            raise ValueError("time constants and frequencies must be positive")
    if sum(h["weights"]) <= 0 or any(x < 0 for x in h["weights"]) or p["weight"] < 0:
        raise ValueError("modal weights must be nonnegative and nonzero")
    if not 0 < p["frequency_hz"] < 24000:
        raise ValueError("invalid bowl frequency")
    if any(e[k] < 0 for k in ("skin_thump_gain", "muted_gain")):
        raise ValueError("excitation gains must be nonnegative")
    if any(v < 0 for v in config["pickups"].values()):
        raise ValueError("pickup gains must be nonnegative")
    engine = config["engine"]
    if ("peak_knee" in engine) != ("peak_ceiling" in engine):
        raise ValueError("peak_knee and peak_ceiling must be supplied together")
    if "peak_ceiling" in engine and not 0 < engine["peak_knee"] < engine["peak_ceiling"] < 1:
        raise ValueError("require 0 < peak_knee < peak_ceiling < 1")
    if not 0 <= engine["tail_seconds"] <= 30 or not isinstance(engine["seed"], int) or engine["seed"] < 0:
        raise ValueError("invalid tail_seconds or seed")
    if not 1e-200 <= engine["silence_threshold"] <= 1e-8 or engine["output_gain"] <= 0:
        raise ValueError("invalid silence threshold/output gain")
    return config


def loss_bank(strings):
    """Build or fetch cached contractive 65-tap FIR loss bank for arbitrary string count."""
    keys = ("decay_hz", "decay_t60", "polarization_rate")
    return _loss_bank(json.dumps({k: strings[k] for k in keys if k in strings}))


@lru_cache(maxsize=16)
def _loss_bank(serialized):
    strings = json.loads(serialized)
    frequency = np.array(strings["decay_hz"], dtype=np.float64)
    rates = np.log(1000.0) / np.array(strings["decay_t60"], dtype=np.float64)
    n_strings = rates.shape[0]
    has_pol = "polarization_rate" in strings
    multipliers = strings.get("polarization_rate", [1.0] * n_strings)
    lanes = 2 * n_strings if has_pol else n_strings
    bank = np.empty((lanes, len(PITCHES), TAPS), dtype=np.float64)
    min_rate = np.log(1000.0) / 3.0
    for lane in range(lanes):
        s = lane % n_strings
        mult = multipliers[s] if lane >= n_strings else 1.0
        for i, pitch in enumerate(PITCHES):
            f0 = 440.0 * 2.0 ** ((pitch - 69.0) / 12.0)
            bank[lane, i] = design_loss(frequency, np.maximum(rates[s] * mult, min_rate), f0)
    return bank


def assign_string(pitch, config, explicit=None, *, sounding=None, started=None):
    """Assign a MIDI pitch (possibly fractional) to a physical lyre string.

    Open-string matches (within 0.65 st) are preferred. Negative bends up to
    2.5 semitones below an open string are permitted so quarter-tone half-flats
    and pitchwheel dips below the lowest open string remain playable.
    """
    opens = config["strings"]["open_midi"]
    n_strings = len(opens)
    max_stop = config["strings"]["max_stop"]
    if explicit is not None:
        idx = explicit - 1
        if not 0 <= idx < n_strings:
            raise ValueError(f"string numbers are 1..{n_strings}, got {explicit}")
        if not -2.5 <= pitch - opens[idx] <= max_stop:
            raise ValueError(f"pitch {pitch:.2f} out of range on kisir string {explicit} (open {opens[idx]})")
        return idx

    # Prefer exact open-string matches first (including quarter-tone inflections).
    open_hits = [i for i in range(n_strings) if abs(pitch - opens[i]) <= 0.65]
    if open_hits:
        free_open = [i for i in open_hits if sounding is None or not sounding[i]]
        if free_open:
            return min(free_open, key=lambda i: (abs(pitch - opens[i]), i))
        return min(open_hits, key=lambda i: (abs(pitch - opens[i]), started[i] if started else 0.0, i))

    playable = [i for i in range(n_strings) if -2.5 <= pitch - opens[i] <= max_stop]
    if not playable:
        # Clamp softly onto the nearest string if still within physical waveguide bounds (MIDI 24..104).
        if 24.0 <= pitch <= 104.0:
            playable = [min(range(n_strings), key=lambda i: abs(pitch - opens[i]))]
        else:
            raise ValueError(f"MIDI {pitch:.2f} outside playable kisir range")

    free = [i for i in playable if sounding is None or not sounding[i]]
    if free:
        return min(
            free,
            key=lambda i: (
                0 if pitch >= opens[i] - 0.1 else 1,
                abs(pitch - opens[i]),
                i,
            ),
        )
    return min(playable, key=lambda i: (started[i] if started else 0.0, abs(pitch - opens[i]), i))


def modal_coefficients(config):
    """Force-to-velocity modal coefficients for the skin drumhead and bowl cavity."""
    sr = config["engine"]["sample_rate"]
    h, p = config["head"], config["bowl"]
    frequencies = np.array([h["fundamental_hz"] * r for r in h["ratios"]] + [p["frequency_hz"]], dtype=np.float64)
    times = np.array(h["t60_seconds"] + [p["t60_seconds"]], dtype=np.float64)
    radii = np.exp(-np.log(1000.0) / (sr * times))
    angles = 2.0 * np.pi * frequencies / sr
    fundamental_weight = h["weights"][int(np.argmin(h["ratios"]))]
    if fundamental_weight <= 0:
        raise ValueError("head fundamental must have nonzero weight")
    weights = 0.03931491719806966 * np.array(
        [w / fundamental_weight for w in h["weights"]] + [p["weight"]], dtype=np.float64
    )
    reference_time = 0.12
    modal_in = 0.5 * (times / reference_time) * (1.0 - radii) * np.abs(1.0 - radii * np.exp(-2j * angles))
    return 2.0 * radii * np.cos(angles), radii ** 2, modal_in, weights


def _bandpass_biquad(freq_hz, q, sr=SR):
    """Constant-0-dB-peak-gain RBJ bandpass coefficients (b0, b1, b2, a1, a2)."""
    w0 = 2.0 * math.pi * min(max(freq_hz, 40.0), sr * 0.45) / sr
    alpha = math.sin(w0) / (2.0 * max(q, 0.2))
    a0 = 1.0 + alpha
    return (
        alpha / a0,
        0.0,
        -alpha / a0,
        (-2.0 * math.cos(w0)) / a0,
        (1.0 - alpha) / a0,
    )


@njit(cache=True)
def _coefficients(pitch, sr, mix, dispersion, t60):
    p = min(115.0, max(12.0, pitch))
    f = 440.0 * 2.0 ** ((p - 69.0) / 12.0)
    w = 2.0 * math.pi * f / sr
    loss_phase = math.atan2(mix * math.sin(w), 1.0 - mix + mix * math.cos(w))
    disp_phase = 2.0 * math.atan((1.0 - dispersion) / (1.0 + dispersion) * math.tan(w / 2.0))
    delay = sr / f - (loss_phase + disp_phase) / w
    if delay < 1.5:
        delay = 1.5
    integer = int(math.floor(delay - 0.5))
    fractional_phase = w * (delay - integer)
    t, u = math.tan(w / 2.0), math.tan(fractional_phase / 2.0)
    a = (t - u) / (t + u)
    gain = math.exp(-math.log(1000.0) / (t60 * f))
    return integer, a, gain


@njit(cache=True)
def _rich_coefficients(pitch, sr, dispersion, bank, lane, stages):
    p = min(115.0, max(12.0, pitch))
    index = min(len(bank[0]) - 2, max(0, int(math.floor(p - 21.0))))
    fraction = min(1.0, max(0.0, p - 21.0 - index))
    h = bank[lane, index] * (1.0 - fraction) + bank[lane, index + 1] * fraction
    f = 440.0 * 2.0 ** ((p - 69.0) / 12.0)
    w = 2.0 * math.pi * f / sr
    real, imag = 0.0, 0.0
    for k in range(len(h)):
        real += h[k] * math.cos(w * k)
        imag -= h[k] * math.sin(w * k)
    phase = -math.atan2(imag, real)
    phase += 2.0 * math.atan((1.0 - dispersion) / (1.0 + dispersion) * math.tan(w / 2.0))
    for k in range(3):
        c = stages[k]
        phase += 2.0 * math.atan((1.0 - c) / (1.0 + c) * math.tan(w / 2.0))
    delay = sr / f - phase / w
    if delay < 1.5:
        delay = 1.5
    integer = int(math.floor(delay - 0.5))
    t, u = math.tan(w / 2.0), math.tan(w * (delay - integer) / 2.0)
    return integer, (t - u) / (t + u), h


@njit(cache=True)
def _render(
    events,
    pulses,
    thump_buf,
    samples,
    owners_count,
    sr,
    opens,
    t60,
    mix,
    dispersion,
    release,
    choke,
    mute_t60,
    smoothing,
    coupling,
    feedback,
    modal_c,
    modal_r2,
    modal_in,
    modal_weights,
    head_pickup,
    string_pickup,
    output_gain,
    threshold,
    bank,
    stages,
    fractional_pluck,
    buzz_amount,
    buzz_thresh,
    buzz_knee,
    buzz_bp,
    lane_buzz_weights,
):
    min_pitch = min(float(np.min(opens)) - 4.0, 24.0)
    for i in range(len(events)):
        ek = int(events[i, 1])
        if (ek == 0 or ek == 2 or ek == 6) and events[i, 4] < min_pitch:
            min_pitch = max(12.0, events[i, 4])
    size = int(sr / (440.0 * 2.0 ** ((min_pitch - 69.0) / 12.0))) + 192
    lanes = len(opens)
    rich = bank.shape[1] > 0
    filters = np.zeros((lanes, 65))
    history = np.zeros((lanes, 65))
    stage_x = np.zeros((lanes, 3))
    stage_y = np.zeros((lanes, 3))
    delay = np.zeros((lanes, size))
    injection = np.zeros((lanes, size))
    ap_y = np.zeros(lanes)
    disp_x = np.zeros(lanes)
    disp_y = np.zeros(lanes)
    loss_prev = np.zeros(lanes)
    pitch = opens.copy()
    start_pitch = opens.copy()
    target = opens.copy()
    ramp_start = np.zeros(lanes)
    ramp_length = np.ones(lanes)
    shape = np.zeros(lanes)
    owner = np.zeros(lanes, np.int64)
    token = np.full(lanes, -1, np.int64)
    extra_loss = np.ones(lanes)
    lane_buzz = np.ones(lanes)
    ints = np.zeros(lanes, np.int64)
    aps = np.zeros(lanes)
    gains = np.zeros(lanes)
    for s in range(lanes):
        ints[s], aps[s], gains[s] = _coefficients(pitch[s], sr, mix[s], dispersion[s], t60[s])
        if rich:
            ints[s], aps[s], filters[s] = _rich_coefficients(pitch[s], sr, dispersion[s], bank, s, stages[s])

    modes = len(modal_c)
    y1 = np.zeros((owners_count, modes))
    y2 = np.zeros((owners_count, modes))
    out = np.zeros((owners_count, samples))
    forces = np.zeros(owners_count)
    buzz_forces = np.zeros(owners_count)
    waves = np.zeros(lanes)

    # Envelope-relative grazing bridge buzz state per owner.
    buzz_env = np.zeros(owners_count)
    bp_x1 = np.zeros(owners_count)
    bp_x2 = np.zeros(owners_count)
    bp_y1 = np.zeros(owners_count)
    bp_y2 = np.zeros(owners_count)
    b0, b1, b2, a1, a2 = buzz_bp[0], buzz_bp[1], buzz_bp[2], buzz_bp[3], buzz_bp[4]
    env_att = 1.0 - math.exp(-1.0 / (0.004 * sr))
    env_rel = 1.0 - math.exp(-1.0 / (0.045 * sr))

    head_previous = 0.0
    event_index = 0
    for n in range(samples):
        pos = n % size
        while event_index < len(events) and events[event_index, 0] <= n:
            ev = events[event_index]
            kind = int(ev[1])
            s = int(ev[2])
            if kind == 0 or kind == 6:
                # Fresh open pluck (0) or left-hand blocked strum hit (6).
                delay[s, :] = 0.0
                history[s, :] = 0.0
                stage_x[s, :] = 0.0
                stage_y[s, :] = 0.0
                injection[s, :] = 0.0
                ap_y[s] = disp_x[s] = disp_y[s] = loss_prev[s] = 0.0
                pitch[s] = start_pitch[s] = target[s] = ev[4]
                ramp_length[s] = 1.0
                ramp_start[s] = n
                ints[s], aps[s], gains[s] = _coefficients(pitch[s], sr, mix[s], dispersion[s], t60[s])
                if rich:
                    ints[s], aps[s], filters[s] = _rich_coefficients(pitch[s], sr, dispersion[s], bank, s, stages[s])
                owner[s] = int(ev[3])
                token[s] = int(ev[10])
                lane_buzz[s] = ev[11]
                if kind == 6:
                    mt = ev[9] if ev[9] > 0.0 else mute_t60
                    f_now = 440.0 * 2.0 ** ((pitch[s] - 69.0) / 12.0)
                    extra_loss[s] = max(1e-12, math.exp(-math.log(1000.0) / (mt * f_now)))
                else:
                    extra_loss[s] = 1.0
                travel = max(1.0, ev[8] * sr / (440.0 * 2.0 ** ((ev[4] - 69.0) / 12.0)))
                comb = int(travel)
                fraction = travel - comb if fractional_pluck else 0.0
                for j in range(pulses.shape[1]):
                    pj = pulses[event_index, j]
                    if pj == 0.0:
                        continue
                    injection[s, (pos + j) % size] += pj
                    injection[s, (pos + j + comb) % size] -= pj
                    if fractional_pluck and fraction > 0.0:
                        injection[s, (pos + j + comb + 1) % size] -= pj * fraction
                        injection[s, (pos + j + comb) % size] += pj * fraction
            elif kind == 1:
                if token[s] == int(ev[10]):
                    rt = ev[9] if ev[9] > 0.0 else release
                    f_now = 440.0 * 2.0 ** ((pitch[s] - 69.0) / 12.0)
                    extra_loss[s] = max(1e-12, math.exp(-math.log(1000.0) / (rt * f_now)))
            elif kind == 2:
                if token[s] == int(ev[10]):
                    start_pitch[s], target[s] = pitch[s], ev[4]
                    ramp_start[s], ramp_length[s], shape[s] = n, max(1.0, ev[6]), ev[7]
            elif kind == 5:
                if token[s] == int(ev[10]) and owner[s] == int(ev[3]):
                    ct = ev[9] if ev[9] > 0.0 else choke
                    f_now = 440.0 * 2.0 ** ((pitch[s] - 69.0) / 12.0)
                    extra_loss[s] = max(1e-12, math.exp(-math.log(1000.0) / (ct * f_now)))
            event_index += 1

        common = 0.0
        for s in range(lanes):
            frac = min(1.0, (n - ramp_start[s]) / ramp_length[s])
            if shape[s] == 1.0:
                frac = frac * frac * (3.0 - 2.0 * frac)
            desired = start_pitch[s] + frac * (target[s] - start_pitch[s])
            new_pitch = pitch[s] + smoothing * (desired - pitch[s])
            if abs(new_pitch - pitch[s]) > 1e-10:
                pitch[s] = new_pitch
                ints[s], aps[s], gains[s] = _coefficients(pitch[s], sr, mix[s], dispersion[s], t60[s])
                if rich:
                    ints[s], aps[s], filters[s] = _rich_coefficients(pitch[s], sr, dispersion[s], bank, s, stages[s])
            read = (pos - ints[s]) % size
            x = delay[s, read]
            y = aps[s] * x + delay[s, (read - 1) % size] - aps[s] * ap_y[s]
            ap_y[s] = y
            d = dispersion[s] * y + disp_x[s] - dispersion[s] * disp_y[s]
            disp_x[s], disp_y[s] = y, d
            v = ((1.0 - mix[s]) * d + mix[s] * loss_prev[s]) * gains[s] * extra_loss[s]
            loss_prev[s] = d
            if rich:
                for stage in range(3):
                    filtered = stages[s, stage] * d + stage_x[s, stage] - stages[s, stage] * stage_y[s, stage]
                    stage_x[s, stage] = d if abs(d) >= threshold else 0.0
                    stage_y[s, stage] = filtered if abs(filtered) >= threshold else 0.0
                    d = stage_y[s, stage]
                history[s, n % 65] = d if abs(d) >= threshold else 0.0
                v = 0.0
                for k in range(65):
                    v += filters[s, k] * history[s, (n - k) % 65]
                v *= extra_loss[s]
            if abs(ap_y[s]) < threshold:
                ap_y[s] = 0.0
            if abs(disp_x[s]) < threshold:
                disp_x[s] = 0.0
            if abs(disp_y[s]) < threshold:
                disp_y[s] = 0.0
            if abs(loss_prev[s]) < threshold:
                loss_prev[s] = 0.0
            waves[s] = v
            common += v / lanes

        forces[:] = 0.0
        buzz_forces[:] = 0.0
        for s in range(lanes):
            drive = injection[s, pos]
            injection[s, pos] = 0.0
            v = (1.0 - coupling - feedback) * waves[s] + coupling * common + feedback * head_previous
            delay[s, pos] = v + drive
            if abs(delay[s, pos]) < threshold:
                delay[s, pos] = 0.0
            sig = waves[s] + drive
            o = owner[s]
            forces[o] += sig
            if buzz_amount > 0.0:
                buzz_forces[o] += sig * lane_buzz_weights[s] * lane_buzz[s]

        head_previous = 0.0
        for o in range(owners_count):
            f_in = forces[o] + thump_buf[o, n]
            if buzz_amount > 0.0:
                bf = buzz_forces[o]
                mag = abs(bf)
                coef = env_att if mag > buzz_env[o] else env_rel
                buzz_env[o] += coef * (mag - buzz_env[o])
                if buzz_env[o] < threshold:
                    buzz_env[o] = 0.0
                env_now = buzz_env[o]
                thr = buzz_thresh * env_now + 1e-6
                ov = bf - thr
                graze = (ov * ov) / (ov + buzz_knee * env_now + 1e-9) if ov > 0.0 else 0.0
                bp = b0 * graze + b1 * bp_x1[o] + b2 * bp_x2[o] - a1 * bp_y1[o] - a2 * bp_y2[o]
                if abs(bp) < threshold:
                    bp = 0.0
                bp_x2[o], bp_x1[o] = bp_x1[o], graze
                bp_y2[o], bp_y1[o] = bp_y1[o], bp
                f_in += buzz_amount * bp

            head = 0.0
            for m in range(modes):
                y = modal_c[m] * y1[o, m] - modal_r2[m] * y2[o, m] + modal_in[m] * f_in
                if abs(y) < threshold:
                    y = 0.0
                y2[o, m], y1[o, m] = y1[o, m], y
                head += modal_weights[m] * y
            head_previous += head
            out[o, n] = output_gain * (head_pickup * head + string_pickup * f_in)
            if abs(out[o, n]) < threshold:
                out[o, n] = 0.0
    return out


@njit(cache=True)
def _output_guard(audio, knee, ceiling):
    """Odd, continuously differentiable peak protection, linear below the knee."""
    width = ceiling - knee
    for o in range(len(audio)):
        for n in range(audio.shape[1]):
            x = audio[o, n]
            if x > knee:
                audio[o, n] = knee + width * math.tanh((x - knee) / width)
            elif x < -knee:
                audio[o, n] = -knee - width * math.tanh((-x - knee) / width)
    return audio


def note(on, off, pitch, velocity, string, token, *, owner=0, direction="down", let_ring=False, buzz_scale=1.0):
    """Build pluck + release event rows (times in seconds, 1-based string)."""
    if direction not in ("down", "up"):
        raise ValueError("direction must be 'down' or 'up'")
    rows = [
        [round(on * SR), 0, string - 1, owner, float(pitch), int(velocity), 0, int(direction == "up"), 0.0, 0.0, int(token), float(buzz_scale)]
    ]
    if not let_ring and off > on:
        rows.append([round(off * SR), 1, string - 1, owner, 0.0, 0, 0, 0, 0.0, 0.0, int(token), 1.0])
    return rows


def strum_block(
    on,
    off,
    pitches,
    config,
    *,
    velocity=85,
    direction="down",
    strum_ms=16.0,
    token=0,
    owner=0,
    let_ring=False,
    buzz_scale=1.0,
):
    """Nubian strum-and-block sweep across all strings.

    The plectrum sweeps across every physical string: strings carrying `pitches`
    ring freely while all other strings are damped by the left hand (kind 6),
    producing the rhythmic skin-thump + pentatonic ring groove.
    """
    if direction not in ("down", "up"):
        raise ValueError("direction must be 'down' or 'up'")
    opens = config["strings"]["open_midi"]
    n_strings = len(opens)
    sounding_map = {}
    used = [False] * n_strings
    for p in pitches:
        s = assign_string(float(p), config, sounding=used)
        used[s] = True
        sounding_map[s] = float(p)
    order = list(range(n_strings)) if direction == "down" else list(range(n_strings - 1, -1, -1))
    step = (float(strum_ms) * 1e-3) / max(n_strings - 1, 1)
    rows = []
    for k, s in enumerate(order):
        t = on + k * step
        tok = int(token) + k
        if s in sounding_map:
            rows.extend(
                note(
                    t,
                    max(off, t + 0.04),
                    sounding_map[s],
                    velocity,
                    s + 1,
                    tok,
                    owner=owner,
                    direction=direction,
                    let_ring=let_ring,
                    buzz_scale=buzz_scale,
                )
            )
        else:
            # Left-hand blocked string: damped percussive sweep + skin thump.
            rows.append(
                [
                    round(t * SR),
                    6,
                    s,
                    owner,
                    float(opens[s]),
                    int(velocity),
                    0,
                    int(direction == "up"),
                    0.0,
                    0.0,
                    tok,
                    float(buzz_scale) * 0.4,
                ]
            )
    return rows


def chuck(on, config, *, velocity=80, direction="down", strum_ms=14.0, token=0, owner=0):
    """All-strings-blocked percussive chuck + skin-head thump."""
    return strum_block(on, on + 0.05, [], config, velocity=velocity, direction=direction, strum_ms=strum_ms, token=token, owner=owner)


def render(events, seconds, owners=1, config=None):
    """Render kisir/simsimiyya events to `(owners, samples)` 48 kHz mono float64 stems.

    Event columns (12):
      0: sample, 1: kind (0 pluck, 1 release, 2 ramp, 5 choke, 6 muted strum, 7 skin tap),
      2: string (0..N-1), 3: owner, 4: pitch (float MIDI), 5: velocity (1..127),
      6: duration_samples, 7: shape/direction (0 down/linear, 1 up/ease),
      8: pluck_position (0 -> preset), 9: T60 override (0 -> preset),
      10: unique token, 11: buzz_scale (default 1.0 if omitted via 11-col input).
    """
    c = config or load_config()
    sr = c["engine"]["sample_rate"]
    e, s, b, bz = (c[k] for k in ("excitation", "strings", "bridge", "buzz"))
    opens = np.array(s["open_midi"], dtype=np.float64)
    n_strings = len(opens)
    samples = max(1, round(seconds * sr))

    raw_events = np.asarray(events, dtype=np.float64)
    if raw_events.size == 0:
        rows = np.zeros((0, 12), dtype=np.float64)
    elif raw_events.ndim == 2 and raw_events.shape[1] == 11:
        rows = np.column_stack((raw_events, np.ones(len(raw_events), dtype=np.float64)))
    else:
        rows = raw_events.reshape(-1, 12)
    if len(rows):
        rows = rows[np.argsort(rows[:, 0], kind="stable")].copy()

    pulse_size = 512 if e.get("exponential_pick", 0) else (math.ceil(sr * e["pick_ms"] / 1000.0) + 64)
    pulses = np.zeros((len(rows), pulse_size), dtype=np.float64)
    thump_buf = np.zeros((owners, samples), dtype=np.float64)

    # Pre-build normalized skin-thump impulse template.
    thump_len = max(16, int(round(sr * (e["skin_thump_ms"] * 6.0) / 1000.0)))
    t_thump = np.arange(thump_len, dtype=np.float64) / sr
    tau_thump = max(e["skin_thump_ms"] / 1000.0, 1e-4)
    thump_wave = np.sin(2.0 * np.pi * e["skin_thump_hz"] * t_thump) * np.exp(-t_thump / tau_thump)
    thump_wave *= 1.0 - np.exp(-t_thump / 0.0006)
    thump_norm = float(np.max(np.abs(thump_wave)))
    if thump_norm > 0:
        thump_wave /= thump_norm

    pos_strings = e.get("pluck_position_strings", [e["pluck_position"]] * n_strings)
    pick_strings = e.get("pick_ms_strings", [e["pick_ms"]] * n_strings)
    lp_strings = e.get("lowpass_hz_strings", [e["lowpass_hz"]] * n_strings)

    for i, row in enumerate(rows):
        kind = int(row[1])
        if kind not in (0, 6, 7):
            continue
        string = int(row[2])
        owner_i = int(row[3])
        vel = max(1.0, min(127.0, float(row[5]))) / 127.0
        amp = vel ** e["velocity_amplitude_exponent"]
        up = int(row[7]) == 1

        if kind in (6, 7) and e["skin_thump_gain"] > 0.0:
            start = int(row[0])
            if 0 <= start < samples and 0 <= owner_i < owners:
                end = min(samples, start + thump_len)
                # Slightly softer per-string thump when sweeping all blocked strings.
                scale = e["skin_thump_gain"] * amp * (0.45 if kind == 6 else 1.0)
                thump_buf[owner_i, start:end] += scale * thump_wave[: end - start]
        if kind == 7:
            continue

        rng = np.random.default_rng(np.random.SeedSequence([c["engine"]["seed"], int(row[10]), string, owner_i]))
        position = row[8] if row[8] > 0.0 else pos_strings[string]
        if up:
            position = min(0.48, max(0.02, position * e["upstroke_position_scale"]))
        row[8] = min(0.48, max(0.02, position * rng.uniform(1.0 - e["position_jitter"], 1.0 + e["position_jitter"])))

        pick_ms = pick_strings[string]
        corner = lp_strings[string] * (e["upstroke_brightness_scale"] if up else 1.0)
        if kind == 6:
            amp *= e["muted_gain"]
            corner *= 0.80
        cutoff = min(20000.0, corner * (max(vel, 0.01) ** e["velocity_corner_exponent"]))
        alpha = 1.0 - math.exp(-2.0 * math.pi * cutoff / sr)
        force = np.zeros(pulse_size, dtype=np.float64)
        if e.get("exponential_pick", 0):
            pole = math.exp(-2.0 / (sr * pick_ms / 1000.0))
            force[:] = (1.0 - pole) * (pole ** np.arange(pulse_size))
        else:
            length = max(2, round(sr * pick_ms / 1000.0))
            pulse = np.sin(np.pi * (np.arange(length) + 0.5) / length)
            pulse /= pulse.sum()
            force[:length] = pulse
        pulses[i] = amp * lfilter([alpha], [1.0, -(1.0 - alpha)], force)

        # Subtle skin-bridge tap even on loud open plucks.
        if kind == 0 and e["skin_thump_gain"] > 0.0 and vel > 0.35:
            start = int(row[0])
            if 0 <= start < samples and 0 <= owner_i < owners:
                end = min(samples, start + thump_len)
                thump_buf[owner_i, start:end] += 0.14 * e["skin_thump_gain"] * (vel ** 2) * thump_wave[: end - start]

    modal_c, modal_r2, modal_in, weights = modal_coefficients(c)
    times = np.array(s["t60"], dtype=np.float64)
    mixes = np.array(s["loss_mix"], dtype=np.float64)
    dispersions = np.array(s["dispersion"], dtype=np.float64)
    bank = np.empty((n_strings, 0, TAPS), dtype=np.float64)
    lane_buzz_weights = np.array(
        [1.0 + bz["low_string_bias"] * (1.0 - j / max(n_strings - 1, 1)) for j in range(n_strings)],
        dtype=np.float64,
    )

    if "decay_hz" in s:
        bank = loss_bank(s)
        if "polarization_mix" in s:
            second = rows.copy()
            second[:, 2] += n_strings
            cents = np.array(s["polarization_cents"], dtype=np.float64)
            pol_mix = np.array(s["polarization_mix"], dtype=np.float64)
            str_idx = rows[:, 2].astype(int)
            second[:, 4] += cents[str_idx] / 100.0
            w2 = pol_mix[str_idx]
            pulses = np.concatenate((pulses * (1.0 - w2[:, None]), pulses * w2[:, None]))
            rows = np.concatenate((rows, second))
            order = np.argsort(rows[:, 0], kind="stable")
            rows, pulses = rows[order], pulses[order]
            opens = np.r_[opens, opens + cents / 100.0]
            times = np.tile(times, 2)
            mixes = np.tile(mixes, 2)
            dispersions = np.tile(dispersions, 2)
            lane_buzz_weights = np.tile(lane_buzz_weights, 2)

    stages = np.array(s.get("dispersion_stages", [[0.0, 0.0, 0.0]] * n_strings), dtype=np.float64)
    if len(opens) == 2 * n_strings:
        stages = np.tile(stages, (2, 1))

    buzz_bp = np.array(_bandpass_biquad(bz["frequency_hz"], bz["q"], sr), dtype=np.float64)
    audio = _render(
        rows,
        pulses,
        thump_buf,
        samples,
        owners,
        sr,
        opens,
        times,
        mixes,
        dispersions,
        float(s["release_seconds"]),
        float(s["choke_seconds"]),
        float(s["mute_t60"]),
        1.0 - math.exp(-1.0 / (s["pitch_smoothing_ms"] * sr / 1000.0)),
        float(b["coupling"]),
        float(b["head_feedback"]),
        modal_c,
        modal_r2,
        modal_in,
        weights,
        float(c["pickups"]["head"]),
        float(c["pickups"]["string"]),
        float(c["engine"]["output_gain"]),
        float(c["engine"]["silence_threshold"]),
        bank,
        stages,
        bool(e.get("fractional_pluck", False)),
        float(bz["amount"]),
        float(bz["threshold"]),
        float(bz["knee"]),
        buzz_bp,
        lane_buzz_weights,
    )
    if "peak_ceiling" in c["engine"]:
        return _output_guard(audio, float(c["engine"]["peak_knee"]), float(c["engine"]["peak_ceiling"]))
    return audio
