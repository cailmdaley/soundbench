"""Triple-course nylon/PVDF plucked zither with stretched-skin bridge bay and trapezoidal soundbox.

Each sounding course runs three independent coupled traveling-wave loops with
contractive 33-tap minimum-phase FIR loop loss, two-stage allpass dispersion,
and fundamental-compensated Thiran fractional delay across the full qanun
compass (G2..G6, MIDI 43..91, plus continuous microtonal mandal/pitchwheel
offsets). Finger-ring risha excitation models alternating right/left-hand
asymmetry, staggered triple-course sweep crossing, fractional pluck-point comb,
and dual attack transients (stretched skin-bridge snap and horn plectrum click)
driving a coupled 24-mode skin-bridge + trapezoidal wooden soundbox resonator
bank.

Acoustic concepts for interleaved skin-bridge + trapezoidal box modes,
taut-parchment compliance, and dual skin-snap / plectrum-click attack
transients draw on Anomaly's `blood-sound` (MIT License, 2026); all synthesis
and fitting code here is original to Soundbench. No samples enter synthesis.
"""
from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
from numba import njit
from scipy.signal import lfilter

from soundbench.scripts.models.banjo import _output_guard
from soundbench.scripts.paths import preset_path, read_preset

SR = 48000
ROOT = Path(__file__).resolve().parents[2]
CONFIG = preset_path("qanun")

TAPS = 33
MIN_PITCH = 38.0
MAX_PITCH = 96.0
PITCH_GRID = np.arange(38.0, 98.0, 1.0)
MAX_COURSES = 32
PULSE_LEN = 512
MIN_DECAY_RATE = math.log(1000.0) / 7.5
DC_HP_HZ = 15.0


def _design_loss_33(decay_hz: np.ndarray, rates: np.ndarray, f0: float, taps: int = TAPS, fs: int = SR) -> np.ndarray:
    """Contractive 33-tap minimum-phase FIR loop loss matching the JAX twin."""
    grid = np.linspace(0.0, fs / 2.0, 257)
    log_hz = np.log(np.asarray(decay_hz, dtype=np.float64))
    rate = np.interp(np.log(np.maximum(grid, 1.0)), log_hz, np.asarray(rates, dtype=np.float64))
    rate = np.maximum(rate, MIN_DECAY_RATE)
    target = np.exp(-2.0 * rate / max(float(f0), 20.0))
    center = taps - 1
    n_lin = 2 * taps - 1
    spectrum = target * np.exp(-2j * np.pi * grid * center / fs)
    linear = np.fft.irfft(spectrum, 512)[:n_lin] * np.hamming(n_lin)
    n_cep = 16384
    spec_c = np.fft.fft(linear, n_cep)
    mag = np.sqrt(spec_c.real * spec_c.real + spec_c.imag * spec_c.imag + 1e-18)
    log_m = 0.5 * np.log(mag + 1e-7 * np.min(mag))
    cep = np.fft.ifft(log_m).real
    causal = np.concatenate((
        np.ones(1),
        np.full(n_cep // 2 - 1, 2.0),
        np.ones(1),
        np.zeros(n_cep // 2 - 1),
    ))
    h = np.fft.ifft(np.exp(np.fft.fft(cep * causal))).real[:taps]
    resp = np.abs(np.fft.fft(h, n_cep))
    bound = float(np.max(resp)) + (math.pi / n_cep) * float(np.sum(np.arange(taps) * np.abs(h)))
    if bound >= 1.0 - 1e-7:
        h = h * ((1.0 - 1e-7) / bound)
    return np.asarray(h, dtype=np.float64)


def load_config(path=CONFIG) -> dict:
    """Load and validate a qanun TOML preset."""
    c = read_preset(path)
    expected = {"engine", "strings", "excitation", "skin_bridge", "soundbox"}
    if set(c) != expected:
        raise ValueError(f"qanun preset must contain tables {sorted(expected)}, got {sorted(c)}")
    for tname, table in c.items():
        if not isinstance(table, dict):
            raise ValueError(f"{tname} must be a table")
        for key, val in table.items():
            if not np.all(np.isfinite(np.asarray(val, dtype=float))):
                raise ValueError(f"{tname}.{key} must contain finite numbers")

    e = c["engine"]
    s = c["strings"]
    x = c["excitation"]
    sb = c["skin_bridge"]
    bx = c["soundbox"]

    if e["sample_rate"] != SR or e["output_gain"] <= 0 or not 0.0 <= e["tail_seconds"] <= 15.0:
        raise ValueError("invalid engine configuration")
    if not isinstance(e["seed"], int) or e["seed"] < 0 or not 0.0 < e["silence_threshold"] <= 1e-8:
        raise ValueError("invalid seed or silence_threshold")

    reg = np.asarray(s["register_midi"], dtype=float)
    n_reg = len(reg)
    if reg.ndim != 1 or n_reg < 2 or np.any(np.diff(reg) <= 0):
        raise ValueError("strings.register_midi must be strictly increasing with >=2 anchors")
    hz = np.asarray(s["decay_hz"], dtype=float)
    t60 = np.asarray(s["decay_t60"], dtype=float)
    if hz.ndim != 1 or len(hz) < 2 or hz[0] <= 0 or hz[-1] > SR / 2 or np.any(np.diff(hz) <= 0):
        raise ValueError("invalid strings.decay_hz")
    if t60.shape != (n_reg, len(hz)) or np.any(t60 <= 0):
        raise ValueError(f"strings.decay_t60 must have shape ({n_reg}, {len(hz)}) with positive values")
    stages = np.asarray(s["dispersion_stages"], dtype=float)
    if stages.shape != (n_reg, 2) or np.any(stages < -0.92) or np.any(stages > 0.0):
        raise ValueError(f"strings.dispersion_stages must have shape ({n_reg}, 2) in [-0.92, 0]")
    if np.shape(s["course_detune_cents"]) != (3,) or any(abs(v) > 20.0 for v in s["course_detune_cents"]):
        raise ValueError("strings.course_detune_cents needs 3 values in [-20, 20]")
    if np.shape(s["course_weights"]) != (3,) or any(v <= 0 for v in s["course_weights"]):
        raise ValueError("strings.course_weights needs 3 positive values")
    if np.shape(s["course_decay_rates"]) != (3,) or any(not 0.3 <= v <= 3.0 for v in s["course_decay_rates"]):
        raise ValueError("strings.course_decay_rates needs 3 values in [0.3, 3.0]")
    if not 0.0 <= s.get("detune_register_taper", 0.35) <= 1.0:
        raise ValueError("strings.detune_register_taper must be in [0, 1]")
    rel_hz = np.asarray(s["release_hz"], dtype=float)
    rel_t60 = np.asarray(s["release_t60"], dtype=float)
    if len(rel_hz) != len(rel_t60) or len(rel_hz) < 2 or np.any(np.diff(rel_hz) <= 0) or np.any(rel_hz <= 0) or np.any(rel_t60 < 0.005):
        raise ValueError("invalid strings release curve")
    if min(s["pitch_smoothing_ms"], s["damping_glide_ms"]) <= 0 or s["choke_seconds"] < 0.005:
        raise ValueError("invalid smoothing or choke_seconds")

    for key, lo, hi in (("pick_ms", 0.02, 5.0), ("lowpass_hz", 200.0, 22000.0), ("position", 0.02, 0.48)):
        arr = np.asarray(x[key], dtype=float)
        if arr.shape != (n_reg,) or np.any(arr < lo) or np.any(arr > hi):
            raise ValueError(f"excitation.{key} must have length {n_reg} in [{lo}, {hi}]")
    if not 0.0 <= x["pluck_comb"] <= 1.0 or not 0.0 <= x["position_jitter"] < 0.4:
        raise ValueError("invalid excitation.pluck_comb or position_jitter")
    if not 0.0 <= x["course_delay_ms"] <= 4.0 or not 0.0 <= x["course_position_spread"] <= 0.08:
        raise ValueError("invalid course_delay_ms or course_position_spread")
    if not 0.0 < x["contact_ms"] <= 6.0 or not 0.0 <= x["restrike_keep"] <= 1.0:
        raise ValueError("invalid contact_ms or restrike_keep")
    if x["velocity_exponent"] <= 0 or x["velocity_corner_exponent"] < 0:
        raise ValueError("invalid velocity exponents")
    if not 0.4 <= x["hand_brightness_ratio"] <= 1.5 or abs(x["hand_position_offset"]) > 0.12:
        raise ValueError("invalid hand asymmetry parameters")
    for prefix in ("skin_snap", "pick_click"):
        if not 50.0 <= x[f"{prefix}_hz"] <= 18000.0 or not 0.0004 <= x[f"{prefix}_t60"] <= 0.12 or x[f"{prefix}_gain"] < 0.0:
            raise ValueError(f"invalid excitation.{prefix}_* parameters")

    for tbl_name, tbl in (("skin_bridge", sb), ("soundbox", bx)):
        mf = np.asarray(tbl["frequency_hz"], dtype=float)
        mt = np.asarray(tbl["t60_seconds"], dtype=float)
        mw = np.asarray(tbl["weights"], dtype=float)
        if not (len(mf) == len(mt) == len(mw)) or len(mf) < 1:
            raise ValueError(f"{tbl_name} modal arrays must have equal nonzero length")
        if np.any(mf <= 20.0) or np.any(mf >= 22000.0) or np.any(mt <= 0.001) or np.any(mt > 0.6):
            raise ValueError(f"invalid {tbl_name} mode frequencies or t60_seconds")
    if not 0.0 <= sb["coupling"] <= 0.02 or sb["direct"] < 0.0 or not 0.0 <= sb["parchment_drive"] <= 2.5:
        raise ValueError("invalid skin_bridge coupling, direct, or parchment_drive")
    return c


def _interp_register(pitch: float, reg: np.ndarray, values: np.ndarray) -> np.ndarray | float:
    """Linear interpolation over anchor MIDI pitches, clamped smoothly at edges."""
    if values.ndim == 1:
        return float(np.interp(pitch, reg, values))
    return np.array([np.interp(pitch, reg, values[:, j]) for j in range(values.shape[1])], dtype=np.float64)


@lru_cache(maxsize=16)
def _precompute_tables(serialized: str):
    """Precompute contractive FIR loss bank (3 members x pitch grid x 33) and dispersion stages."""
    s = json.loads(serialized)
    reg = np.asarray(s["register_midi"], dtype=np.float64)
    hz = np.asarray(s["decay_hz"], dtype=np.float64)
    rates_reg = np.log(1000.0) / np.asarray(s["decay_t60"], dtype=np.float64)
    stages_reg = np.asarray(s["dispersion_stages"], dtype=np.float64)
    member_rates = np.asarray(s["course_decay_rates"], dtype=np.float64)

    n_p = len(PITCH_GRID)
    bank = np.empty((3, n_p, TAPS), dtype=np.float64)
    stages_grid = np.empty((n_p, 2), dtype=np.float64)
    for idx, p in enumerate(PITCH_GRID):
        f0 = 440.0 * (2.0 ** ((p - 69.0) / 12.0))
        base_rates = _interp_register(float(p), reg, rates_reg)
        stages_grid[idx] = _interp_register(float(p), reg, stages_reg)
        for m in range(3):
            bank[m, idx] = _design_loss_33(hz, base_rates * member_rates[m], f0, TAPS, SR)
    return bank, stages_grid


def modal_bank(config: dict):
    """Combine skin_bridge and soundbox modes into parallel causal biquad coefficients."""
    sb = config["skin_bridge"]
    bx = config["soundbox"]
    freqs = np.concatenate((np.asarray(sb["frequency_hz"], dtype=np.float64),
                            np.asarray(bx["frequency_hz"], dtype=np.float64)))
    t60s = np.concatenate((np.asarray(sb["t60_seconds"], dtype=np.float64),
                           np.asarray(bx["t60_seconds"], dtype=np.float64)))
    weights = np.concatenate((np.asarray(sb["weights"], dtype=np.float64),
                              np.asarray(bx["weights"], dtype=np.float64)))
    r = np.exp(-np.log(1000.0) / (SR * t60s))
    w = 2.0 * np.pi * freqs / SR
    b0 = (1.0 - r) * np.abs(1.0 - r * np.exp(-2j * w))
    return 2.0 * r * np.cos(w), r * r, b0, weights


def _transient_biquad(freq_hz: float, t60_s: float):
    r = math.exp(-math.log(1000.0) / (SR * t60_s))
    w = 2.0 * math.pi * freq_hz / SR
    b0 = (1.0 - r) * abs(1.0 - r * complex(math.cos(-2.0 * w), math.sin(-2.0 * w)))
    return 2.0 * r * math.cos(w), r * r, b0


@njit(cache=True)
def _loop_coeffs(pitch: float, sr: int, bank, stages_grid, member: int):
    p_clamped = min(float(len(stages_grid) - 1) + MIN_PITCH - 1e-6, max(MIN_PITCH, pitch))
    idx = int(math.floor(p_clamped - MIN_PITCH))
    if idx >= len(stages_grid) - 1:
        idx = len(stages_grid) - 2
    frac = p_clamped - (MIN_PITCH + idx)
    h = bank[member, idx] * (1.0 - frac) + bank[member, idx + 1] * frac
    d0 = stages_grid[idx, 0] * (1.0 - frac) + stages_grid[idx + 1, 0] * frac
    d1 = stages_grid[idx, 1] * (1.0 - frac) + stages_grid[idx + 1, 1] * frac

    f0 = 440.0 * (2.0 ** ((pitch - 69.0) / 12.0))
    w0 = 2.0 * math.pi * f0 / sr
    re_h = 0.0
    im_h = 0.0
    for k in range(TAPS):
        re_h += h[k] * math.cos(w0 * k)
        im_h -= h[k] * math.sin(w0 * k)
    phase = -math.atan2(im_h, re_h)
    t_half = math.tan(0.5 * w0)
    phase += 2.0 * math.atan(((1.0 - d0) / (1.0 + d0)) * t_half)
    phase += 2.0 * math.atan(((1.0 - d1) / (1.0 + d1)) * t_half)

    delay = sr / f0 - phase / w0
    if delay < 1.5:
        delay = 1.5
    integer = int(math.floor(delay - 0.5))
    u = math.tan(0.5 * w0 * (delay - integer))
    ap = (t_half - u) / (t_half + u)
    return integer, ap, d0, d1, h


@njit(cache=True)
def _render_kernel(
    events,
    pulses,
    snap_amps,
    click_amps,
    samples: int,
    owners_count: int,
    n_courses: int,
    sr: int,
    bank,
    stages_grid,
    smoothing: float,
    glide: float,
    contact: int,
    contact_keep: float,
    pluck_comb: float,
    choke_t60: float,
    coupling: float,
    parchment_drive: float,
    direct_gain: float,
    modal_c,
    modal_r2,
    modal_in,
    modal_weights,
    snap_c: float,
    snap_r2: float,
    snap_in: float,
    click_c: float,
    click_r2: float,
    click_in: float,
    output_gain: float,
    threshold: float,
):
    """Run polyphonic triple-course waveguides + skin-bridge + trapezoidal box resonators.

    Event rows (11 columns):
      0: sample index
      1: kind (0=pluck, 1=release, 2=pitch ramp, 5=damp/choke)
      2: waveguide lane index (course * 3 + member)
      3: owner stem index
      4: target pitch (fractional MIDI, member-detuned)
      5: velocity (0..127)
      6: ramp length in samples (kind=2)
      7: ramp ease shape (0=linear, 1=smoothstep)
      8: pluck position beta (0..0.5)
      9: release / damp T60 override in seconds (0 = preset choke)
     10: unique note token
    """
    lanes = n_courses * 3
    size = int(sr / (440.0 * 2.0 ** ((MIN_PITCH - 69.0) / 12.0))) + PULSE_LEN + 128
    delay = np.zeros((lanes, size))
    injection = np.zeros((lanes, size))
    log_loss = np.zeros((lanes, size))
    history = np.zeros((lanes, TAPS))
    filters = np.zeros((lanes, TAPS))
    ap_y = np.zeros(lanes)
    d0_x = np.zeros(lanes)
    d0_y = np.zeros(lanes)
    d1_x = np.zeros(lanes)
    d1_y = np.zeros(lanes)
    d0_c = np.zeros(lanes)
    d1_c = np.zeros(lanes)
    ints = np.zeros(lanes, np.int64)
    aps = np.zeros(lanes)

    pitch = np.full(lanes, 62.0)
    start_pitch = np.full(lanes, 62.0)
    target = np.full(lanes, 62.0)
    ramp_start = np.zeros(lanes)
    ramp_length = np.ones(lanes)
    shape = np.zeros(lanes)
    owner = np.zeros(lanes, np.int64)
    token = np.full(lanes, -1, np.int64)
    extra_loss = np.ones(lanes)
    loss_target = np.ones(lanes)
    contact_start = np.full(lanes, -(1 << 40), np.int64)
    active = np.zeros(lanes, np.uint8)
    quiet_count = np.zeros(lanes, np.int64)
    waves = np.zeros(lanes)

    modes = len(modal_c)
    y1 = np.zeros((owners_count, modes))
    y2 = np.zeros((owners_count, modes))
    snap_y1 = np.zeros(owners_count)
    snap_y2 = np.zeros(owners_count)
    click_y1 = np.zeros(owners_count)
    click_y2 = np.zeros(owners_count)
    dc_x = np.zeros(owners_count)
    dc_y = np.zeros(owners_count)
    dc_pole = math.exp(-2.0 * math.pi * DC_HP_HZ / sr)
    dc_gain = 0.5 * (1.0 + dc_pole)

    out = np.zeros((owners_count, samples))
    forces = np.zeros(owners_count)
    snap_imp = np.zeros(owners_count)
    click_imp = np.zeros(owners_count)
    event_index = 0
    n_events = len(events)

    for n in range(samples):
        pos = n % size
        snap_imp[:] = 0.0
        click_imp[:] = 0.0

        while event_index < n_events and events[event_index, 0] <= n:
            ev = events[event_index]
            kind = int(ev[1])
            s = int(ev[2])
            member = s % 3
            if kind == 0:
                was_active = active[s] == 1
                if was_active and abs(pitch[s] - ev[4]) > 1e-9:
                    start_pitch[s] = pitch[s]
                    target[s] = ev[4]
                    ramp_start[s] = n
                    ramp_length[s] = max(1, contact)
                    shape[s] = 1.0
                else:
                    pitch[s] = start_pitch[s] = target[s] = ev[4]
                    ramp_start[s] = n
                    ramp_length[s] = 1.0
                    shape[s] = 0.0
                    ints[s], aps[s], d0_c[s], d1_c[s], filters[s] = _loop_coeffs(
                        pitch[s], sr, bank, stages_grid, member
                    )
                if was_active:
                    contact_start[s] = n
                active[s] = 1
                quiet_count[s] = 0
                owner[s] = int(ev[3])
                token[s] = int(ev[10])
                extra_loss[s] = 1.0
                loss_target[s] = 1.0

                # Fractional pluck-point comb injection
                f0_ev = 440.0 * (2.0 ** ((ev[4] - 69.0) / 12.0))
                travel = max(1.0, ev[8] * sr / f0_ev)
                comb = int(math.floor(travel))
                frac = travel - comb
                w0_c = pluck_comb * (1.0 - frac)
                w1_c = pluck_comb * frac
                for j in range(pulses.shape[1]):
                    pj = pulses[event_index, j]
                    if pj != 0.0:
                        injection[s, (pos + j) % size] += pj
                        if w0_c > 0.0:
                            injection[s, (pos + j + comb) % size] -= pj * w0_c
                        if w1_c > 0.0:
                            injection[s, (pos + j + comb + 1) % size] -= pj * w1_c

                o_ev = int(ev[3])
                snap_imp[o_ev] += snap_amps[event_index]
                click_imp[o_ev] += click_amps[event_index]

            elif kind == 1:
                if active[s] == 1 and token[s] == int(ev[10]):
                    t60_rel = ev[9] if ev[9] > 0.0 else 0.25
                    f0_s = 440.0 * (2.0 ** ((pitch[s] - 69.0) / 12.0))
                    g_rel = max(1e-12, math.exp(-math.log(1000.0) / (t60_rel * f0_s)))
                    loss_target[s] = min(loss_target[s], g_rel)

            elif kind == 2:
                if active[s] == 1 and token[s] == int(ev[10]):
                    start_pitch[s] = pitch[s]
                    target[s] = ev[4]
                    ramp_start[s] = n
                    ramp_length[s] = max(1.0, ev[6])
                    shape[s] = ev[7]

            elif kind == 5:
                if active[s] == 1 and token[s] == int(ev[10]) and owner[s] == int(ev[3]):
                    t60_d = ev[9] if ev[9] > 0.0 else choke_t60
                    f0_s = 440.0 * (2.0 ** ((pitch[s] - 69.0) / 12.0))
                    g_d = max(1e-12, math.exp(-math.log(1000.0) / (t60_d * f0_s)))
                    loss_target[s] = min(loss_target[s], g_d)

            event_index += 1

        common = 0.0
        n_active = 0
        for s in range(lanes):
            if active[s] == 0:
                waves[s] = 0.0
                continue
            n_active += 1
            frac = min(1.0, (n - ramp_start[s]) / ramp_length[s])
            if shape[s] == 1.0:
                frac = frac * frac * (3.0 - 2.0 * frac)
            desired = start_pitch[s] + frac * (target[s] - start_pitch[s])
            new_pitch = pitch[s] + smoothing * (desired - pitch[s])
            if abs(new_pitch - pitch[s]) > 1e-10:
                pitch[s] = new_pitch
                ints[s], aps[s], d0_c[s], d1_c[s], filters[s] = _loop_coeffs(
                    pitch[s], sr, bank, stages_grid, s % 3
                )

            read = (pos - ints[s]) % size
            extra_loss[s] += glide * (loss_target[s] - extra_loss[s])
            if abs(loss_target[s] - extra_loss[s]) < 1e-12:
                extra_loss[s] = loss_target[s]

            dent = 1.0
            width = min(contact, max(1, ints[s] - 2))
            if n - contact_start[s] < width:
                dent -= (1.0 - contact_keep) * 0.5 * (
                    1.0 - math.cos(2.0 * math.pi * (n - contact_start[s]) / width)
                )
            total_ll = log_loss[s, (pos - 1) % size] + math.log(extra_loss[s]) / max(1, ints[s])
            log_loss[s, pos] = total_ll
            scale = dent * math.exp(total_ll - log_loss[s, read])

            x = delay[s, read]
            y = aps[s] * x + delay[s, (read - 1) % size] - aps[s] * ap_y[s]
            ap_y[s] = y if abs(y) >= threshold else 0.0

            d0 = d0_c[s] * y + d0_x[s] - d0_c[s] * d0_y[s]
            d0_x[s] = y if abs(y) >= threshold else 0.0
            d0_y[s] = d0 if abs(d0) >= threshold else 0.0

            d1 = d1_c[s] * d0 + d1_x[s] - d1_c[s] * d1_y[s]
            d1_x[s] = d0 if abs(d0) >= threshold else 0.0
            d1_y[s] = d1 if abs(d1) >= threshold else 0.0

            h_pos = n % TAPS
            history[s, h_pos] = d1
            v = 0.0
            for k in range(TAPS):
                v += filters[s, k] * history[s, (h_pos - k) % TAPS]
            v *= scale
            if abs(v) < threshold:
                v = 0.0
            waves[s] = v
            common += v

        if n_active > 0:
            common /= n_active

        forces[:] = 0.0
        for s in range(lanes):
            if active[s] == 0:
                continue
            drive = injection[s, pos]
            injection[s, pos] = 0.0
            v = (1.0 - coupling) * waves[s] + coupling * common
            val = v + drive
            if abs(val) < threshold:
                val = 0.0
            delay[s, pos] = val
            forces[owner[s]] += waves[s] + drive
            if val == 0.0 and drive == 0.0:
                quiet_count[s] += 1
                if quiet_count[s] > size + PULSE_LEN:
                    active[s] = 0
            else:
                quiet_count[s] = 0

        for o in range(owners_count):
            # Skin-bridge snap transient resonator
            sy = snap_c * snap_y1[o] - snap_r2 * snap_y2[o] + snap_in * snap_imp[o]
            if abs(sy) < threshold:
                sy = 0.0
            snap_y2[o] = snap_y1[o]
            snap_y1[o] = sy

            # Horn/metal risha click transient resonator
            cy = click_c * click_y1[o] - click_r2 * click_y2[o] + click_in * click_imp[o]
            if abs(cy) < threshold:
                cy = 0.0
            click_y2[o] = click_y1[o]
            click_y1[o] = cy

            f_in = forces[o] + sy
            if parchment_drive > 1e-6:
                f_body = math.tanh(parchment_drive * f_in) / parchment_drive
            else:
                f_body = f_in

            body_sum = 0.0
            for m in range(modes):
                my = modal_c[m] * y1[o, m] - modal_r2[m] * y2[o, m] + modal_in[m] * f_body
                if abs(my) < threshold:
                    my = 0.0
                y2[o, m] = y1[o, m]
                y1[o, m] = my
                body_sum += modal_weights[m] * my

            raw = direct_gain * f_body + body_sum + cy
            # 15 Hz DC-blocking 1st-order HPF
            y_dc = dc_gain * (raw - dc_x[o]) + dc_pole * dc_y[o]
            dc_x[o] = raw
            dc_y[o] = y_dc if abs(y_dc) >= threshold else 0.0
            y_out = output_gain * y_dc
            out[o, n] = y_out if abs(y_out) >= threshold else 0.0

    return out


def _assign_courses(rows: np.ndarray, n_courses: int = MAX_COURSES) -> np.ndarray:
    """Assign each note token to an independent physical qanun course slot (0..n_courses-1).

    Notes with the same nominal pitch key reuse that course (continuous restrike
    for unison tremolos); distinct pitches occupy independent courses so
    glissandos and arpeggios ring polyphonically without choking.
    """
    out = rows.copy()
    pitch_to_course: dict[int, int] = {}
    course_pitch: dict[int, int] = {}
    course_last_on = np.full(n_courses, -1.0e18, dtype=np.float64)
    token_to_course: dict[int, int] = {}

    for i in range(len(out)):
        kind = int(out[i, 1])
        tok = int(out[i, 10])
        if kind == 0:
            explicit = int(round(out[i, 2]))
            key = int(round(out[i, 4]))
            if 0 <= explicit < n_courses:
                course = explicit
            elif key in pitch_to_course:
                course = pitch_to_course[key]
            else:
                free = [c for c in range(n_courses) if c not in course_pitch]
                if free:
                    course = free[0]
                else:
                    course = int(np.argmin(course_last_on))
                    old_key = course_pitch.pop(course, None)
                    if old_key is not None and pitch_to_course.get(old_key) == course:
                        del pitch_to_course[old_key]
                pitch_to_course[key] = course
                course_pitch[course] = key
            course_last_on[course] = out[i, 0]
            token_to_course[tok] = course
            out[i, 2] = float(course)
        else:
            if tok in token_to_course:
                out[i, 2] = float(token_to_course[tok])
            elif 0 <= int(round(out[i, 2])) < n_courses:
                out[i, 2] = float(int(round(out[i, 2])))
            else:
                out[i, 2] = 0.0
    return out


def render(
    events,
    seconds: float,
    owners: int = 1,
    config: dict | None = None,
    *,
    member_stems: bool = False,
    excite_member: int | None = None,
    apply_guard: bool = True,
) -> np.ndarray:
    """Render qanun events to `(owners, samples)` floating-point mono stems at 48 kHz.

    Input event rows (11 columns, matching Soundbench plucked-string layout):
      0: sample index
      1: kind (0=pluck, 1=release, 2=pitch ramp, 5=damp/choke)
      2: course slot (-1 for automatic independent course allocation, or 0..31)
      3: owner stem index (0..owners-1)
      4: sounding pitch (fractional MIDI, G2..G6 = 43..91, ±2 st bend allowed)
      5: velocity (0..127)
      6: ramp length in samples (kind=2)
      7: hand on kind=0 (0=right/crisp, 1=left/warm), ease shape on kind=2
      8: pluck position override on kind=0 (0=preset), release policy on kind=1 (0=normal, 1=let_ring, 2=force)
      9: damp T60 override in seconds on kind=1/5 (0=preset curve/choke)
     10: unique nonnegative integer note token

    `member_stems=True` splits the 3 physical strings of every triple course
    into separate stems (`owners * 3`, primary/center/tertiary).
    `excite_member in (0, 1, 2)` excites only that string while keeping all
    three waveguides coupled for sympathetic transfer diagnostics.
    """
    c = config or load_config()
    if excite_member not in (None, 0, 1, 2):
        raise ValueError("excite_member must be None, 0, 1, or 2")
    if not math.isfinite(seconds) or seconds < 0 or not isinstance(owners, int) or owners < 1:
        raise ValueError("invalid duration or owners")

    sr = c["engine"]["sample_rate"]
    n_samples = round(seconds * sr)
    rows = np.asarray(events, dtype=np.float64).reshape(-1, 11)
    if not np.all(np.isfinite(rows)):
        raise ValueError("events must be finite")

    for row in rows:
        kind = int(row[1])
        if row[0] < 0 or kind not in (0, 1, 2, 5) or row[3] not in range(owners):
            raise ValueError(f"invalid event row: {row!r}")
        if not 0 <= row[5] <= 127 or row[6] < 0 or row[10] < 0 or row[10] != round(row[10]):
            raise ValueError(f"invalid event velocity/duration/token: {row!r}")
        if kind in (0, 2) and not (MIN_PITCH <= row[4] <= MAX_PITCH):
            raise ValueError(f"qanun pitch {row[4]:.2f} outside playable range {MIN_PITCH}..{MAX_PITCH}")

    if len(rows) == 0:
        out_owners = owners * 3 if member_stems else owners
        return np.zeros((out_owners, n_samples), dtype=np.float64)

    rows = rows[np.argsort(rows[:, 0], kind="stable")].copy()
    rows = _assign_courses(rows, MAX_COURSES)

    s = c["strings"]
    x = c["excitation"]
    sb = c["skin_bridge"]
    e = c["engine"]

    reg = np.asarray(s["register_midi"], dtype=np.float64)
    pick_ms_reg = np.asarray(x["pick_ms"], dtype=np.float64)
    lp_hz_reg = np.asarray(x["lowpass_hz"], dtype=np.float64)
    pos_reg = np.asarray(x["position"], dtype=np.float64)
    rel_hz = np.asarray(s["release_hz"], dtype=np.float64)
    rel_t60 = np.asarray(s["release_t60"], dtype=np.float64)
    detune_base = np.asarray(s["course_detune_cents"], dtype=np.float64)
    detune_taper = float(s.get("detune_register_taper", 0.35))
    weights = np.asarray(s["course_weights"], dtype=np.float64)
    weights = weights / np.sum(weights)

    # Track current pitch per token and filter let-ring releases
    current_pitch: dict[int, float] = {}
    choked: set[int] = set()
    kept = []
    for row in rows:
        kind = int(row[1])
        tok = int(row[10])
        if kind in (0, 2):
            current_pitch[tok] = float(row[4])
        elif kind == 5:
            choked.add(tok)
        elif kind == 1:
            policy = int(row[8])
            if tok in choked or policy == 1:
                continue
            if row[9] <= 0.0:
                p_cur = current_pitch.get(tok, 62.0)
                f_cur = 440.0 * (2.0 ** ((p_cur - 69.0) / 12.0))
                row[9] = float(np.interp(math.log(f_cur), np.log(rel_hz), rel_t60))
        kept.append(row)

    if not kept:
        out_owners = owners * 3 if member_stems else owners
        return np.zeros((out_owners, n_samples), dtype=np.float64)
    rows = np.asarray(kept, dtype=np.float64).reshape(-1, 11)

    # Expand every course event into its 3 physical triple-course waveguides!
    n_base = len(rows)
    expanded_rows = np.zeros((n_base * 3, 11), dtype=np.float64)
    expanded_pulses = np.zeros((n_base * 3, PULSE_LEN), dtype=np.float64)
    expanded_snap = np.zeros(n_base * 3, dtype=np.float64)
    expanded_click = np.zeros(n_base * 3, dtype=np.float64)

    delay_step_samp = round(sr * float(x["course_delay_ms"]) / 1000.0)
    pos_spread = float(x["course_position_spread"])
    jitter = float(x["position_jitter"])
    hand_br = float(x["hand_brightness_ratio"])
    hand_off = float(x["hand_position_offset"])
    vel_exp = float(x["velocity_exponent"])
    vel_c_exp = float(x["velocity_corner_exponent"])
    snap_gain = float(x["skin_snap_gain"])
    click_gain = float(x["pick_click_gain"])

    token_offsets: dict[int, tuple[int, int, int]] = {}
    token_detunes: dict[int, tuple[float, float, float]] = {}

    for i, row in enumerate(rows):
        kind = int(row[1])
        tok = int(row[10])
        course = int(row[2])
        hand = int(row[7]) if kind == 0 else 0

        if kind == 0:
            p = float(row[4])
            # Mild register taper keeps high courses pure while low/mid courses shimmer richly
            reg_u = max(0.0, min(1.0, (p - 53.0) / 35.0))
            taper_mul = 1.0 - detune_taper * reg_u
            d_cents = tuple(float(dc * taper_mul) for dc in detune_base)
            token_detunes[tok] = d_cents

            # Right hand sweeps 0->1->2; left hand reverses 2->1->0
            if hand == 1:
                offs = (2 * delay_step_samp, delay_step_samp, 0)
            else:
                offs = (0, delay_step_samp, 2 * delay_step_samp)
            token_offsets[tok] = offs

            vel_norm = max(float(row[5]) / 127.0, 1e-4)
            amp = vel_norm ** vel_exp
            pick_ms = float(np.interp(p, reg, pick_ms_reg))
            cutoff = float(np.interp(p, reg, lp_hz_reg)) * (vel_norm ** vel_c_exp)
            if hand == 1:
                cutoff *= hand_br
            cutoff = min(21000.0, max(150.0, cutoff))
            pole = math.exp(-2.0 / (sr * pick_ms / 1000.0))
            raw_pulse = (1.0 - pole) * (pole ** np.arange(PULSE_LEN, dtype=np.float64))
            alpha = 1.0 - math.exp(-2.0 * math.pi * cutoff / sr)
            base_pulse = amp * lfilter([alpha], [1.0, -(1.0 - alpha)], raw_pulse)

            nom_pos = float(row[8]) if row[8] > 0.0 else float(np.interp(p, reg, pos_reg))
            if hand == 1 and row[8] <= 0.0:
                nom_pos = min(0.46, max(0.03, nom_pos + hand_off))

            first_m = 2 if hand == 1 else 0
            for m in range(3):
                idx_out = i * 3 + m
                r_m = row.copy()
                r_m[0] = row[0] + offs[m]
                r_m[2] = float(course * 3 + m)
                r_m[4] = min(MAX_PITCH, max(MIN_PITCH, p + d_cents[m] / 100.0))
                if member_stems:
                    r_m[3] = row[3] + m * owners
                beta_m = nom_pos + (m - 1) * pos_spread
                if jitter > 0.0:
                    rng = np.random.default_rng(np.random.SeedSequence([e["seed"], tok, course, m]))
                    beta_m *= float(rng.uniform(1.0 - jitter, 1.0 + jitter))
                r_m[8] = min(0.48, max(0.02, beta_m))
                expanded_rows[idx_out] = r_m

                if excite_member is None or excite_member == m:
                    expanded_pulses[idx_out] = base_pulse * weights[m]
                    if (excite_member is None and m == first_m) or excite_member == m:
                        # Inject attack transients once per course strike on the first string touched.
                        expanded_snap[idx_out] = snap_gain * (vel_norm ** (vel_exp * 1.15))
                        expanded_click[idx_out] = click_gain * amp * (hand_br if hand == 1 else 1.0)
        else:
            offs = token_offsets.get(tok, (0, 0, 0))
            d_cents = token_detunes.get(tok, (0.0, 0.0, 0.0))
            for m in range(3):
                idx_out = i * 3 + m
                r_m = row.copy()
                r_m[0] = row[0] + offs[m]
                r_m[2] = float(course * 3 + m)
                if kind == 2:
                    r_m[4] = min(MAX_PITCH, max(MIN_PITCH, float(row[4]) + d_cents[m] / 100.0))
                if member_stems:
                    r_m[3] = row[3] + m * owners
                expanded_rows[idx_out] = r_m

    order = np.argsort(expanded_rows[:, 0], kind="stable")
    expanded_rows = expanded_rows[order]
    expanded_pulses = expanded_pulses[order]
    expanded_snap = expanded_snap[order]
    expanded_click = expanded_click[order]

    out_owners = owners * 3 if member_stems else owners
    bank, stages_grid = _precompute_tables(json.dumps(s, sort_keys=True))
    modal_c, modal_r2, modal_in, modal_weights = modal_bank(c)
    snap_c, snap_r2, snap_in = _transient_biquad(float(x["skin_snap_hz"]), float(x["skin_snap_t60"]))
    click_c, click_r2, click_in = _transient_biquad(float(x["pick_click_hz"]), float(x["pick_click_t60"]))

    audio = _render_kernel(
        expanded_rows,
        expanded_pulses,
        expanded_snap,
        expanded_click,
        n_samples,
        out_owners,
        MAX_COURSES,
        sr,
        bank,
        stages_grid,
        1.0 - math.exp(-1.0 / (float(s["pitch_smoothing_ms"]) * sr / 1000.0)),
        1.0 - math.exp(-1.0 / (float(s["damping_glide_ms"]) * sr / 1000.0)),
        max(1, round(float(x["contact_ms"]) * sr / 1000.0)),
        float(x["restrike_keep"]),
        float(x["pluck_comb"]),
        float(s["choke_seconds"]),
        float(sb["coupling"]),
        float(sb["parchment_drive"]),
        float(sb["direct"]),
        modal_c,
        modal_r2,
        modal_in,
        modal_weights,
        snap_c,
        snap_r2,
        snap_in,
        click_c,
        click_r2,
        click_in,
        float(e["output_gain"]),
        float(e["silence_threshold"]),
    )
    if apply_guard:
        return _output_guard(audio, 0.88, 0.98)
    return audio


def note(
    on: float,
    off: float,
    pitch: float,
    velocity: int,
    token: int,
    *,
    owner: int = 0,
    hand: int = 0,
    let_ring: bool = False,
    damp_t60: float = 0.0,
    course: int = -1,
    position: float = 0.0,
) -> list[list[float]]:
    """Emit a qanun triple-course pluck and release in seconds."""
    if not (math.isfinite(on) and math.isfinite(off) and on >= 0.0 and off > on):
        raise ValueError("note requires finite on >= 0 and off > on")
    if hand not in (0, 1):
        raise ValueError("hand must be 0 (right) or 1 (left)")
    rows = [
        [round(on * SR), 0, course, owner, float(pitch), float(velocity), 0.0, float(hand), float(position), 0.0, token],
        [round(off * SR), 1, course, owner, 0.0, 0.0, 0.0, 0.0, 1.0 if let_ring else 0.0, float(damp_t60), token],
    ]
    return rows


def mandal_flick(on: float, points: list[tuple[float, float]], token: int, *, owner: int = 0, ease: int = 0) -> list[list[float]]:
    """Emit mid-note mandal lever pitch ramps `[(dt_s, target_midi_pitch), ...]`."""
    if len(points) < 2 or points[0][0] != 0.0:
        raise ValueError("mandal_flick points must start at dt=0 with at least one destination")
    rows = []
    for (a, _), (b, q) in zip(points, points[1:]):
        if not all(math.isfinite(v) for v in (on, a, b, q)) or b <= a:
            raise ValueError("mandal_flick times must strictly increase and be finite")
        rows.append([round((on + a) * SR), 2, -1, owner, float(q), 0.0, max(1, round((b - a) * SR)), float(ease), 0.0, 0.0, token])
    return rows


def tremolo(
    on: float,
    off: float,
    pitch: float,
    velocity: int,
    token: int,
    *,
    rate: float = 12.0,
    evenness: float = 0.88,
    accent: float = 1.12,
    octave: bool = False,
    seed: int = 817,
    owner: int = 0,
    let_ring: bool = False,
) -> list[list[float]]:
    """Emit alternating right/left-hand unison or octave tremolo strokes."""
    if not all(math.isfinite(v) for v in (on, off, rate, evenness, accent)):
        raise ValueError("tremolo arguments must be finite")
    if off <= on or not 4.0 <= rate <= 24.0 or not 0.0 <= evenness <= 1.0 or not 1.0 <= accent <= 1.5:
        raise ValueError("invalid tremolo rate/evenness/accent/duration")
    rng = np.random.default_rng(seed + int(token))
    rows: list[list[float]] = []
    t = on
    i = 0
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    drift = 0.0
    last_tokens: dict[int, tuple[int, float]] = {}

    # Choose octave companion inside playable compass
    oct_pitch = pitch - 12.0 if pitch - 12.0 >= 43.0 else (pitch + 12.0 if pitch + 12.0 <= 91.0 else pitch)

    while t < off - 1e-6:
        drift = 0.92 * drift + 0.08 * float(rng.uniform(-1.0, 1.0))
        drift_depth = (0.02 + 0.04 * (1.0 - evenness)) if evenness < 1.0 else 0.0
        slow = drift_depth * (0.7 * math.sin(2.0 * math.pi * 0.35 * (t - on) + phase) + 0.3 * drift)
        step = (1.0 + slow + float(rng.uniform(-0.16, 0.16)) * (1.0 - evenness)) / rate
        hand = i % 2
        gain = (accent if hand == 0 else 1.0) * float(rng.uniform(1.0 - 0.18 * (1.0 - evenness), 1.0))
        vel_i = min(127, max(1, round(velocity * gain)))
        p_i = oct_pitch if (octave and hand == 1) else pitch
        tok_i = token + i
        rows.append([round(t * SR), 0, -1, owner, float(p_i), float(vel_i), 0.0, float(hand), 0.0, 0.0, tok_i])
        last_tokens[int(round(p_i))] = (tok_i, p_i)
        t += step
        i += 1

    # Release each sounded course cleanly at `off`
    for tok_end, _ in last_tokens.values():
        rows.append([round(off * SR), 1, -1, owner, 0.0, 0.0, 0.0, 0.0, 1.0 if let_ring else 0.0, 0.0, tok_end])
    return rows


def glissando(
    on: float,
    duration: float,
    pitches,
    *,
    velocity: int = 84,
    direction: str = "up",
    accel: float = 0.18,
    token: int = 0,
    owner: int = 0,
    let_ring: bool = True,
    release_after: float = 1.2,
    seed: int = 817,
) -> list[list[float]]:
    """Emit a cascading maqam glissando across open triple courses.

    `pitches` is an ordered sequence of fractional MIDI pitches (for example,
    maqam-tuned scale degrees across 1–3 octaves). Each course rings freely so
    the sweep blooms into the signature harp-like Arabic qanun cascade.
    """
    seq = [float(p) for p in pitches]
    if len(seq) < 2 or not (math.isfinite(on) and math.isfinite(duration) and on >= 0.0 and duration > 0.0):
        raise ValueError("glissando requires >=2 pitches, on >= 0, duration > 0")
    if direction not in ("up", "down"):
        raise ValueError("direction must be 'up' or 'down'")
    if direction == "down":
        seq = list(reversed(seq))
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(token), owner]))
    n = len(seq)
    u = np.linspace(0.0, 1.0, n)
    # Mild acceleration toward the landing note
    warped = np.power(u, 1.0 / (1.0 + max(-0.5, min(0.8, accel))))
    rows: list[list[float]] = []
    for i, (ui, p) in enumerate(zip(warped, seq)):
        jitter_s = float(rng.uniform(-0.0025, 0.0025)) if 0 < i < n - 1 else 0.0
        t = max(on, on + float(ui) * duration + jitter_s)
        # Gentle dynamic swell toward the landing course
        dyn = 0.82 + 0.24 * (i / max(1, n - 1)) + float(rng.uniform(-0.04, 0.04))
        vel_i = min(127, max(1, round(velocity * dyn)))
        hand = 0 if direction == "up" else 1
        rows += note(t, t + release_after, p, vel_i, token + i, owner=owner, hand=hand, let_ring=let_ring)
    return rows
