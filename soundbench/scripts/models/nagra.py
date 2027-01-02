"""Room, microphone, reverb send and tape recording chains.

A single model serves both mono field/room recordings (one microphone into a
quarter-inch mono Nagra, presets `stage` and `basement`) and stereo studio
chains (close spot microphones, a stereo room pair, an optional plate or spring
reverb send, and two-track tape, presets `four-track`, `closet` and `hall`).

Mono chain (`channels = 1`, default):
Each stem is mono-summed, delayed by distance / speed of sound, scaled by
(reference / distance) ** direct_exponent, and darkened by a one-pole lowpass
whose corner falls with distance. Every stem feeds the room IR tail at its
undistanced level scaled by wet_db. Room tone is added at the mic and shaped by
the mic highpass, followed by pre-emphasised soft tape saturation, transport
wow/flutter/splicing, head bump, HF rolloff and hiss.

Stereo chain (`channels = 2`):
Each stem is captured by close/spot microphones (distance delay, attenuation,
air lowpass and constant-power panning scaled by `pan_spread`, with low-end
mono cohesion below `low_mono_hz` and optional capsule presence EQ), a stereo
room pair (frequency-dependent RT60 damping and stereo width, fed by per-stem
`room_send`), and an optional auxiliary `plate` or `spring` reverb send
(dispersive impulse response convolved once per roll). Both channels share a
linked console/tape leveler (when `comp_ratio > 1`), per-channel pre-emphasised
soft saturation with inter-track head crosstalk, a shared stereo transport speed
curve, head bump, HF rolloff and independent per-channel tape hiss.

Everything random comes from one seed, so a render is reproducible.
"""
from __future__ import annotations

import copy
import math
import tomllib
from pathlib import Path

import numpy as np
from scipy.signal import butter, lfilter, oaconvolve, resample_poly, sosfilt
from soundbench.scripts.models.dsp import peaking_sos
from soundbench.scripts.paths import ROOMS, merged as _merged_tables

try:
    from numba import njit as _njit
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False
    def _njit(*args, **kwargs):
        return (lambda f: f) if args and not callable(args[0]) else (args[0] if args else (lambda f: f))

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOMS / "nagra.toml"
SAMPLE_RATE = 48_000
CENTS = math.log(2) / 1200


def load_config(path: Path = CONFIG) -> dict:
    return tomllib.loads(Path(path).read_text())


def preset_names(cfg: dict | None = None) -> tuple[str, ...]:
    """Named room/tape presets defined in the configuration."""
    data = load_config() if cfg is None else cfg
    return tuple(data.get("preset", {}).keys())


def preset_config(cfg: dict, name: str | None) -> dict:
    """Select a named room/machine preset; no selection preserves the base IR."""
    if name is None:
        return cfg
    if name not in cfg.get("preset", {}):
        raise ValueError(f"unknown Nagra preset: {name}")
    return merged(cfg, cfg["preset"][name])


def shape_room_ir(ir, rt60_s, sr=SAMPLE_RATE, hf_damping_hz=None, hf_rt60_ratio=None):
    """Shape an IR to its effective Schroeder -5 to -25 dB decay target.

    For 1D mono IRs without HF damping, time-scales the IR directly (byte-exact
    for mono presets). For stereo or HF-damped IRs, uses a shared stereo scale
    when lengthening and a passive exponential envelope when shortening so L/R
    reflection timing and interchannel correlation are preserved without aliasing.
    HF damping uses a phase-matched 4th-order Linkwitz-Riley crossover (0 dB flat
    sum at the crossover frequency) with passive exponential HF absorption.
    """
    if rt60_s is None or not np.any(ir):
        return ir
    if rt60_s <= 0:
        raise ValueError("room rt60_s must be positive")

    def _measure_rt60(energy_1d):
        e = np.cumsum(energy_1d[::-1])[::-1]
        if e[0] <= 0:
            return None
        db = 10 * np.log10(np.maximum(e / e[0], 1e-30))
        mask = (db <= -5) & (db >= -25)
        if mask.sum() < 2:
            raise ValueError("IR has no measurable decay for room preset")
        slope = np.polyfit(np.flatnonzero(mask) / sr, db[mask], 1)[0]
        return -60.0 / slope

    def _scale_1d(sig, target_rt60):
        cur = _measure_rt60(sig ** 2)
        if cur is None:
            return sig
        scale = target_rt60 / cur
        return np.interp(np.arange(max(1, round(len(sig) * scale))) / scale,
                         np.arange(len(sig)), sig, right=0)

    if ir.ndim == 1 and hf_damping_hz is None and hf_rt60_ratio is None:
        shaped = _scale_1d(ir, rt60_s)
        return shaped / (np.linalg.norm(shaped) + 1e-20)

    def _apply_lr4_hf_damping(arr_2d, target_rt60):
        if hf_damping_hz is None or hf_rt60_ratio is None or abs(float(hf_rt60_ratio) - 1.0) < 1e-6:
            return arr_2d
        fc = float(hf_damping_hz)
        ratio = float(hf_rt60_ratio)
        if not 0 < fc < sr / 2 or ratio <= 0:
            raise ValueError("invalid room hf_damping_hz or hf_rt60_ratio")
        # 4th-order Linkwitz-Riley: two cascaded 2nd-order Butterworth filters sum 0.00 dB flat.
        lp2 = butter_sos(2, fc, "lowpass", sr)
        hp2 = butter_sos(2, fc, "highpass", sr)
        t = np.arange(len(arr_2d)) / sr
        extra_rate = math.log(1000) * (1.0 / (target_rt60 * ratio) - 1.0 / target_rt60)
        out = np.empty_like(arr_2d)
        for c in range(arr_2d.shape[1]):
            ch = arr_2d[:, c]
            low = sosfilt(lp2, sosfilt(lp2, ch))
            high = sosfilt(hp2, sosfilt(hp2, ch))
            if extra_rate > 0:
                high = high * np.exp(-t * extra_rate)
            else:
                low = low * np.exp(-t * (-extra_rate))
            out[:, c] = low + high
        return out

    was_1d = ir.ndim == 1
    arr = ir[:, None] if was_1d else np.asarray(ir, dtype=np.float64)
    cur_rt60 = _measure_rt60(np.sum(arr ** 2, axis=1))
    if cur_rt60 is None:
        return ir

    # Choose target base decay: for slower HF decay (ratio > 1), base reaches max(rt60, rt60*ratio).
    ratio_val = float(hf_rt60_ratio) if (hf_damping_hz is not None and hf_rt60_ratio is not None) else 1.0
    base_rt60 = rt60_s * max(1.0, ratio_val)

    if base_rt60 <= cur_rt60:
        # Shorten via shared passive exponential envelope: zero aliasing, exact reflection timing.
        t = np.arange(len(arr)) / sr
        extra = math.log(1000) * (1.0 / base_rt60 - 1.0 / cur_rt60)
        shaped = arr * np.exp(-t * extra)[:, None]
        # Trim negligible tail past -90 dB beyond 1.5 * base_rt60 while preserving full decay.
        max_len = min(len(shaped), max(round(base_rt60 * 1.8 * sr), round(0.5 * sr)))
        shaped = shaped[:max_len]
    else:
        # Lengthen with a single shared scale across all channels so L/R timing stays locked.
        scale = base_rt60 / cur_rt60
        out_n = max(1, round(len(arr) * scale))
        idx = np.arange(out_n) / scale
        axis = np.arange(len(arr))
        shaped = np.column_stack([np.interp(idx, axis, arr[:, c], right=0.0) for c in range(arr.shape[1])])

    shaped = _apply_lr4_hf_damping(shaped, rt60_s)
    return _rms_normalize(shaped[:, 0] if was_1d else shaped)


def transfer_stereo(mono, cfg, sr=SAMPLE_RATE):
    """Complementary delayed lowpass side; preserve mid and normalize side energy.

    A causal fractional-order one-pole cascade approximates the fitted 1.5 poles.
    Digital-zero gaps stay zero, including the terminal transport silence.
    Coherence is ideal (unity); the measured 0.98 is not independent noise.
    """
    from scipy.special import gammaln
    delay = float(cfg["delay_ms"]) * sr / 1000
    corner, poles = float(cfg["lowpass_hz"]), float(cfg["poles"])
    if delay < 0 or not 0 < corner < sr / 2 or poles <= 0:
        raise ValueError("invalid transfer delay, lowpass or poles")
    a = math.exp(-2 * math.pi * corner / sr)
    k = np.arange(max(2, math.ceil(20 * sr / (2 * math.pi * corner))))
    kernel = np.exp(gammaln(k + poles) - gammaln(poles) - gammaln(k + 1)
                    + k * math.log(a) + poles * math.log1p(-a))
    filtered = lfilter(kernel, [1], mono)
    side = np.interp(np.arange(len(mono)) - delay, np.arange(len(mono)), filtered, left=0)
    side[mono == 0] = 0
    power = np.dot(side, side)
    if power > 0:
        side *= 10 ** (float(cfg["side_mid_db"]) / 20) * math.sqrt(np.dot(mono, mono) / power)
    return np.column_stack((mono + side, mono - side))


def merged(base: dict, override: dict | None) -> dict:
    """Machine defaults with a roll's overrides."""
    return _merged_tables(base, override or {})


# ------------------------------------------------------------------ filters

def one_pole_lowpass(x, hz, sr=SAMPLE_RATE):
    a = math.exp(-2 * math.pi * min(hz, 0.45 * sr) / sr)
    return lfilter([1 - a], [1, -a], x)


def peaking(x, hz, db, q, sr=SAMPLE_RATE):
    """RBJ peaking EQ."""
    sos = peaking_sos(hz, db, q, sr)
    return lfilter(sos[0, :3], sos[0, 3:], x)


def shelf(x, hz, db, sr=SAMPLE_RATE, inverse=False):
    """First-order high shelf: unity at DC, `db` above `hz` (bilinear, prewarped)."""
    g = 10 ** (db / 20)
    k = math.tan(math.pi * hz / sr)
    # H(s) = (g s + w) / (s + w) with w = 1 (normalised); bilinear s = (1 - z^-1)/(k(1 + z^-1))
    b = np.array([g + k, k - g])
    a = np.array([1 + k, k - 1])
    if inverse:
        b, a = a, b
    return lfilter(b / a[0], a / a[0], x)


def butter_sos(order, hz, kind, sr=SAMPLE_RATE):
    return butter(order, hz, btype=kind, fs=sr, output="sos")


def smooth_noise(rng, n, hz, sr=SAMPLE_RATE):
    """Unit-SD lowpassed noise: the slow wandering of a machine's speed."""
    # Generated at a 100 Hz control rate and interpolated: cheap and smooth.
    rate = 100
    steps = int(n / sr * rate) + 4
    w = rng.standard_normal(steps)
    a = math.exp(-2 * math.pi * hz / rate)
    w = lfilter([1 - a], [1, -a], lfilter([1 - a], [1, -a], w))
    w = (w - w.mean()) / (w.std() + 1e-12)
    if _HAS_NUMBA:
        return _interp_linear_rate_numba(np.ascontiguousarray(w, dtype=np.float64), int(n), float(rate) / float(sr))
    return np.interp(np.arange(n) / sr * rate, np.arange(steps), w)


def _rms_normalize(arr: np.ndarray) -> np.ndarray:
    denom = (np.linalg.norm(arr) if arr.ndim == 1 else math.sqrt(float(np.sum(arr ** 2)) / arr.shape[1])) + 1e-20
    return arr / denom


def _ms_width(left: np.ndarray, right: np.ndarray, width: float) -> np.ndarray:
    m, s = 0.5 * (left + right), 0.5 * (left - right) * width
    return np.column_stack((m + s, m - s))


def _room_tone(n: int, tone_hz: float, rng, sr: int) -> np.ndarray:
    return one_pole_lowpass(lfilter([1], [1, -0.995], rng.standard_normal(n)), tone_hz, sr)


def _trim_ir_tail(data: np.ndarray, rate: int, skip_ms: float, sr: int, *, fixed_fade_grid: bool = False) -> np.ndarray:
    if rate != sr:
        g = math.gcd(rate, sr)
        if data.ndim == 1:
            data = resample_poly(data, sr // g, rate // g)
        else:
            data = np.column_stack([resample_poly(data[:, c], sr // g, rate // g) for c in range(data.shape[1])])
    peak = int(np.argmax(np.abs(data) if data.ndim == 1 else np.sum(data ** 2, axis=1)))
    start = peak + int(skip_ms / 1000 * sr)
    fade = int(0.002 * sr)
    tail = data.copy()
    tail[:start] = 0.0
    end_fade = min(len(tail), start + fade)
    if end_fade > start:
        ramp = np.linspace(0, 1, fade)[: end_fade - start] if fixed_fade_grid else np.linspace(0, 1, end_fade - start)
        tail[start:end_fade] *= ramp if data.ndim == 1 else ramp[:, None]
    return _rms_normalize(tail)


# ------------------------------------------------------------------ the room mic

def room_ir(path: Path, skip_ms: float, sr=SAMPLE_RATE) -> np.ndarray:
    """The reverberant tail of an IR file: W channel, at sr, direct peak removed, unit energy."""
    from scipy.io import wavfile
    rate, data = wavfile.read(path)
    data = np.asarray(data, dtype=np.float64)
    if data.ndim > 1:
        data = data[:, 0]
    return _trim_ir_tail(data, rate, skip_ms, sr, fixed_fade_grid=True)


def room_ir_stereo(path: Path, skip_ms: float, sr=SAMPLE_RATE, bformat: str = "fuma") -> np.ndarray:
    """Reverberant tail from a stereo, B-format, or mono IR file, unit RMS energy.

    - 2-channel files return (N, 2) stereo directly.
    - 4-channel B-format files decode a symmetric ±45° cardioid L/R pair using the
      explicit convention `bformat="fuma"` (W, X, Y, Z with FuMa √2 W scaling) or
      `bformat="ambix"` (W, Y, Z, X with SN3D scaling).
    - 1-channel mono files return a 1D (N,) array so `_ensure_stereo_ir` can
      decorrelate them cleanly into stereo.
    """
    from scipy.io import wavfile
    rate, data = wavfile.read(path)
    data = np.asarray(data, dtype=np.float64)
    if data.ndim == 1 or data.shape[1] == 1:
        return _trim_ir_tail(data[:, 0] if data.ndim > 1 else data, rate, skip_ms, sr)
    if data.shape[1] >= 4:
        conv = bformat.lower()
        if conv == "fuma":
            w, x, y = data[:, 0] * math.sqrt(2.0), data[:, 1], data[:, 2]
        elif conv == "ambix":
            w, y, x = data[:, 0], data[:, 1], data[:, 3]
        else:
            raise ValueError(f"unknown B-format convention: {bformat!r} (use 'fuma' or 'ambix')")
        # Coincident ±45° cardioid pair: L = 0.5*(W + (X + Y)/√2), R = 0.5*(W + (X - Y)/√2).
        k = math.sqrt(0.5)
        pair = np.column_stack((0.5 * (w + k * x + k * y), 0.5 * (w + k * x - k * y)))
    else:
        pair = data[:, :2]
    return _trim_ir_tail(pair, rate, skip_ms, sr)


def _ensure_stereo_ir(ir, room_cfg, rng, sr=SAMPLE_RATE) -> np.ndarray:
    """Prepare a shaped (N, 2) room IR from a supplied IR or deterministic synthetic tail."""
    rt60 = room_cfg.get("rt60_s")
    hf_hz = room_cfg.get("hf_damping_hz")
    hf_ratio = room_cfg.get("hf_rt60_ratio")
    width = float(room_cfg.get("stereo_width", 0.85))
    if ir is None:
        # Sample-free synthetic room tail with natural early build-up and stereo decorrelation.
        target = float(rt60) if rt60 else 0.9
        dur_s = max(0.35, min(4.0, target * 1.45))
        n = round(dur_s * sr)
        t = np.arange(n) / sr
        env = (1.0 - np.exp(-t / 0.012)) * np.exp(-t * math.log(1000) / target)
        mid = rng.standard_normal(n) * env
        side = rng.standard_normal(n) * env * width
        pair = np.column_stack((mid + side, mid - side))
        if hf_hz is not None and hf_ratio is not None and abs(float(hf_ratio) - 1.0) >= 1e-6:
            return shape_room_ir(pair, target, sr, hf_hz, hf_ratio)
        return _rms_normalize(pair)

    arr = np.asarray(ir, dtype=np.float64)
    if not np.any(arr):
        return np.zeros((1, 2), dtype=np.float64)
    is_mono = arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] >= 2 and np.allclose(arr[:, 0], arr[:, 1], atol=1e-12))
    if is_mono:
        left = arr if arr.ndim == 1 else arr[:, 0]
        if width > 0 and len(left) > 8:
            right = left.copy()
            for coeff in (0.52, -0.37, 0.29):
                right = lfilter([coeff, 1.0], [1.0, coeff], right)
            pair = _ms_width(left, right, width)
        else:
            pair = np.column_stack((left, left))
    else:
        pair = _ms_width(arr[:, 0], arr[:, 1], width)

    return shape_room_ir(pair, rt60, sr, hf_hz, hf_ratio) if rt60 is not None else _rms_normalize(pair)


def _allpass_dispersion_sos(sr: int, n_sections: int = 24, f_center: float = 1800.0, radius: float = 0.86) -> np.ndarray:
    """Cascaded 2nd-order allpass sections modeling helical-spring group-delay dispersion."""
    w0 = 2.0 * math.pi * min(f_center, 0.4 * sr) / sr
    c = -2.0 * radius * math.cos(w0)
    r2 = radius * radius
    sec = np.array([r2, c, 1.0, 1.0, c, r2], dtype=np.float64)
    return np.tile(sec, (n_sections, 1))


def reverb_send_ir(send_cfg: dict, rng, sr=SAMPLE_RATE) -> np.ndarray:
    """Synthesize a deterministic stereo (N, 2) impulse response for a plate or spring reverb send."""
    kind = str(send_cfg.get("kind", "none")).lower()
    if kind in ("none", ""):
        return np.zeros((1, 2), dtype=np.float64)
    rt60 = float(send_cfg.get("rt60_s", 1.2))
    if rt60 <= 0:
        raise ValueError("send rt60_s must be positive")
    predelay = max(0, round(float(send_cfg.get("predelay_ms", 12.0)) * sr / 1000))
    width = float(send_cfg.get("width", 0.3))
    hp_hz = float(send_cfg.get("hp_hz", 300.0))
    lp_hz = float(send_cfg.get("lp_hz", 5500.0))
    hf_ratio = float(send_cfg.get("hf_rt60_ratio", 0.65))

    dur_s = min(4.5, max(0.4, rt60 * 1.45))
    n = round(dur_s * sr)
    t = np.arange(n) / sr

    if kind == "plate":
        # Dense steel plate: rapid diffusion build-up, two-band decay, gentle 2.8 kHz plate sheen.
        buildup = 1.0 - np.exp(-t / 0.006)
        env_lo = buildup * np.exp(-t * math.log(1000) / rt60)
        env_hi = buildup * np.exp(-t * math.log(1000) / max(0.08, rt60 * hf_ratio))
        w_m = rng.standard_normal(n)
        w_s = rng.standard_normal(n)
        fc_split = min(2200.0, lp_hz * 0.6)
        lo_sos = butter_sos(2, fc_split, "lowpass", sr)
        m_lo = sosfilt(lo_sos, w_m)
        s_lo = sosfilt(lo_sos, w_s)
        mid = m_lo * env_lo + (w_m - m_lo) * env_hi
        side = (s_lo * env_lo + (w_s - s_lo) * env_hi) * width
        pair = np.column_stack((mid + side, mid - side))
        for c in range(2):
            pair[:, c] = peaking(pair[:, c], 2800.0, 2.0, 0.85, sr)
    elif kind == "spring":
        # Three-spring tank: parallel delay echo trains through dispersive allpass stages.
        periods_ms = (29.3, 37.1, 43.7)
        tank_l = np.zeros(n)
        tank_r = np.zeros(n)
        decay_rate = math.log(1000) / rt60
        for idx, p_ms in enumerate(periods_ms):
            step = max(1, round(p_ms * sr / 1000))
            taps = np.arange(step // 2, n, step)
            signs = rng.choice((-1.0, 1.0), size=len(taps))
            amps = signs * np.exp(-t[taps] * decay_rate) * (0.85 + 0.3 * rng.random(len(taps)))
            if idx % 2 == 0:
                tank_l[taps] += amps
                tank_r[taps] += amps * 0.65
            else:
                tank_r[taps] += amps
                tank_l[taps] += amps * 0.65
        # Dispersive allpass cascade creates ~10-20 ms chirp/drip across 300 Hz - 4 kHz.
        disp_sos = _allpass_dispersion_sos(sr, n_sections=24, f_center=1700.0, radius=0.86)
        tank_l = sosfilt(disp_sos, tank_l)
        tank_r = sosfilt(disp_sos, tank_r)
        # Scale subtle diffuse body to -18 dB relative to the echo trains' actual RMS energy.
        env_hi = np.exp(-t * math.log(1000) / max(0.08, rt60 * hf_ratio))
        bed_l = rng.standard_normal(n) * env_hi
        bed_r = rng.standard_normal(n) * env_hi
        tank_rms = math.sqrt(float(np.mean(tank_l ** 2 + tank_r ** 2)) * 0.5) + 1e-20
        bed_rms = math.sqrt(float(np.mean(bed_l ** 2 + bed_r ** 2)) * 0.5) + 1e-20
        bed_scale = tank_rms * 10 ** (-18.0 / 20.0) / bed_rms
        tank_l += bed_l * bed_scale
        tank_r += bed_r * bed_scale
        pair = _ms_width(tank_l, tank_r, width)
    else:
        raise ValueError(f"unknown reverb send kind: {kind}")

    hp_sos = butter_sos(2, hp_hz, "highpass", sr)
    lp_sos = butter_sos(2, lp_hz, "lowpass", sr)
    for c in range(2):
        pair[:, c] = sosfilt(lp_sos, sosfilt(hp_sos, pair[:, c]))
    if predelay > 0:
        pair = np.vstack((np.zeros((predelay, 2)), pair))
    return _rms_normalize(pair)


def _furthest_distance(r, m):
    if not isinstance(r, dict):
        return max(float(r), 0.1)
    low = min(0.0, min(p[1] for p in r["gain_db"]))
    return r["far_m"] / 10 ** (low / (20 * m["direct_exponent"]))


def _direct_field(sig, distance, m, n, sr):
    """Distance-delayed, air-attenuated direct path (static or moving) of length `n`."""
    r0 = m["reference_m"]

    def shaped(r):
        r = max(float(r), 0.1)
        corner = m["hf_corner_hz"] / (r / r0) ** m["hf_exponent"]
        return one_pole_lowpass(sig, corner, sr) * (r0 / r) ** m["direct_exponent"]

    if isinstance(distance, dict):
        points = np.asarray(distance["gain_db"])
        gain = np.interp(np.arange(n) / sr, points[:, 0], points[:, 1])
        low, high = min(0.0, points[:, 1].min()), max(5.0, points[:, 1].max())
        far = distance["far_m"] / 10 ** (low / (20 * m["direct_exponent"]))
        near = distance["far_m"] / 10 ** (high / (20 * m["direct_exponent"]))
        weight = np.clip((10 ** (gain / 20) - 10 ** (low / 20)) /
                         (10 ** (high / 20) - 10 ** (low / 20)), 0, 1)
        position = distance["far_m"] / 10 ** (gain / (20 * m["direct_exponent"]))
        movement = np.clip((far - position) / (far - near), 0, 1)
        far_delay = round(far / m["speed_of_sound"] * sr)
        near_delay = round(near / m["speed_of_sound"] * sr)
        source = np.arange(n) - (far_delay + (near_delay - far_delay) * movement)
        axis = np.arange(len(sig))
        # One moving propagation path, not two delayed copies that comb-filter.
        moving = np.interp(source, axis, shaped(far), left=0, right=0) * (1 - weight)
        moving += np.interp(source, axis, shaped(near), left=0, right=0) * weight
        return moving
    delay = round(max(float(distance), 0.1) / m["speed_of_sound"] * sr)
    field = shaped(distance)
    path = np.zeros(n)
    end = min(n, delay + len(field))
    path[delay:end] = field[: end - delay]
    return path


def mic(stems, distances, cfg, ir, rng, sr=SAMPLE_RATE):
    """One microphone hearing every stem (mono arrays) at its distance in the room."""
    m, room = cfg["mic"], cfg["room"]
    dry_n = max(len(s) for s in stems)
    max_delay = round(max(_furthest_distance(r, m) for r in distances) / m["speed_of_sound"] * sr)
    n = max(dry_n + len(ir) - 1, dry_n + max_delay)
    direct = np.zeros(n)
    dry = np.zeros(n)
    for signal, distance in zip(stems, distances):
        dry[: len(signal)] += signal
        direct += _direct_field(signal, distance, m, n, sr)
    # Overlap-add: one full-length FFT of the program would hold several copies of it at once.
    wet = oaconvolve(dry, ir)[:n] * 10 ** (room["wet_db"] / 20)
    out = direct + wet
    if room.get("tone_dbfs") is not None:
        tone = _room_tone(n, room["tone_hz"], rng, sr)
        tone *= 10 ** (room["tone_dbfs"] / 20) / (tone.std() + 1e-20)
        out = out + tone * _program_rms(out)  # room tone relative to the program's level
    return sosfilt(butter_sos(2, m["highpass_hz"], "highpass", sr), out)


def _program_rms(x, sr=SAMPLE_RATE):
    """95th-percentile RMS over 400 ms blocks (mono 1D or stereo 2D)."""
    block = int(0.4 * sr)
    if x.ndim == 2:
        arr = np.ascontiguousarray(x, dtype=np.float64)
        n = len(arr)
        if n == 0:
            return 0.0
        if _HAS_NUMBA:
            if n < block:
                rms = float(_block_rms_stereo_numba(arr, n)[0])
                return rms if rms > 1e-4 else 0.0
            rms = _block_rms_stereo_numba(arr, block)
        else:
            power = 0.5 * np.sum(arr ** 2, axis=1)
            usable = len(power) // block * block
            if usable == 0:
                rms_v = math.sqrt(float(np.mean(power)))
                return rms_v if rms_v > 1e-4 else 0.0
            rms = np.sqrt(np.mean(power[:usable].reshape(-1, block), axis=1))
            if usable < len(power):
                rms = np.append(rms, math.sqrt(float(np.mean(power[usable:]))))
        active = rms[rms > max(1e-4, float(rms.max(initial=0)) * 1e-3)]
        return float(np.percentile(active, 95)) if len(active) else 0.0
    power = x ** 2
    usable = len(power) // block * block
    if usable == 0:
        rms = math.sqrt(float(np.mean(power))) if len(power) else 0.0
        return rms if rms > 1e-4 else 0.0
    rms = np.sqrt(np.mean(power[:usable].reshape(-1, block), axis=1))
    if usable < len(power):
        rms = np.append(rms, math.sqrt(float(np.mean(power[usable:]))))
    # Below -80 dBFS is not playing; also exclude blocks 60 dB below the peak.
    active = rms[rms > max(1e-4, float(rms.max(initial=0)) * 1e-3)]
    return float(np.percentile(active, 95)) if len(active) else 0.0


_program_rms_stereo = _program_rms


# ------------------------------------------------------------------ tape

def _saturate_tape_channel(ch, t, sr):
    k, b = float(t["drive"]), float(t["asymmetry"])
    e = shelf(ch, t["emphasis_hz"], t["emphasis_db"], sr)
    if _HAS_NUMBA:
        _tanh_sat_inplace_numba(e, k, b)
    else:
        slope = k * (1 - math.tanh(k * b) ** 2)
        e = (np.tanh(k * (e + b)) - math.tanh(k * b)) / slope
    return shelf(e, t["emphasis_hz"], t["emphasis_db"], sr, inverse=True)


def record(x, cfg, sr=SAMPLE_RATE):
    """Mono or stereo program at operating level, optional bus leveling, pre-emphasised saturation and crosstalk."""
    t = cfg["tape"]
    level = _program_rms(x, sr)
    if level == 0:
        return np.zeros_like(x)
    target = 10 ** (t["operating_level_dbfs"] / 20)
    x = x * (target / level)
    if x.ndim == 1:
        return _saturate_tape_channel(x, t, sr)
    x = _bus_compress_stereo(x, t, sr)
    post_level = _program_rms(x, sr)
    if post_level > 0:
        x = x * (target / post_level)
    out = np.column_stack([_saturate_tape_channel(x[:, c], t, sr) for c in range(2)])
    xt_db = t.get("crosstalk_db")
    if xt_db is not None and float(xt_db) > -120:
        xt = 10 ** (float(xt_db) / 20)
        norm = 1.0 / math.sqrt(1.0 + xt ** 2)
        out = np.column_stack(((out[:, 0] + xt * out[:, 1]) * norm, (out[:, 1] + xt * out[:, 0]) * norm))
    return out


record_stereo = record


def speed_curve(n, cfg, rng, sr=SAMPLE_RATE):
    """Relative tape speed (1 = nominal) per output sample: offset, wow and flutter."""
    t = np.arange(n) / sr
    ratio = np.full(n, 2 ** (cfg["speed_cents"] / 1200))
    for name in ("wow", "flutter"):
        w = cfg[name]
        rate = w["hz"] * (1 + w["wander"] * 0.5 * smooth_noise(rng, n, w["wander_hz"], sr))
        depth = w["cents"] * np.clip(1 + w["wander"] * smooth_noise(rng, n, w["wander_hz"], sr), 0, None)
        phase = 2 * np.pi * np.cumsum(rate) / sr + rng.uniform(0, 2 * np.pi)
        ratio *= np.exp(CENTS * depth * np.sin(phase))
    return ratio, t


def splice(rolls, changes, cfg_by_roll, rng, sr=SAMPLE_RATE):
    """Play recorded mono or stereo rolls in turn on a shared transport speed curve."""
    stops = [i for i, c in enumerate(changes) if c["roll"] == "stop"]
    if stops and stops != [len(changes) - 1]:
        raise ValueError("tape stop must occur at most once and be last")
    if any(c["roll"] not in rolls and c["roll"] != "stop" for c in changes):
        raise ValueError("unknown tape roll")
    if any(float(c.get("gap_s", 0)) < 0 for c in changes):
        raise ValueError("tape gaps must be nonnegative")
    if any(float(c["at_s"]) <= (float(changes[i - 1]["at_s"]) if i else 0)
           for i, c in enumerate(changes)):
        raise ValueError("tape changes must be strictly increasing")
    first = "A" if "A" in rolls else next(iter(rolls))
    stereo = rolls[first].ndim == 2
    plan = [{"roll": first, "start": 0.0, "gap": 0.0}]
    for c in changes:
        plan.append({"roll": c["roll"], "start": float(c["at_s"]), "gap": float(c.get("gap_s", 0.0))})
    length = max(len(r) for r in rolls.values())
    pieces, records = [], []
    zeros = lambda count: np.zeros((count, 2)) if stereo else np.zeros(count)
    for i, seg in enumerate(plan):
        if seg["roll"] == "stop":
            records.append({"roll": "stop", "output_start_s": round(sum(len(q) for q in pieces) / sr, 4),
                            "seconds": 1.5})
            pieces.append(zeros(round(1.5 * sr)))
            break
        cfg = cfg_by_roll[seg["roll"]]
        p = cfg["transport"]
        source = rolls[seg["roll"]]
        position = seg["start"] + seg["gap"]
        if i:
            gap = round(seg["gap"] * sr)
            pieces.append(zeros(gap))
        end = plan[i + 1]["start"] if i + 1 < len(plan) else length / sr + 0.5
        out_n = (round(end * sr) - round(seg["start"] * sr) - (gap if i else 0)
                 if i + 1 < len(plan) else int(round((length / sr - position) * sr)))
        if out_n <= 0:
            raise ValueError("tape gap consumes the next segment")
        if i + 1 == len(plan):
            # Generate enough playback to reach the source end, then trim at its
            # integrated speed. Keep the start ramp inside that integration.
            budget = max(out_n, round(out_n / 2 ** (cfg["speed_cents"] / 1200) * 1.25 + sr))
            while True:
                ratio, _ = speed_curve(budget, cfg, rng, sr)
                if i:
                    k = min(budget, round(p["start_s"] * sr))
                    ratio[:k] *= np.linspace(p["start_speed"], 1.0, k)
                integrated = np.cumsum(ratio)
                if integrated[-1] >= len(source) - position * sr:
                    break
                budget *= 2
            out_n = int(np.searchsorted(integrated, len(source) - position * sr)) + 1
            ratio = ratio[:out_n]
        else:
            ratio, _ = speed_curve(out_n, cfg, rng, sr)
        env = np.ones(out_n)
        if i:  # the machine starts: speed rises into place
            k = min(out_n, int(p["start_s"] * sr))
            ramp = np.linspace(p["start_speed"], 1.0, k)
            if i + 1 < len(plan):
                ratio[:k] *= ramp
            fade_n = min(out_n, int(0.004 * sr))
            env[:fade_n] = np.linspace(0, 1, int(0.004 * sr))[:fade_n]
        if i + 1 < len(plan):  # the machine stops: speed falls, then the sound is gone
            k = min(out_n, int(p["stop_s"] * sr))
            ratio[out_n - k:] *= np.linspace(1.0, p["stop_speed"], k) ** 2
            f = min(out_n, int(p["stop_fade_s"] * sr))
            env[out_n - f:] *= np.linspace(1, 0, f) ** 2
        read = position * sr + np.concatenate(([0.0], np.cumsum(ratio[:-1])))
        is_last = i + 1 == len(plan)
        if stereo:
            if _HAS_NUMBA:
                y = _interp_unit_stereo_numba(
                    np.ascontiguousarray(read, dtype=np.float64),
                    np.ascontiguousarray(source, dtype=np.float64),
                    is_last,
                )
            else:
                axis = np.arange(len(source))
                y = np.column_stack([
                    np.interp(read, axis, source[:, c], left=0.0, right=float(source[-1, c]) if is_last else 0.0)
                    for c in range(2)
                ])
        else:
            axis = np.arange(len(source))
            y = np.interp(read, axis, source, left=0.0, right=float(source[-1]) if is_last else 0.0)
        out_offset_s = sum(len(q) for q in pieces) / sr
        if stereo:
            y = playback_colour_stereo(y, cfg, rng, sr, output_offset_s=out_offset_s) * env[:, None]
        else:
            y = playback_colour(y, cfg, rng, sr) * env
        records.append({"roll": seg["roll"], "program_start_s": round(position, 4),
                        "output_start_s": round(out_offset_s, 4),
                        "seconds": round(out_n / sr, 4)})
        pieces.append(y)
    return (np.vstack(pieces) if stereo else np.concatenate(pieces)), records


splice_stereo = splice


def playback_colour(y, cfg, rng, sr=SAMPLE_RATE, output_offset_s=0.0):
    t = cfg["tape"]
    lp_sos = butter_sos(2, t["lowpass_hz"], "lowpass", sr)
    hiss_db = float(t["hiss_dbfs"])
    add_hiss = hiss_db > -250.0
    if add_hiss:
        hiss_sos = np.vstack((
            butter_sos(1, t["hiss_highpass_hz"], "highpass", sr),
            butter_sos(2, t["hiss_lowpass_hz"], "lowpass", sr),
        ))
        noise_fade = cfg.get("_noise_fade")
        fade_env = _noise_fade_env(len(y), sr, (noise_fade[0] - output_offset_s, noise_fade[1])) if noise_fade is not None else None

    def colour_channel(ch):
        ch = peaking(ch, t["head_bump_hz"], t["head_bump_db"], t["head_bump_q"], sr)
        ch = sosfilt(lp_sos, ch)
        if add_hiss:
            hiss = rng.standard_normal(len(ch))
            hiss = sosfilt(hiss_sos, hiss)
            hiss *= 10 ** (hiss_db / 20) / (hiss.std() + 1e-20)
            if fade_env is not None:
                hiss *= fade_env
            ch += hiss
        return ch

    if y.ndim == 1:
        return colour_channel(y)
    out = np.empty_like(y)
    for c in range(y.shape[1]):
        out[:, c] = colour_channel(y[:, c])
    return out


playback_colour_stereo = playback_colour


def render(stems, rolls, changes, cfg, ir, seed, sr=SAMPLE_RATE):
    """stems: [(name, mono array)]; rolls: {roll: {"distances": {name: m}, overrides…}}.

    Returns (audio, report). Mono presets (`channels = 1`, default) return a 1D
    array; stereo presets (`channels = 2`) return a 2D (frames, 2) array.
    """
    if int(cfg.get("channels", 1)) == 2:
        return finish_stereo_rolls(prepare_stereo_rolls(stems, rolls, cfg, ir, seed, sr), rolls, changes, cfg, sr)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x7A9E]))
    recorded, cfg_by_roll = {}, {}
    report = {"rolls": {}}
    signals = [s for _, s in stems]
    for name, roll in rolls.items():
        rcfg = merged(cfg, {k: v for k, v in roll.items() if k != "distances"})
        default_d = rcfg["mic"]["default_distance_m"]
        dist = [roll.get("distances", {}).get(n, default_d) for n, _ in stems]
        roll_ir = shape_room_ir(ir, rcfg["room"].get("rt60_s"), sr)
        captured = mic(signals, dist, rcfg, roll_ir, rng, sr)
        report["rolls"][name] = {n: d for (n, _), d in zip(stems, dist)}
        recorded[name] = record(captured, rcfg, sr)
        cfg_by_roll[name] = rcfg
    y, segments = splice(recorded, changes, cfg_by_roll, rng, sr)
    report["segments"] = segments
    return y, report


# ------------------------------------------------------------------ stereo chain

@_njit(cache=True)
def _interp_linear_rate_numba(w, n, scale):
    out = np.empty(n, dtype=np.float64)
    last = len(w) - 1
    for i in range(n):
        x = i * scale
        if x <= 0.0:
            out[i] = w[0]
        elif x >= last:
            out[i] = w[last]
        else:
            idx = int(x)
            f = x - idx
            out[i] = w[idx] + f * (w[idx + 1] - w[idx])
    return out


@_njit(cache=True)
def _block_power_stereo_numba(x, hop):
    n = x.shape[0]
    n_blocks = (n + hop - 1) // hop
    out = np.empty(n_blocks, dtype=np.float64)
    inv_2h = 0.5 / hop
    for b in range(n_blocks):
        i0 = b * hop
        i1 = i0 + hop
        if i1 > n:
            i1 = n
        acc = 0.0
        for i in range(i0, i1):
            l = x[i, 0]
            r = x[i, 1]
            acc += l * l + r * r
        out[b] = acc * inv_2h
    return out


@_njit(cache=True)
def _apply_block_gain_stereo_numba(x, gain_blk, hop):
    n = x.shape[0]
    n_blocks = len(gain_blk)
    out = np.empty((n, 2), dtype=np.float64)
    inv_hop = 1.0 / hop
    for i in range(n):
        u = i * inv_hop + 0.5
        if u <= 0.0:
            g = 1.0
        elif u >= n_blocks:
            g = gain_blk[n_blocks - 1]
        else:
            idx = int(u)
            f = u - idx
            g0 = 1.0 if idx == 0 else gain_blk[idx - 1]
            g1 = gain_blk[idx]
            g = g0 + f * (g1 - g0)
        out[i, 0] = x[i, 0] * g
        out[i, 1] = x[i, 1] * g
    return out


@_njit(cache=True)
def _tanh_sat_inplace_numba(e, k, b):
    tb = math.tanh(k * b)
    inv_slope = 1.0 / (k * (1.0 - tb * tb))
    for i in range(len(e)):
        e[i] = (math.tanh(k * (e[i] + b)) - tb) * inv_slope


@_njit(cache=True)
def _interp_unit_stereo_numba(read, source, use_right_edge):
    n = len(read)
    m = source.shape[0]
    last = m - 1
    out = np.empty((n, 2), dtype=np.float64)
    r0 = source[last, 0] if use_right_edge else 0.0
    r1 = source[last, 1] if use_right_edge else 0.0
    for i in range(n):
        r = read[i]
        if r < 0.0:
            out[i, 0] = 0.0
            out[i, 1] = 0.0
        elif r > last:
            out[i, 0] = r0
            out[i, 1] = r1
        elif r == last:
            out[i, 0] = source[last, 0]
            out[i, 1] = source[last, 1]
        else:
            idx = int(r)
            f = r - idx
            out[i, 0] = source[idx, 0] + f * (source[idx + 1, 0] - source[idx, 0])
            out[i, 1] = source[idx, 1] + f * (source[idx + 1, 1] - source[idx, 1])
    return out


@_njit(cache=True)
def _block_rms_stereo_numba(x, block):
    n = x.shape[0]
    n_full = n // block
    has_rem = (n % block) != 0
    out = np.empty(n_full + (1 if has_rem else 0), dtype=np.float64)
    inv_2b = 0.5 / block
    for b in range(n_full):
        i0 = b * block
        acc = 0.0
        for i in range(i0, i0 + block):
            l = x[i, 0]
            r = x[i, 1]
            acc += l * l + r * r
        out[b] = math.sqrt(acc * inv_2b)
    if has_rem:
        i0 = n_full * block
        rem = n - i0
        acc = 0.0
        for i in range(i0, n):
            l = x[i, 0]
            r = x[i, 1]
            acc += l * l + r * r
        out[n_full] = math.sqrt(acc * (0.5 / rem))
    return out


@_njit(cache=True)
def _smooth_power_env(blk_pow, a_atk, a_rel):
    n = len(blk_pow)
    env_pow = np.empty(n, dtype=np.float64)
    cur = 0.0
    one_m_atk = 1.0 - a_atk
    one_m_rel = 1.0 - a_rel
    for i in range(n):
        val = blk_pow[i]
        if val > cur:
            cur = a_atk * cur + one_m_atk * val
        else:
            cur = a_rel * cur + one_m_rel * val
        env_pow[i] = cur
    return env_pow


def _noise_fade_env(n: int, sr: int, noise_fade: tuple[float, float] | None) -> np.ndarray | None:
    """Quadratic fade-out envelope (1 -> 0) for room tone and tape hiss at natural endings."""
    if noise_fade is None:
        return None
    start_s, fade_s = float(noise_fade[0]), float(noise_fade[1])
    i0 = max(0, round(start_s * sr))
    length = max(1, round(fade_s * sr))
    i1 = min(n, i0 + length)
    env = np.ones(n, dtype=np.float64)
    if i0 < n:
        ramp = np.linspace(1.0, 0.0, length) ** 2
        env[i0:i1] = ramp[: i1 - i0]
        if i1 < n:
            env[i1:] = 0.0
    return env


def _pan_gains(pan: float) -> tuple[float, float]:
    """Constant-power stereo pan gains with unity center (L=R=1 at pan=0)."""
    theta = (float(np.clip(pan, -1.0, 1.0)) + 1.0) * (math.pi / 4.0)
    return math.sqrt(2.0) * math.cos(theta), math.sqrt(2.0) * math.sin(theta)


def _mic_stereo_dry_and_tone(stems, distances, pans, room_sends, send_levels, cfg, ir_stereo, send_ir, rng, sr=SAMPLE_RATE):
    """Build the high-passed music bus and unit-RMS room tone separately for ending reuse."""
    m, room = cfg["mic"], cfg["room"]
    send_cfg = cfg.get("send") or {}
    dry_n = max(len(s) for s in stems)
    max_delay = round(max(_furthest_distance(r, m) for r in distances) / m["speed_of_sound"] * sr)
    ir_len = len(ir_stereo) if ir_stereo is not None and np.any(ir_stereo) else 1
    send_len = len(send_ir) if send_ir is not None and np.any(send_ir) else 1
    n = max(dry_n + ir_len - 1, dry_n + send_len - 1, dry_n + max_delay)

    direct = np.zeros((n, 2), dtype=np.float64)
    room_bus = np.zeros((n, 2), dtype=np.float64)
    send_bus = np.zeros(n, dtype=np.float64)
    pan_spread = float(m.get("pan_spread", 1.0))
    pan_coupling = float(room.get("pan_coupling", 0.35))

    for signal, distance, pan, r_send, s_lvl in zip(stems, distances, pans, room_sends, send_levels):
        sig = np.asarray(signal, dtype=np.float64)
        pan_eff = float(np.clip(float(pan) * pan_spread, -1.0, 1.0))
        gl, gr = _pan_gains(pan_eff)
        rgl, rgr = _pan_gains(pan_eff * pan_coupling)
        rs = float(r_send)
        if rs > 0:
            room_bus[: len(sig), 0] += sig * (rs * rgl)
            room_bus[: len(sig), 1] += sig * (rs * rgr)
        sl = float(s_lvl)
        if sl > 0:
            send_bus[: len(sig)] += sig * sl
        path = _direct_field(sig, distance, m, n, sr)
        direct[:, 0] += path * gl
        direct[:, 1] += path * gr

    out = direct
    if ir_stereo is not None and np.any(ir_stereo) and room.get("wet_db") is not None:
        wet_gain = 10 ** (float(room["wet_db"]) / 20)
        for c in range(2):
            out[:, c] += oaconvolve(room_bus[:, c], ir_stereo[:, c])[:n] * wet_gain

    if (send_ir is not None and np.any(send_ir)
            and send_cfg.get("wet_db") is not None and np.any(send_bus)):
        send_gain = 10 ** (float(send_cfg["wet_db"]) / 20)
        for c in range(2):
            out[:, c] += oaconvolve(send_bus, send_ir[:, c])[:n] * send_gain

    # Low-end mono cohesion: keep bass anchored to center without altering Mid.
    low_mono_hz = float(m.get("low_mono_hz", 0.0))
    if low_mono_hz > 0:
        mid = 0.5 * (out[:, 0] + out[:, 1])
        side = 0.5 * (out[:, 0] - out[:, 1])
        side = sosfilt(butter_sos(1, low_mono_hz, "highpass", sr), side)
        out[:, 0] = mid + side
        out[:, 1] = mid - side

    # Optional mic capsule/preamp presence contour.
    pres_db = float(m.get("presence_db", 0.0))
    if abs(pres_db) > 1e-6:
        pres_hz = float(m.get("presence_hz", 2800.0))
        pres_q = float(m.get("presence_q", 0.9))
        for c in range(2):
            out[:, c] = peaking(out[:, c], pres_hz, pres_db, pres_q, sr)

    unit_tone = None
    bus_rms = 0.0
    if room.get("tone_dbfs") is not None:
        tone_m = _room_tone(n, room["tone_hz"], rng, sr)
        tone_s = _room_tone(n, room["tone_hz"], rng, sr)
        tw = float(room.get("stereo_width", 0.7)) * 0.5
        unit_tone = np.column_stack((tone_m + tone_s * tw, tone_m - tone_s * tw))
        tone_rms = math.sqrt(float(np.mean(unit_tone ** 2))) + 1e-20
        unit_tone /= tone_rms
        bus_rms = _program_rms(out, sr)

    hp_sos = butter_sos(2, m["highpass_hz"], "highpass", sr)
    for c in range(2):
        out[:, c] = sosfilt(hp_sos, out[:, c])
    return out, unit_tone, bus_rms, hp_sos


def mic_stereo(stems, distances, pans, room_sends, send_levels, cfg, ir_stereo, send_ir, rng, sr=SAMPLE_RATE):
    """Close/spot microphones plus a stereo room pair and an optional plate/spring send."""
    hp_bus, unit_tone, bus_rms, hp_sos = _mic_stereo_dry_and_tone(
        stems, distances, pans, room_sends, send_levels, cfg, ir_stereo, send_ir, rng, sr,
    )
    tone_dbfs = cfg["room"].get("tone_dbfs")
    if unit_tone is not None and tone_dbfs is not None and bus_rms > 0.0:
        tone = unit_tone * (10 ** (float(tone_dbfs) / 20) * bus_rms)
        fade_env = _noise_fade_env(len(tone), sr, cfg.get("_noise_fade"))
        if fade_env is not None:
            tone = tone * fade_env[:, None]
        return hp_bus + sosfilt(hp_sos, tone, axis=0)
    return hp_bus


def _bus_compress_stereo(x, t_cfg, sr=SAMPLE_RATE):
    """Linked stereo soft-knee RMS bus leveler (linear-power detector, silence-independent attack)."""
    ratio = float(t_cfg.get("comp_ratio", 1.0))
    if ratio <= 1.0:
        return x
    thresh = float(t_cfg.get("comp_threshold_db", -20.0))
    atk_ms = max(1.0, float(t_cfg.get("comp_attack_ms", 25.0)))
    rel_ms = max(10.0, float(t_cfg.get("comp_release_ms", 220.0)))
    knee = 4.0

    hop = max(1, round(0.005 * sr))
    n = len(x)
    n_blocks = (n + hop - 1) // hop
    if _HAS_NUMBA:
        arr = np.ascontiguousarray(x, dtype=np.float64)
        blk_pow = _block_power_stereo_numba(arr, hop)
    else:
        pad = n_blocks * hop - n
        power = 0.5 * np.sum(x ** 2, axis=1)
        if pad:
            power = np.pad(power, (0, pad))
        blk_pow = np.mean(power.reshape(n_blocks, hop), axis=1)

    # Smooth linear power so attack time is invariant to preceding silence depth.
    dt = hop / sr
    a_atk = math.exp(-dt / (atk_ms / 1000.0))
    a_rel = math.exp(-dt / (rel_ms / 1000.0))
    env_pow = _smooth_power_env(blk_pow, a_atk, a_rel)
    env = 10.0 * np.log10(env_pow + 1e-20)

    over = env - thresh
    gr = np.zeros_like(env)
    in_knee = (over > -knee / 2.0) & (over < knee / 2.0)
    above = over >= knee / 2.0
    slope = 1.0 - 1.0 / ratio
    gr[in_knee] = -slope * ((over[in_knee] + knee / 2.0) ** 2) / (2.0 * knee)
    gr[above] = -slope * over[above]

    gain_blk = 10.0 ** (gr / 20.0)
    if _HAS_NUMBA:
        return _apply_block_gain_stereo_numba(arr, gain_blk, hop)
    centers = np.r_[-0.5 * hop, (np.arange(n_blocks) + 0.5) * hop]
    gain = np.interp(np.arange(n), centers, np.r_[1.0, gain_blk])
    return x * gain[:, None]


def prepare_stereo_rolls(stems, rolls, cfg, ir, seed, sr=SAMPLE_RATE):
    """Run the deterministic room/reverb/mic stage once per roll and snapshot splice RNG state."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x7A9E]))
    roll_meta_keys = {"distances", "pans", "room_sends", "send_levels"}
    prepared, report_rolls = {}, {}
    for name, roll in rolls.items():
        rcfg = merged(cfg, {k: v for k, v in roll.items() if k not in roll_meta_keys})
        default_d = rcfg["mic"]["default_distance_m"]
        default_rs = float(rcfg["room"].get("default_send", 1.0))
        default_sl = float((rcfg.get("send") or {}).get("default_level", 0.0))
        dist = [roll.get("distances", {}).get(n, default_d) for n, _ in stems]
        pans = [roll.get("pans", {}).get(n, 0.0) for n, _ in stems]
        room_sends = [roll.get("room_sends", {}).get(n, default_rs) for n, _ in stems]
        send_levels = [roll.get("send_levels", {}).get(n, default_sl) for n, _ in stems]
        roll_ir = _ensure_stereo_ir(ir, rcfg["room"], rng, sr)
        send_ir = reverb_send_ir(rcfg.get("send") or {}, rng, sr)
        prepared[name] = _mic_stereo_dry_and_tone(
            [s for _, s in stems], dist, pans, room_sends, send_levels,
            rcfg, roll_ir, send_ir, rng, sr,
        )
        report_rolls[name] = {
            n: {"distance_m": d, "pan": p, "room_send": rs, "send": sl}
            for (n, _), d, p, rs, sl in zip(stems, dist, pans, room_sends, send_levels)
        }
    return prepared, report_rolls, copy.deepcopy(rng.bit_generator.state)


def finish_stereo_rolls(prepared_bundle, rolls, changes, cfg, sr=SAMPLE_RATE):
    """Apply room-tone level/fade, record saturation, and tape splicing to prepared rolls."""
    prepared, report_rolls, rng_state = prepared_bundle
    roll_meta_keys = {"distances", "pans", "room_sends", "send_levels"}
    recorded, cfg_by_roll = {}, {}
    for name, roll in rolls.items():
        rcfg = merged(cfg, {k: v for k, v in roll.items() if k not in roll_meta_keys})
        hp_bus, unit_tone, bus_rms, hp_sos = prepared[name]
        tone_dbfs = rcfg["room"].get("tone_dbfs")
        if unit_tone is not None and tone_dbfs is not None and float(tone_dbfs) > -200.0 and bus_rms > 0.0:
            tone = unit_tone * (10 ** (float(tone_dbfs) / 20) * bus_rms)
            fade_env = _noise_fade_env(len(tone), sr, rcfg.get("_noise_fade"))
            if fade_env is not None:
                tone = tone * fade_env[:, None]
            captured = hp_bus + sosfilt(hp_sos, tone, axis=0)
        else:
            captured = hp_bus
        recorded[name] = record_stereo(captured, rcfg, sr)
        cfg_by_roll[name] = rcfg
    rng = np.random.default_rng()
    rng.bit_generator.state = copy.deepcopy(rng_state)
    y, segments = splice_stereo(recorded, changes, cfg_by_roll, rng, sr)
    return y, {"rolls": copy.deepcopy(report_rolls), "channels": 2, "segments": segments}
