"""Small valve amplifier, loudspeaker cabinet, optical tremolo and dispersive spring tank.

One shared stage for electric instruments (electric guitar, electric viola).
All nonlinear and time-varying stages support 1D `[frames]` and 2D `[owners, frames]`
inputs with source-attributed instantaneous gain so summing stems matches processing
their sum. No recorded impulse responses enter synthesis.
"""
from __future__ import annotations

from functools import lru_cache
import math
import tomllib

import numpy as np
from numba import njit
from scipy.signal import butter, lfilter, resample_poly, sosfilt
from soundbench.scripts.paths import ROOMS, merged

SR = 48000
CONFIG = ROOMS / "amplifier.toml"

SPEAKER_PRESETS = {
    "combo-10": dict(
        highpass_hz=125.0, resonance_hz=165.0, resonance_db=3.2, resonance_q=1.1,
        mid_dip_hz=535.0, mid_dip_db=-2.6, mid_dip_q=0.85,
        presence_hz=3200.0, presence_db=2.2, presence_q=1.0,
        lowpass_hz=5600.0, lowpass_order=3,
    ),
    "combo-10-presence": dict(
        highpass_hz=155.0, resonance_hz=162.0, resonance_db=6.0, resonance_q=1.1,
        mid_dip_hz=1350.0, mid_dip_db=-5.5, mid_dip_q=0.75,
        presence_hz=4400.0, presence_db=9.5, presence_q=1.1,
        lowpass_hz=7200.0, lowpass_order=3,
    ),
    "combo-12": dict(
        highpass_hz=95.0, resonance_hz=130.0, resonance_db=3.5, resonance_q=1.1,
        mid_dip_hz=550.0, mid_dip_db=-2.8, mid_dip_q=0.85,
        presence_hz=2850.0, presence_db=5.5, presence_q=1.4,
        lowpass_hz=6200.0, lowpass_order=3,
    ),
    "open-back": dict(
        highpass_hz=140.0, resonance_hz=158.0, resonance_db=5.0, resonance_q=1.1,
        mid_dip_hz=1250.0, mid_dip_db=-4.5, mid_dip_q=0.75,
        presence_hz=4550.0, presence_db=10.0, presence_q=1.15,
        lowpass_hz=7400.0, lowpass_order=3,
    ),
    "flat": dict(
        highpass_hz=40.0, resonance_hz=100.0, resonance_db=0.0, resonance_q=1.0,
        mid_dip_hz=500.0, mid_dip_db=0.0, mid_dip_q=1.0,
        presence_hz=2500.0, presence_db=0.0, presence_q=1.0,
        lowpass_hz=12000.0, lowpass_order=2,
    ),
    "bypass": None,
}


@lru_cache(maxsize=4)
def _amp_presets():
    if not CONFIG.exists():
        return {}
    return tomllib.loads(CONFIG.read_text())


def load_amp_preset(name="combo-clean"):
    """Load a named amplifier preset table from soundbench/rooms/amplifier.toml."""
    table = _amp_presets()
    base = {k: v for k, v in table.items() if k != "preset"}
    if not name or name == "default":
        return base
    presets = table.get("preset", {})
    if name not in presets:
        raise ValueError(f"unknown amplifier preset {name!r}; choose from {', '.join(sorted(presets))}")
    return merged(base, presets[name])


def _peaking_sos(fc, gain_db, q, sr=SR):
    if abs(gain_db) < 1e-6 or not (20.0 < fc < sr * 0.48):
        return None
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / sr
    alpha = math.sin(w0) / (2.0 * q)
    cw = math.cos(w0)
    b0 = 1.0 + alpha * a
    b1 = -2.0 * cw
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * cw
    a2 = 1.0 - alpha / a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _highshelf_sos(fc, gain_db, slope=0.7, sr=SR):
    if abs(gain_db) < 1e-6 or not (20.0 < fc < sr * 0.48):
        return None
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / sr
    cw = math.cos(w0)
    sw = math.sin(w0)
    alpha = sw / 2.0 * math.sqrt((a + 1.0 / a) * (1.0 / slope - 1.0) + 2.0)
    t = 2.0 * math.sqrt(a) * alpha
    b0 = a * ((a + 1.0) + (a - 1.0) * cw + t)
    b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cw)
    b2 = a * ((a + 1.0) + (a - 1.0) * cw - t)
    a0 = (a + 1.0) - (a - 1.0) * cw + t
    a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cw)
    a2 = (a + 1.0) - (a - 1.0) * cw - t
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


@njit(cache=True)
def _sag_gains(total, threshold, amount, attack, release):
    """Smooth rectifier B+ power-supply sag gain envelope."""
    n = len(total)
    out = np.ones(n)
    env = 0.0
    for i in range(n):
        level = abs(total[i])
        alpha = attack if level > env else release
        env = alpha * env + (1.0 - alpha) * level
        if env > threshold:
            excess = (env - threshold) / (threshold + 1e-12)
            out[i] = 1.0 / (1.0 + amount * excess)
    return out


def tone_stack_stage(y, tone=0.65, bright=0.0, sr=SR):
    """Passive amplifier tone voicing plus Vox/Fender bright top-boost circuit.

    `tone` in [0, 1]: 0 dark warm, 0.55 vintage neutral, 1.0 bright open.
    `bright` in [0, 1] (scalar or per-sample 1D array): blends in a bright-cap /
    top-boost presence shelf (+12 dB at 2.4-6 kHz) cleanly without ultrasonic fizz.
    """
    tone = float(np.clip(tone, 0.0, 1.0))
    mono = y.ndim == 1
    y = np.atleast_2d(np.asarray(y, dtype=np.float64))
    n = y.shape[1]
    if n == 0:
        return y[0] if mono else y
    sos_parts = [butter(2, 35.0, "highpass", fs=sr, output="sos")]
    shelf_db = (tone - 0.55) * 10.0
    shelf = _highshelf_sos(1400.0, shelf_db, slope=0.65, sr=sr)
    if shelf is not None:
        sos_parts.append(shelf)
    if tone < 0.55:
        lp_hz = 1400.0 * (9000.0 / 1400.0) ** (tone / 0.55)
        sos_parts.append(butter(1, min(lp_hz, sr * 0.45), "lowpass", fs=sr, output="sos"))
    base = sosfilt(np.vstack(sos_parts), y, axis=1)

    b_arr = np.asarray(bright, dtype=np.float64)
    tb_full = np.vstack([
        _highshelf_sos(3400.0, 12.0, slope=0.85, sr=sr),
        _peaking_sos(5400.0, 6.5, 1.3, sr=sr),
    ])
    if b_arr.ndim == 0:
        b_val = float(np.clip(b_arr, 0.0, 1.0))
        if b_val <= 1e-6:
            return base[0] if mono else base
        # Linear dry/wet blend matches the per-sample CC75 path identically at every value.
        boosted = sosfilt(tb_full, base, axis=1)
        out = base * (1.0 - b_val) + boosted * b_val
        return out[0] if mono else out

    if b_arr.shape != (n,):
        raise ValueError(f"bright array length {b_arr.shape} != signal length {n}")
    b_arr = np.clip(b_arr, 0.0, 1.0)
    if float(np.max(b_arr)) <= 1e-6:
        return base[0] if mono else base
    boosted = sosfilt(tb_full, base, axis=1)
    out = base * (1.0 - b_arr[None, :]) + boosted * b_arr[None, :]
    return out[0] if mono else out


def valve_stage(y, *, input_gain=1.0, drive=1.5, asymmetry=0.14, sag=0.15,
                sag_threshold=0.25, sag_attack_ms=10.0, sag_release_ms=120.0, sr=SR):
    """Oversampled asymmetric triode/pentode valve stage with rectifier sag.

    Unit small-signal gain: stays clean at soft picking and adds even + odd
    harmonic warmth when hit harder. Instantaneous gain attribution preserves
    stem-sum invariance across owners. Both input_gain and drive accept either
    a scalar or a per-sample 1D array matching the signal length.
    """
    mono = y.ndim == 1
    y = np.atleast_2d(np.asarray(y, dtype=np.float64))
    samples = y.shape[1]
    if samples == 0:
        return y[0] if mono else y
    in_g = np.asarray(input_gain, dtype=np.float64)
    if in_g.ndim == 0:
        y = y * float(in_g)
    else:
        if in_g.shape != (samples,):
            raise ValueError(f"input_gain array length {in_g.shape} != signal length {samples}")
        y = y * in_g[None, :]
    if sag > 0.0:
        atk = math.exp(-1.0 / max(1.0, sr * sag_attack_ms / 1000.0))
        rel = math.exp(-1.0 / max(1.0, sr * sag_release_ms / 1000.0))
        sag_g = _sag_gains(y.sum(axis=0), float(sag_threshold), float(sag), atk, rel)
        y = y * sag_g[None, :]
    drive_arr = np.asarray(drive, dtype=np.float64)
    if drive_arr.ndim > 1 or (drive_arr.ndim == 1 and drive_arr.shape != (samples,)):
        raise ValueError(f"drive array length {drive_arr.shape} != signal length {samples}")
    if np.any(drive_arr < 0.0):
        raise ValueError("drive must be nonnegative")
    if float(np.max(drive_arr)) > 0.0:
        a = float(np.clip(asymmetry, -0.35, 0.35))
        z = resample_poly(y, 4, 1, axis=1)
        total = z.sum(axis=0)
        if drive_arr.ndim == 0:
            g = float(drive_arr)
        else:
            g = np.interp(np.linspace(0.0, samples - 1, len(total)), np.arange(samples), drive_arr)
        u = g * total
        h = u + a * (u * u) / (1.0 + np.abs(u))
        shaped = np.tanh(h)
        gain = np.ones_like(total)
        nz = np.abs(u) > 1e-12
        gain[nz] = shaped[nz] / u[nz]
        y = resample_poly(z * gain[None, :], 1, 4, axis=1)[:, :samples]
        if abs(a) > 1e-6:
            # Remove tiny even-harmonic DC shift linearly across stems.
            y = sosfilt(butter(1, 20.0, "highpass", fs=sr, output="sos"), y, axis=1)
    return y[0] if mono else y


def speaker_stage(y, speaker="combo-10", sr=SR):
    """Open-back guitar loudspeaker cabinet filter (no sampled IRs)."""
    if speaker is None or speaker == "bypass":
        return y
    if isinstance(speaker, str):
        if speaker not in SPEAKER_PRESETS:
            raise ValueError(f"unknown speaker preset {speaker!r}; choose from {', '.join(sorted(SPEAKER_PRESETS))}")
        spec = SPEAKER_PRESETS[speaker]
        if spec is None:
            return y
    elif isinstance(speaker, dict):
        spec = merged(SPEAKER_PRESETS["combo-10"], speaker)
    else:
        raise ValueError("speaker must be a preset name or parameter table")
    mono = y.ndim == 1
    y = np.atleast_2d(np.asarray(y, dtype=np.float64))
    sos_parts = []
    hp = float(spec.get("highpass_hz", 95.0))
    if hp > 15.0:
        sos_parts.append(butter(2, hp, "highpass", fs=sr, output="sos"))
    for key_f, key_g, key_q in (
        ("resonance_hz", "resonance_db", "resonance_q"),
        ("mid_dip_hz", "mid_dip_db", "mid_dip_q"),
        ("presence_hz", "presence_db", "presence_q"),
    ):
        if key_f in spec and key_g in spec:
            sec = _peaking_sos(float(spec[key_f]), float(spec[key_g]), float(spec.get(key_q, 1.0)), sr=sr)
            if sec is not None:
                sos_parts.append(sec)
    lp = float(spec.get("lowpass_hz", 4800.0))
    order = int(spec.get("lowpass_order", 3))
    if 100.0 < lp < sr * 0.48:
        sos_parts.append(butter(order, lp, "lowpass", fs=sr, output="sos"))
    out = sosfilt(np.vstack(sos_parts), y, axis=1) if sos_parts else y.copy()
    return out[0] if mono else out


def tremolo_stage(y, *, depth=0.0, rate_hz=4.5, shape="optical", sr=SR):
    """Smooth amplitude tremolo supporting scalar or per-sample depth/rate curves."""
    mono = y.ndim == 1
    y = np.atleast_2d(np.asarray(y, dtype=np.float64))
    n = y.shape[1]
    if n == 0:
        return y[0] if mono else y
    depth_arr = np.broadcast_to(np.asarray(depth, dtype=np.float64), (n,))
    if float(np.max(np.abs(depth_arr))) <= 1e-9:
        return y[0] if mono else y
    depth_arr = np.clip(depth_arr, 0.0, 1.0)
    rate_arr = np.clip(np.broadcast_to(np.asarray(rate_hz, dtype=np.float64), (n,)), 0.1, 20.0)
    phase = np.cumsum(2.0 * math.pi * rate_arr / sr)
    # Optical LDR tremolo has a soft, slightly rounded trough (Fender-style).
    if shape == "optical":
        wave = 0.5 * (1.0 - np.cos(phase))
        lfo = wave ** 1.35
    elif shape == "sine":
        lfo = 0.5 * (1.0 - np.cos(phase))
    else:
        raise ValueError("tremolo shape must be 'optical' or 'sine'")
    gain = 1.0 - depth_arr * lfo
    out = y * gain[None, :]
    return out[0] if mono else out


@njit(cache=True)
def _spring_tank_numba(x, delays, fb_gains, lp_a, dc_a, disp_a, disp_k, disp_stages,
                       in_d1, in_d2, in_g, m00, m01, m02, m10, m11, m12, m20, m21, m22):
    """3-spring dispersive feedback tank (Parker-Bilbao stretched-allpass dispersion).

    Unconditionally passive: stretched allpasses are lossless, damping filters are
    <= 1, the 3x3 Rodrigues mixing matrix M is strictly orthogonal (||M||_2 = 1),
    and fb_gains < 0.995.
    """
    n = len(x)
    out = np.zeros(n)
    buf_i1 = np.zeros(in_d1)
    buf_i2 = np.zeros(in_d2)
    p1 = 0
    p2 = 0
    ns = 3
    max_d = max(delays[0], max(delays[1], delays[2])) + 4
    dl = np.zeros((ns, max_d))
    dp = np.zeros(ns, np.int64)
    ap_x = np.zeros((ns, disp_stages, disp_k))
    ap_y = np.zeros((ns, disp_stages, disp_k))
    ap_pos = 0
    lp_z = np.zeros(ns)
    dc_x = np.zeros(ns)
    dc_y = np.zeros(ns)
    vals = np.zeros(ns)
    signs = np.array([1.0, -1.0, 1.0])
    inv_sqrt3 = 0.5773502691896258
    for i in range(n):
        v1 = buf_i1[p1]
        u1 = x[i] - in_g * v1
        buf_i1[p1] = u1
        y1 = v1 + in_g * u1
        p1 = (p1 + 1) % in_d1

        v2 = buf_i2[p2]
        u2 = y1 - in_g * v2
        buf_i2[p2] = u2
        y2 = v2 + in_g * u2
        p2 = (p2 + 1) % in_d2

        total_out = 0.0
        for s in range(ns):
            r = dl[s, dp[s]]
            # Gentle HF damping + 10 Hz DC blocker inside loop
            lp_z[s] = (1.0 - lp_a) * r + lp_a * lp_z[s]
            v = lp_z[s]
            dv = dc_a * (dc_y[s] + v - dc_x[s])
            dc_x[s] = v
            dc_y[s] = dv
            w = dv
            if disp_stages > 0 and abs(disp_a) > 1e-6:
                for st in range(disp_stages):
                    xd = ap_x[s, st, ap_pos]
                    yd = ap_y[s, st, ap_pos]
                    y_new = disp_a * w + xd - disp_a * yd
                    ap_x[s, st, ap_pos] = w
                    ap_y[s, st, ap_pos] = y_new
                    w = y_new
            vals[s] = w
            total_out += signs[s] * w

        # Strictly orthogonal 3x3 rotation around (1,1,1)/sqrt(3) preserves energy on all modes.
        v0, v1s, v2s = vals[0], vals[1], vals[2]
        m0 = m00 * v0 + m01 * v1s + m02 * v2s
        m1 = m10 * v0 + m11 * v1s + m12 * v2s
        m2 = m20 * v0 + m21 * v1s + m22 * v2s
        dl[0, dp[0]] = (y2 * signs[0]) + fb_gains[0] * m0
        dl[1, dp[1]] = (y2 * signs[1]) + fb_gains[1] * m1
        dl[2, dp[2]] = (y2 * signs[2]) + fb_gains[2] * m2
        for s in range(ns):
            dp[s] = (dp[s] + 1) % delays[s]

        ap_pos = (ap_pos + 1) % disp_k
        out[i] = total_out * inv_sqrt3
    return out


def _orthogonal_mix_3x3(coupling):
    """Exact 3x3 orthogonal rotation around (1,1,1)/sqrt(3) by angle coupling*pi/2."""
    theta = float(np.clip(coupling, 0.0, 1.0)) * (math.pi * 0.5)
    c, s = math.cos(theta), math.sin(theta)
    u = 1.0 / math.sqrt(3.0)
    # Rodrigues formula: R = c*I + (1-c)*u*u^T + s*[u]_x
    diag = c + (1.0 - c) * (u * u)
    off_p = (1.0 - c) * (u * u) + s * u
    off_m = (1.0 - c) * (u * u) - s * u
    return (diag, off_m, off_p, off_p, diag, off_m, off_m, off_p, diag)


def spring_reverb_stage(y, *, mix=0.0, decay_s=1.8, damping_hz=3200.0, highpass_hz=220.0,
                        dispersion=-0.60, chirp_hz=4200.0, dispersion_stages=10,
                        delays_ms=(29.3, 37.1, 46.7), coupling=0.45, sr=SR):
    """Dispersive 3-spring guitar tank supporting scalar or per-sample mix."""
    mono = y.ndim == 1
    y = np.atleast_2d(np.asarray(y, dtype=np.float64))
    n = y.shape[1]
    if n == 0:
        return y[0] if mono else y
    mix_arr = np.clip(np.broadcast_to(np.asarray(mix, dtype=np.float64), (n,)), 0.0, 1.0)
    if float(np.max(mix_arr)) <= 1e-9:
        return y[0] if mono else y
    delays = np.array([max(32, round(float(ms) * sr / 1000.0)) for ms in delays_ms], dtype=np.int64)
    if len(delays) != 3:
        raise ValueError("spring delays_ms needs three values")
    disp_k = max(2, min(16, round(sr / (2.0 * max(1200.0, float(chirp_hz))))))
    disp_a = float(np.clip(dispersion, -0.82, 0.82))
    stages = int(np.clip(dispersion_stages, 0, 24))
    disp_low = stages * disp_k * (1.0 - disp_a) / (1.0 + disp_a)
    decay_s = float(np.clip(decay_s, 0.15, 6.0))
    fb_gains = np.array([min(0.992, 10.0 ** (-3.0 * ((delays[k] + disp_low) / sr) / decay_s))
                         for k in range(3)], dtype=np.float64)
    lp_a = math.exp(-2.0 * math.pi * float(np.clip(damping_hz, 800.0, 14000.0)) / sr)
    dc_a = 1.0 / (1.0 + 2.0 * math.pi * 12.0 / sr)
    in_d1 = max(16, round(3.1 * sr / 1000.0))
    in_d2 = max(16, round(5.3 * sr / 1000.0))
    mat = _orthogonal_mix_3x3(coupling)
    # Band-limit tank input outside feedback loop so bass stays clean without cutting mid RT60.
    hp = float(np.clip(highpass_hz, 40.0, 1200.0))
    tank_in = sosfilt(butter(2, hp, "highpass", fs=sr, output="sos"), y, axis=1)
    wet = np.empty_like(y)
    for o in range(y.shape[0]):
        wet[o] = _spring_tank_numba(tank_in[o], delays, fb_gains, lp_a, dc_a, disp_a, disp_k, stages,
                                    in_d1, in_d2, 0.5, *mat)
    # Normalize wet gain so in-band (400-2000 Hz) wet energy at mix=1.0 is ~+1..+3 dB over dry.
    mean_g = float(np.mean(fb_gains))
    wet *= math.sqrt(max(0.02, 1.0 - mean_g * mean_g)) * 2.0
    wet = sosfilt(butter(2, min(float(damping_hz) * 1.35, sr * 0.45), "lowpass", fs=sr, output="sos"), wet, axis=1)
    out = y + mix_arr[None, :] * wet
    return out[0] if mono else out


def amplify(signal_48k, config_table=None, *, sr=SR, drive=None, input_gain=None,
            bright=None, tremolo_depth=None, tremolo_rate_hz=None, spring_mix=None):
    """Run a 1D or 2D `[owners, frames]` signal through the shared valve amp stage.

    Signal flow:
      tone stack (+ optional bright top-boost) -> valve preamp/power stage (with sag)
      -> spring reverb -> optical/bias tremolo -> loudspeaker cabinet -> output trim.
    """
    cfg = dict(config_table or {})
    if "preset" in cfg:
        cfg = merged(load_amp_preset(cfg["preset"]), {k: v for k, v in cfg.items() if k != "preset"})
    if cfg.get("bypass", False):
        return np.asarray(signal_48k, dtype=np.float64).copy()
    y = np.asarray(signal_48k, dtype=np.float64)
    b_val = cfg.get("bright", 0.0) if bright is None else bright
    if "tone" in cfg or bright is not None or cfg.get("bright", 0.0):
        y = tone_stack_stage(y, tone=cfg.get("tone", 0.65), bright=b_val, sr=sr)
    y = valve_stage(
        y,
        input_gain=cfg.get("input_gain", 1.0) if input_gain is None else input_gain,
        drive=cfg.get("drive", 1.5) if drive is None else drive,
        asymmetry=cfg.get("asymmetry", 0.14),
        sag=cfg.get("sag", 0.15),
        sag_threshold=cfg.get("sag_threshold", 0.25),
        sag_attack_ms=cfg.get("sag_attack_ms", 10.0),
        sag_release_ms=cfg.get("sag_release_ms", 120.0),
        sr=sr,
    )
    spring = cfg.get("spring", {})
    s_mix = spring.get("mix", 0.0) if spring_mix is None else spring_mix
    y = spring_reverb_stage(
        y,
        mix=s_mix,
        decay_s=spring.get("decay_s", 1.8),
        damping_hz=spring.get("damping_hz", 3200.0),
        highpass_hz=spring.get("highpass_hz", 220.0),
        dispersion=spring.get("dispersion", -0.60),
        chirp_hz=spring.get("chirp_hz", 4200.0),
        dispersion_stages=spring.get("dispersion_stages", 10),
        delays_ms=tuple(spring.get("delays_ms", (29.3, 37.1, 46.7))),
        coupling=spring.get("coupling", 0.45),
        sr=sr,
    )
    trem = cfg.get("tremolo", {})
    t_depth = trem.get("depth", 0.0) if tremolo_depth is None else tremolo_depth
    t_rate = trem.get("rate_hz", 4.5) if tremolo_rate_hz is None else tremolo_rate_hz
    y = tremolo_stage(y, depth=t_depth, rate_hz=t_rate, shape=trem.get("shape", "optical"), sr=sr)
    y = speaker_stage(y, speaker=cfg.get("speaker", "combo-10"), sr=sr)
    trim = float(cfg.get("output_trim", 1.0))
    if trim != 1.0:
        y = y * trim
    return y
