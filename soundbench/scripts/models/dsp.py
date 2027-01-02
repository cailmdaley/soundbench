"""Shared DSP filters, magnetic pickup circuits, hollow-body resonators and string allocation."""
from __future__ import annotations

import math

import numpy as np
from scipy.signal import butter, lfilter, sosfilt

from soundbench.scripts.models import stiff_string

SR = 48000


def peaking_sos(fc, gain_db, q, sr=SR, *, guard: bool = False):
    """Audio EQ Cookbook 2nd-order peaking EQ as a single SOS row."""
    fc, gain_db, q = float(fc), float(gain_db), float(q)
    if guard and (abs(gain_db) < 1e-6 or not (20.0 < fc < sr * 0.48)):
        return None
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / sr
    cw = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    b0 = 1.0 + alpha * a
    b1 = -2.0 * cw
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * cw
    a2 = 1.0 - alpha / a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def shelf_sos(kind: str, fc, gain_db, slope: float = 0.7, sr=SR, *, guard: bool = True, q: float | None = None):
    """Audio EQ Cookbook 2nd-order high- or low-shelf filter as a single SOS row."""
    if kind not in ("high", "low"):
        raise ValueError(f"shelf kind must be 'high' or 'low', got {kind!r}")
    fc, gain_db = float(fc), float(gain_db)
    if guard and (abs(gain_db) < 1e-6 or not (20.0 < fc < sr * 0.48)):
        return None
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / sr
    cw, sw = math.cos(w0), math.sin(w0)
    if q is not None:
        alpha = sw / (2.0 * float(q))
    else:
        alpha = sw / 2.0 * math.sqrt(max(1e-9, (a + 1.0 / a) * (1.0 / float(slope) - 1.0) + 2.0))
    t = 2.0 * math.sqrt(a) * alpha
    s = 1.0 if kind == "high" else -1.0
    b0 = a * ((a + 1.0) + s * (a - 1.0) * cw + t)
    b1 = -2.0 * s * a * ((a - 1.0) + s * (a + 1.0) * cw)
    b2 = a * ((a + 1.0) + s * (a - 1.0) * cw - t)
    a0 = (a + 1.0) - s * (a - 1.0) * cw + t
    a1 = 2.0 * s * ((a - 1.0) - s * (a + 1.0) * cw)
    a2 = (a + 1.0) - s * (a - 1.0) * cw - t
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def highshelf_sos(fc, gain_db, slope: float = 0.7, sr=SR, *, guard: bool = True):
    return shelf_sos("high", fc, gain_db, slope=slope, sr=sr, guard=guard)


def lowshelf_sos(fc, gain_db, slope: float = 0.72, sr=SR, *, guard: bool = True):
    return shelf_sos("low", fc, gain_db, slope=slope, sr=sr, guard=guard)


def rlc_lowpass_sos(fc, q, sr=SR, *, min_fc: float = 150.0):
    """Bilinear transform of a passive 2nd-order RLC magnetic pickup circuit."""
    fc = float(np.clip(fc, min_fc, sr * 0.45))
    q = float(np.clip(q, 0.4, 8.0))
    w0 = 2.0 * math.pi * fc / sr
    cw = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    b0 = (1.0 - cw) / 2.0
    b1 = 1.0 - cw
    a0 = 1.0 + alpha
    a1 = -2.0 * cw
    a2 = 1.0 - alpha
    return np.array([[b0 / a0, b1 / a0, b0 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def aperture_smooth(y, aperture_samples, *, max_radius: int = 48):
    """Causal Gaussian magnetic polepiece spatial integration."""
    sigma = stiff_string.APERTURE_SIGMA * aperture_samples
    if sigma < 0.25:
        return y
    radius = min(max_radius, int(math.ceil(3.0 * sigma)))
    grid = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (grid / sigma) ** 2)
    kernel /= kernel.sum()
    return lfilter(kernel, [1.0], y)


def pickup_circuit(y, pickup_cfg, *, tone_override=None, sr=SR, min_fc: float = 150.0,
                   default_tone_min_hz: float = 480.0, max_tone_hz: float = 14000.0):
    """Passive magnetic pickup RLC resonance + tone pot/capacitor roll-off."""
    if "resonant_hz" not in pickup_cfg:
        return y
    tone = float(np.clip(pickup_cfg.get("tone", 1.0) if tone_override is None else tone_override, 0.0, 1.0))
    fr = float(pickup_cfg["resonant_hz"])
    qr = float(pickup_cfg.get("resonant_q", 1.2))
    eff_q = 0.65 + (qr - 0.65) * (tone ** 1.5)
    eff_fr = fr * (0.72 + 0.28 * tone)
    sos = rlc_lowpass_sos(eff_fr, eff_q, sr=sr, min_fc=min_fc)
    if tone < 0.98:
        f_min = float(pickup_cfg.get("tone_min_hz", default_tone_min_hz))
        f_tone = f_min * (max_tone_hz / f_min) ** (tone / 0.98)
        sos = np.vstack([sos, butter(1, min(f_tone, sr * 0.45), "lowpass", fs=sr, output="sos")])
    return sosfilt(sos, y, axis=-1)


def hollow_body(signal_2d, body_cfg, sr=SR):
    """Parallel causal modal resonators for semi-hollow/hollow-body cavity & top."""
    mix = float(body_cfg.get("mix", 0.0))
    if mix <= 1e-9:
        return np.zeros_like(signal_2d)
    freqs = np.asarray(body_cfg["frequency_hz"], dtype=np.float64)
    t60s = np.asarray(body_cfg["t60_seconds"], dtype=np.float64)
    weights = np.asarray(body_cfg["weights"], dtype=np.float64)
    w_norm = float(np.sum(np.abs(weights)))
    if w_norm <= 1e-12:
        return np.zeros_like(signal_2d)
    weights = weights / w_norm
    out = np.zeros_like(signal_2d)
    for f, t60, w in zip(freqs, t60s, weights):
        if abs(w) <= 1e-12:
            continue
        r = math.exp(-math.log(1000.0) / (sr * t60))
        ang = 2.0 * math.pi * f / sr
        b = (1.0 - r) * abs(1.0 - r * np.exp(-2j * ang))
        out += w * lfilter([b], [1.0, -2.0 * r * math.cos(ang), r * r], signal_2d, axis=-1)
    return mix * out


def assign_plucked_string(pitch, config, explicit=None, sounding=None, started=None, *,
                          fret_key: str = "max_fret", label: str = "instrument"):
    """Assign a pitch to the lowest-fret free string, stealing the earliest started if all sound."""
    opens = config["strings"]["open_midi"]
    count = len(opens)
    if explicit is not None and (type(explicit) is not int or explicit not in range(1, count + 1)):
        raise ValueError(f"string numbers are 1..{count}")
    choices = [explicit - 1] if explicit is not None else range(count)
    choices = [s for s in choices if 0 <= pitch - opens[s] <= config["strings"][fret_key]]
    if not choices:
        raise ValueError(f"MIDI {pitch} is unplayable on the selected {label} string")
    free = [s for s in choices if sounding is None or not sounding[s]]
    return min(free, key=lambda s: (pitch - opens[s], s)) if free else min(choices, key=lambda s: (started[s], s))
