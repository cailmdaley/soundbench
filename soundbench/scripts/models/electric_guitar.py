"""Six-string (or paired twelve-string) electric guitar with magnetic pickups,
passive tone control, optional hollow-body resonance and shared valve amp chain.

A preset with a [frets] table gets strings that swing in two planes and strike
their frets when they swing that far (models.fretted_string). Any other preset gets waveguide strings,
whose kernel is shared with banjo/guitar. electric_guitar owns
magnetic pickup spatial sensing, RLC coil resonance, passive tone loading,
hollow-body coloration, twelve-string course pairing, ostrich/alternate tunings
and integration with models.amplifier. No samples enter synthesis.
"""
from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path
import tomllib

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import butter, lfilter, sosfilt
from soundbench.scripts.models import fretted_string, stiff_string
from soundbench.scripts.models.amplifier import amplify, SPEAKER_PRESETS, SR as AMP_SR
from soundbench.scripts.models.banjo import _render, _output_guard, _rich_coefficients
from soundbench.scripts.models.string_loss import design_loss, PITCHES
from soundbench.scripts.paths import PRESETS, data_path, preset_path, read_preset

SR = 48000
ROOT = Path(__file__).resolve().parents[2]
CONFIG = PRESETS / "electric-guitar" / "default.toml"
STROKE = {3: 0.32, 4: 0.48}      # hammer-ons and pull-offs against a full pluck
TUNINGS = {
    "standard": [64, 59, 55, 50, 45, 40],
    "drop-d": [64, 59, 55, 50, 45, 38],
    "dadgad": [62, 57, 55, 50, 45, 38],
    "open-d": [62, 57, 54, 50, 45, 38],
    "open-g": [62, 59, 55, 50, 43, 38],
    "ostrich-d": [62, 62, 50, 50, 38, 38],
}


def load_config(path=CONFIG):
    c = read_preset(path)
    s = c.setdefault("strings", {})
    s.setdefault("capo", 0)
    s.setdefault("string_detune_cents", [0.0] * len(s.get("open_midi", [0] * 6)))
    s.setdefault("release_hz", [80, 200, 500, 1200])
    s.setdefault("release_t60", [0.65, 0.55, 0.45, 0.35])
    s.setdefault("release_residual_multiplier", 3.0)
    s.setdefault("inharmonicity", [0.0] * len(s.get("open_midi", [0] * 6)))
    s.setdefault("damping_glide_ms", 1.0)
    s.setdefault("refret_ms", 25.0)
    s.setdefault("refret_t60", 0.04)
    s.setdefault("max_bend_semitones", 2.0)
    s.setdefault("course_mix", 0.0)
    s.setdefault("course_octave", [0, 0, 12, 12, 12, 12])
    s.setdefault("course_detune_cents", [5.0, 4.5, 3.5, 3.0, 2.5, 2.0])
    s.setdefault("course_delay_ms", 2.0)
    s.setdefault("course_position_spread", 0.012)
    x = c.setdefault("excitation", {})
    x.setdefault("slide_noise", 0.0015)
    x.setdefault("pick_noise", 0.0)
    x.setdefault("contact_ms", 1.5)
    x.setdefault("restrike_keep", 0.5)
    x.setdefault("fractional_pluck", True)
    b = c.setdefault("body", {})
    b.setdefault("mix", 0.0)
    b.setdefault("frequency_hz", [130.0, 260.0, 480.0, 920.0])
    b.setdefault("t60_seconds", [0.08, 0.06, 0.045, 0.03])
    b.setdefault("weights", [1.0, 0.8, 0.5, 0.25])
    c.setdefault("bridge", {"coupling": 0.00025})
    p = c.setdefault("pickup", {})
    p.setdefault("tone", 1.0)
    p.setdefault("tone_min_hz", 480.0)
    c.setdefault("amp", {"bypass": False})

    expected = {"engine", "strings", "excitation", "body", "bridge", "pickup", "amp"}
    if set(c) - {"frets", "pluck"} != expected or ("frets" in c) != ("pluck" in c):
        raise ValueError(f"expected tables {sorted(expected)} and optionally frets with pluck, got {sorted(c)}")
    e, s, x, b, bridge, p, a = (c[k] for k in ("engine", "strings", "excitation", "body", "bridge", "pickup", "amp"))

    for name, table in (("engine", e), ("strings", s), ("excitation", x), ("body", b), ("bridge", bridge), ("pickup", p), ("frets", c.get("frets", {})), ("pluck", c.get("pluck", {}))):
        for k, v in table.items():
            if name == "excitation" and k == "fractional_pluck" and isinstance(v, bool):
                continue
            if not np.all(np.isfinite(np.asarray(v, dtype=float))):
                raise ValueError(f"{name}.{k} must be finite")

    if e["sample_rate"] != SR or e["output_gain"] <= 0 or not 0 <= e["tail_seconds"] <= 15:
        raise ValueError("invalid engine configuration")
    if not isinstance(e["seed"], int) or e["seed"] < 0 or not 0 < e["silence_threshold"] <= 1e-8:
        raise ValueError("invalid seed or silence threshold")
    count = len(s["open_midi"])
    if count != 6:
        raise ValueError("electric guitar requires six strings/courses")
    for key in ("open_midi", "string_detune_cents", "t60", "loss_mix", "dispersion",
                "polarization_mix", "polarization_rate", "polarization_cents", "inharmonicity",
                "course_octave", "course_detune_cents"):
        if np.shape(s[key]) != (6,):
            raise ValueError(f"strings.{key} needs 6 values")
    if any(not 28 <= m <= 88 for m in s["open_midi"]) or not 0 <= s["max_fret"] <= 24:
        raise ValueError("invalid string range")
    if any(t <= 0 for t in s["t60"]) or any(not 0 <= m <= 0.5 for m in s["loss_mix"]) or any(not -0.5 <= d <= 0 for d in s["dispersion"]):
        raise ValueError("invalid waveguide parameters")
    if any(not 0 <= v <= 1e-3 for v in s["inharmonicity"]):
        raise ValueError("invalid inharmonicity")
    if "stiffness" in s and (np.shape(s["stiffness"]) != (6,) or min(s["stiffness"]) < 0 or max(s["stiffness"]) > 0.01):
        raise ValueError("invalid strings.stiffness")
    if not 0 <= x.get("pluck_comb", 1.0) <= 1:
        raise ValueError("excitation.pluck_comb must be 0..1")
    if "dispersion_stages" in s:
        st = np.asarray(s["dispersion_stages"], dtype=float)
        if st.shape != (6, 3) or np.any(st < -0.98) or np.any(st > 0.0):
            raise ValueError("strings.dispersion_stages needs shape (6, 3) in [-0.98, 0]")
    hz, times = np.array(s["decay_hz"], float), np.array(s["decay_t60"], float)
    if hz.ndim != 1 or len(hz) < 2 or hz[0] <= 0 or hz[-1] > SR / 2 or np.any(np.diff(hz) <= 0) or times.shape != (6, len(hz)) or np.any(times <= 0):
        raise ValueError("invalid decay curves")
    if any(not 0 <= m <= 0.5 for m in s["polarization_mix"]) or any(r <= 0 for r in s["polarization_rate"]) or any(abs(v) > 20 for v in s["polarization_cents"]):
        raise ValueError("invalid polarizations")
    if not 0.0 <= s["course_mix"] <= 0.65 or not 0.0 <= s["course_delay_ms"] <= 6.0 or not 0.0 <= s["course_position_spread"] <= 0.08:
        raise ValueError("invalid 12-string course settings")
    if len(s["release_hz"]) != len(s["release_t60"]) or len(s["release_hz"]) < 2 or np.any(np.diff(s["release_hz"]) <= 0) or min(s["release_hz"] + s["release_t60"]) <= 0 or s["release_residual_multiplier"] < 1:
        raise ValueError("invalid release curve")
    if min(s["pitch_smoothing_ms"], s["damping_glide_ms"]) <= 0 or min(s["choke_seconds"], s["refret_t60"], *s["release_t60"]) < 0.005 or s["refret_ms"] < 0:
        raise ValueError("invalid smoothing or damping time")
    if not 0 < x["position"] < 0.5 or not 0 <= x["jitter"] < 0.5 or not 0 < x["pick_ms"] <= 5 or not 0 < x["lowpass_hz"] < SR / 2:
        raise ValueError("invalid excitation")
    for key, lo, hi in (("position_strings", 0, 0.5), ("pick_ms_strings", 0, 5), ("lowpass_hz_strings", 0, SR / 2)):
        if key in x and (np.shape(x[key]) != (6,) or any(not lo < v < hi for v in x[key])):
            raise ValueError(f"invalid excitation.{key}")
    if x["velocity_exponent"] <= 0 or x["velocity_corner_exponent"] < 0 or not 0 <= x["slide_noise"] <= 0.02 or not 0 <= x["pick_noise"] <= 0.05:
        raise ValueError("invalid excitation dynamics or noise")
    if not 0 < x["contact_ms"] <= 5 or not 0 <= x["restrike_keep"] <= 1:
        raise ValueError("invalid pick contact")
    if not 0 <= b["mix"] <= 1.0 or not (len(b["frequency_hz"]) == len(b["t60_seconds"]) == len(b["weights"])) or not len(b["weights"]):
        raise ValueError("invalid hollow-body table")
    if any(not 20 < f < 20000 for f in b["frequency_hz"]) or any(not 0 < t <= 0.5 for t in b["t60_seconds"]) or any(w < 0 for w in b["weights"]):
        raise ValueError("invalid hollow-body modes")
    if not 0 <= bridge["coupling"] <= 0.02:
        raise ValueError("invalid bridge coupling")
    if not (len(p["position"]) == len(p["aperture"]) == len(p["weight"])) or not len(p["position"]):
        raise ValueError("pickup position/aperture/weight must be nonempty equal-length lists")
    if any(not 0 < q < 0.5 for q in p["position"]) or any(not 0.001 <= q < 0.12 for q in p["aperture"]) or abs(sum(p["weight"])) < 1e-9:
        raise ValueError("invalid pickup geometry or weights")
    if not 400.0 <= p["resonant_hz"] <= 14000.0 or not 0.4 <= p["resonant_q"] <= 6.0 or not 0.0 <= p["tone"] <= 1.0 or not 100.0 <= p["tone_min_hz"] <= 4000.0:
        raise ValueError("invalid pickup RLC or tone parameters")
    if "frets" in c:
        fretted_string.check(c)
        if s["course_mix"] > 1e-6 or b["mix"] > 1e-9:
            raise ValueError("strings that strike their frets are six single ones and drive no body")
    elif "highpass_hz" in p:
        raise ValueError("pickup.highpass_hz needs a [frets] table")
    if not 0 <= p.get("highpass_hz", 0) <= 200:
        raise ValueError("invalid pickup.highpass_hz")
    allowed_amp = {
        "preset", "bypass", "input_gain", "drive", "asymmetry", "sag",
        "sag_threshold", "sag_attack_ms", "sag_release_ms", "tone", "bright", "speaker",
        "output_trim", "tremolo", "spring",
    }
    if not isinstance(a, dict) or (set(a) - allowed_amp):
        raise ValueError(f"unknown amp keys: {sorted(set(a) - allowed_amp)}")
    if "speaker" in a and isinstance(a["speaker"], str) and a["speaker"] not in SPEAKER_PRESETS:
        raise ValueError(f"unknown speaker preset {a['speaker']!r}")
    if "tremolo" in a:
        if not isinstance(a["tremolo"], dict) or (set(a["tremolo"]) - {"depth", "rate_hz", "shape"}):
            raise ValueError(f"invalid amp.tremolo keys: {a['tremolo']!r}")
    if "spring" in a:
        if not isinstance(a["spring"], dict) or (set(a["spring"]) - {"mix", "decay_s", "damping_hz", "highpass_hz", "dispersion", "chirp_hz", "dispersion_stages", "delays_ms", "coupling"}):
            raise ValueError(f"invalid amp.spring keys: {a['spring']!r}")
    return c


def configure(c, tuning=None, capo=0):
    """Apply a named tuning or six absolute MIDI open pitches, high to low."""
    c = json.loads(json.dumps(c))
    if tuning is not None:
        opens = TUNINGS.get(tuning) if isinstance(tuning, str) else tuning
        if opens is None or np.shape(opens) != (6,):
            raise ValueError(f"unknown tuning {tuning!r}; choose from {', '.join(sorted(TUNINGS))} or six MIDI pitches")
        c["strings"]["open_midi"] = [float(p) for p in opens]
    if not isinstance(capo, int) or not 0 <= capo <= 12:
        raise ValueError("capo must be integer 0..12")
    prev_capo = int(c["strings"].get("capo", 0))
    if capo != prev_capo:
        c["strings"]["open_midi"] = [float(p) - prev_capo + capo for p in c["strings"]["open_midi"]]
        c["strings"]["capo"] = capo
    if any(not 28 <= p <= 88 for p in c["strings"]["open_midi"]):
        raise ValueError("open pitches must be in MIDI 28..88")
    return c


def assign_string(pitch, config, explicit=None, sounding=None, started=None):
    opens = config["strings"]["open_midi"]
    if explicit is not None and (not isinstance(explicit, int) or explicit not in range(1, 7)):
        raise ValueError("string numbers are 1..6")
    choices = [explicit - 1] if explicit is not None else range(6)
    choices = [s for s in choices if 0 <= pitch - opens[s] <= config["strings"]["max_fret"]]
    if not choices:
        raise ValueError(f"MIDI {pitch} is unplayable on the selected electric guitar string")
    free = [s for s in choices if sounding is None or not sounding[s]]
    return min(free, key=lambda s: (pitch - opens[s], s)) if free else min(choices, key=lambda s: (started[s], s))


@lru_cache(maxsize=8)
def _bank(serialized):
    s = json.loads(serialized)
    min_rate = np.log(1000.0) / 10.0
    bank = np.empty((12, len(PITCHES), 65))
    for lane in range(12):
        string = lane % 6
        rates = np.maximum(np.log(1000.0) / np.array(s["decay_t60"][string], float), min_rate)
        if lane >= 6:
            rates = np.maximum(rates * s["polarization_rate"][string], min_rate)
        for i, pitch in enumerate(PITCHES):
            bank[lane, i] = design_loss(s["decay_hz"], rates, 440.0 * 2.0 ** ((pitch - 69.0) / 12.0))
    return bank


def _allpass_phase(a, w):
    return np.angle((a + np.exp(-1j * w)) / (1 + a * np.exp(-1j * w)))


@lru_cache(maxsize=8)
def _stages(serialized):
    s = json.loads(serialized)
    if "dispersion_stages" in s:
        st = np.array(s["dispersion_stages"], dtype=float)
        return np.vstack((st, st))
    bank = _bank(serialized)
    stages = np.zeros((12, 3))
    w = np.linspace(1e-4, 2 * np.pi * 4500 / SR, 20000)
    for string, (pitch, B) in enumerate(zip(s["open_midi"], s["inharmonicity"])):
        if B <= 0:
            continue
        f0 = 440.0 * 2.0 ** ((pitch - 69.0) / 12.0)
        n = np.arange(1, int(4000 / f0) + 1)
        target = 1200 * np.log2(np.sqrt(1 + B * n * n) / np.sqrt(1 + B))

        def error(a):
            integer, thiran, h = _rich_coefficients(float(pitch), SR, s["dispersion"][string], bank, string, np.full(3, a))
            phase = -w * integer + _allpass_phase(thiran, w) + _allpass_phase(s["dispersion"][string], w) + 3 * _allpass_phase(a, w)
            phase += np.angle(np.polyval(h[::-1], np.exp(-1j * w)))
            cents = 1200 * np.log2(np.interp(2 * np.pi * n, np.unwrap(-phase), w) * SR / (2 * np.pi) / (n * f0))
            return np.sum((cents - target) ** 2 / n ** 2)

        a = minimize_scalar(error, bounds=(-0.9, 0.0), method="bounded", options=dict(xatol=1e-3)).x
        stages[string] = stages[string + 6] = a
    return stages


def _fractional_delay(y, delay_samples):
    """Causal 4-point Lagrange fractional delay (flat through guitar treble)."""
    n = len(y)
    if delay_samples <= 0.0 or n == 0:
        return y.copy()
    k = int(math.floor(delay_samples))
    f = delay_samples - k
    if k >= n:
        return np.zeros_like(y)
    if f < 1e-9:
        out = np.zeros_like(y)
        out[k:] = y[:n - k]
        return out
    if k < 1:
        out = np.zeros_like(y)
        out[k:] += (1.0 - f) * y[:n - k]
        if k + 1 < n:
            out[k + 1:] += f * y[:n - k - 1]
        return out
    # 4-tap cubic Lagrange around integer delay k (uses offsets k-1, k, k+1, k+2)
    c_m1 = -f * (f - 1.0) * (f - 2.0) / 6.0
    c_0 = (f + 1.0) * (f - 1.0) * (f - 2.0) / 2.0
    c_1 = -(f + 1.0) * f * (f - 2.0) / 2.0
    c_2 = (f + 1.0) * f * (f - 1.0) / 6.0
    out = np.zeros_like(y)
    for shift, coeff in ((k - 1, c_m1), (k, c_0), (k + 1, c_1), (k + 2, c_2)):
        if 0 <= shift < n:
            out[shift:] += coeff * y[:n - shift]
    return out


def _aperture_smooth(y, aperture_samples):
    """Causal Gaussian magnetic polepiece spatial integration."""
    sigma = 0.21233 * aperture_samples  # FWHM = aperture_samples / 2 -> sigma = FWHM / 2.3548
    if sigma < 0.25:
        return y
    radius = min(32, int(math.ceil(3.0 * sigma)))
    grid = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (grid / sigma) ** 2)
    kernel /= kernel.sum()
    return lfilter(kernel, [1.0], y)


def _rlc_lowpass_sos(fc, q, sr=SR):
    """Bilinear transform of a passive 2nd-order RLC magnetic pickup circuit."""
    fc = float(np.clip(fc, 200.0, sr * 0.45))
    q = float(np.clip(q, 0.4, 8.0))
    w0 = 2.0 * math.pi * fc / sr
    cw = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    b0 = (1.0 - cw) / 2.0
    b1 = 1.0 - cw
    b2 = (1.0 - cw) / 2.0
    a0 = 1.0 + alpha
    a1 = -2.0 * cw
    a2 = 1.0 - alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def pickup_circuit(y, pickup_cfg, tone_override=None, sr=SR):
    """Passive magnetic pickup RLC resonance + tone pot/capacitor roll-off."""
    tone = float(np.clip(pickup_cfg["tone"] if tone_override is None else tone_override, 0.0, 1.0))
    fr = float(pickup_cfg["resonant_hz"])
    qr = float(pickup_cfg["resonant_q"])
    # Rolling back the passive tone pot damps pickup Q and shifts the corner down.
    eff_q = 0.65 + (qr - 0.65) * (tone ** 1.5)
    eff_fr = fr * (0.72 + 0.28 * tone)
    sos = _rlc_lowpass_sos(eff_fr, eff_q, sr=sr)
    if tone < 0.98:
        f_min = float(pickup_cfg.get("tone_min_hz", 480.0))
        f_tone = f_min * (14000.0 / f_min) ** (tone / 0.98)
        sos = np.vstack([sos, butter(1, min(f_tone, sr * 0.45), "lowpass", fs=sr, output="sos")])
    return sosfilt(sos, y, axis=-1)


def _hollow_body(force_2d, body_cfg, sr=SR):
    """Optional parallel modal top/cavity resonance for hollow-body presets."""
    mix = float(body_cfg.get("mix", 0.0))
    if mix <= 1e-9:
        return np.zeros_like(force_2d)
    freqs = np.asarray(body_cfg["frequency_hz"], dtype=np.float64)
    t60s = np.asarray(body_cfg["t60_seconds"], dtype=np.float64)
    weights = np.asarray(body_cfg["weights"], dtype=np.float64)
    w_sum = float(np.sum(weights))
    if w_sum <= 1e-12:
        return np.zeros_like(force_2d)
    weights = weights / w_sum
    out = np.zeros_like(force_2d)
    for f, t60, w in zip(freqs, t60s, weights):
        if w <= 0.0:
            continue
        r = math.exp(-math.log(1000.0) / (sr * t60))
        ang = 2.0 * math.pi * f / sr
        b = (1.0 - r) * abs(1.0 - r * np.exp(-2j * ang))
        out += w * lfilter([b], [1.0, -2.0 * r * math.cos(ang), r * r], force_2d, axis=-1)
    return mix * out


def _fretted(rows, positions, n_samples, owners, opens, c):
    """(owners, samples) from the pickups over strings that strike their frets."""
    rows = rows.copy()
    if len(rows):
        rows[:, 8] = np.where(np.isin(rows[:, 1], (0, 3, 4)), positions, 0)
        attack = np.isin(rows[:, 1], (0, 3, 4))
        rows[attack, 9] = np.choose(rows[attack, 9].astype(int), (0, fretted_string.SOFT, fretted_string.HARD))
        choke = (rows[:, 1] == 5) & (rows[:, 9] == 0)
        rows[choke, 9] = c["strings"]["choke_seconds"]
    out = fretted_string.render(rows, n_samples, owners, {**c, "strings": {**c["strings"], "open_midi": list(opens)}}, STROKE)
    cut = c["pickup"].get("highpass_hz", 0)
    return sosfilt(butter(2, cut, "highpass", fs=SR, output="sos"), out, axis=-1) if cut else out


def _waveguides(rows, pulses, nominal_positions, pick_clicks, n_samples, owners, opens_base, un_capoed_opens, c):
    """(owners, samples) from the pickups over waveguide strings, and what the strings give the body."""
    s, x, bridge, p, e = (c[k] for k in ("strings", "excitation", "bridge", "pickup", "engine"))
    twelve = s["course_mix"] > 1e-6
    n_channels = 12 if twelve else 6
    spread = s["course_position_spread"] if twelve else 0.0
    pos_strings = x.get("position_strings", [x["position"]] * 6)
    stiffness = s.get("stiffness")
    open_hz = 440.0 * 2.0 ** ((un_capoed_opens - 69.0) / 12.0)
    reach = pulses.shape[1]
    # Build waveguide lanes:
    # 6-string: 6 primary + 6 secondary polarization = 12 lanes; channels = owners * 6
    # 12-string: 6 main (2 pol) + 6 companion (2 pol) = 24 lanes; channels = owners * 12
    bank12 = _bank(json.dumps(s, sort_keys=True))
    stages12 = _stages(json.dumps(s, sort_keys=True))
    cents = np.asarray(s["polarization_cents"], dtype=float)
    pol_weights = np.asarray(s["polarization_mix"], dtype=float)

    def _expand_polarization(base_rows, base_pulses, lane_offset, chan_offset, scale=1.0):
        if len(base_rows) == 0:
            return np.zeros((0, 11)), np.zeros((0, reach))
        prim = base_rows.copy()
        prim[:, 3] = prim[:, 3] * n_channels + chan_offset + prim[:, 2]
        prim[:, 2] += lane_offset
        sec = prim.copy()
        sec[:, 2] += 6
        sec[sec[:, 1] == 1, 9] *= s["release_residual_multiplier"]
        st_idx = base_rows[:, 2].astype(int)
        sec_pitch_mask = np.isin(sec[:, 1], (0, 2, 3, 4))
        sec[sec_pitch_mask, 4] += cents[st_idx[sec_pitch_mask]] / 100.0
        w = pol_weights[st_idx]
        p_prim = base_pulses * (scale * (1.0 - w[:, None]))
        p_sec = base_pulses * (scale * w[:, None])
        return np.vstack((prim, sec)), np.vstack((p_prim, p_sec))

    main_scale = (1.0 - s["course_mix"]) if twelve else 1.0
    all_rows, all_pulses = _expand_polarization(rows, pulses, 0, 0, scale=main_scale)

    opens_all = np.r_[opens_base, opens_base + cents / 100.0]
    t60_all = np.tile(s["t60"], 2)
    lmix_all = np.tile(s["loss_mix"], 2)
    disp_all = np.tile(s["dispersion"], 2)
    bank_all = bank12
    stages_all = stages12
    pickup_opens = list(un_capoed_opens)

    if twelve:
        comp_rows = rows.copy()
        comp_oct = np.asarray(s["course_octave"], dtype=float)
        comp_det = np.asarray(s["course_detune_cents"], dtype=float) / 100.0
        if len(comp_rows):
            pm = np.isin(comp_rows[:, 1], (0, 2, 3, 4))
            st_idx = comp_rows[:, 2].astype(int)
            comp_rows[pm, 4] += comp_oct[st_idx[pm]] + comp_det[st_idx[pm]]
            delay_samps = round(SR * s["course_delay_ms"] / 1000.0)
            offsets = {}
            for i, r in enumerate(comp_rows):
                if r[1] == 0:
                    st = int(r[2])
                    rng = np.random.default_rng(np.random.SeedSequence([e["seed"], int(r[10]), st + 6, int(r[3])]))
                    base_pos = nominal_positions[i] if nominal_positions[i] > 0 else pos_strings[st]
                    comp_rows[i, 8] = (base_pos + spread / 2.0) * rng.uniform(1.0 - x["jitter"], 1.0 + x["jitter"])
                    if not 0 < comp_rows[i, 8] < 0.5:
                        raise ValueError("companion course pluck position must be between 0 and 0.5")
                    # Downstroke (col 7 == 0) hits main first, then companion; upstroke reverses.
                    offsets[int(r[10])] = (0, delay_samps) if r[7] == 0 else (delay_samps, 0)
            # Apply staggered delays to both main and companion events of each struck token.
            if delay_samps > 0:
                for i in range(len(all_rows)):
                    d_main, _ = offsets.get(int(all_rows[i, 10]), (0, 0))
                    all_rows[i, 0] += d_main
                for i in range(len(comp_rows)):
                    _, d_comp = offsets.get(int(comp_rows[i, 10]), (0, 0))
                    comp_rows[i, 0] += d_comp
        c_rows, c_pulses = _expand_polarization(comp_rows, pulses, 12, 6, scale=s["course_mix"])
        all_rows = np.vstack((all_rows, c_rows))
        all_pulses = np.vstack((all_pulses, c_pulses))
        comp_opens = opens_base + comp_oct + comp_det
        opens_all = np.r_[opens_all, comp_opens, comp_opens + cents / 100.0]
        t60_all = np.tile(t60_all, 2)
        lmix_all = np.tile(lmix_all, 2)
        disp_all = np.tile(disp_all, 2)
        bank_all = np.vstack((bank12, bank12))
        stages_all = np.vstack((stages12, stages12))
        pickup_opens.extend(un_capoed_opens + comp_oct + comp_det)

    if len(all_rows):
        order = np.argsort(all_rows[:, 0], kind="stable")
        all_rows, all_pulses = all_rows[order], all_pulses[order]

    # Run shared Numba waveguides; each (owner, physical_string) gets its own output lane
    # so magnetic pickup spatial comb delays match each string's open period.
    raw_strings = _render(
        all_rows, all_pulses, n_samples, owners * n_channels, SR,
        opens_all, t60_all, lmix_all, disp_all,
        s["release_t60"][0], s["choke_seconds"],
        1.0 - math.exp(-1.0 / (s["pitch_smoothing_ms"] * SR / 1000.0)),
        bridge["coupling"], 0.0,
        np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0),
        0.0, 1.0, 1.0, e["silence_threshold"],
        bank_all, stages_all,
        continuous=True,
        glide=1.0 - math.exp(-1.0 / (s["damping_glide_ms"] * SR / 1000.0)),
        contact=round(x["contact_ms"] * SR / 1000.0),
        contact_keep=x["restrike_keep"],
        fractional_pluck=bool(x.get("fractional_pluck", True)),
        reflected=stiffness is not None,
    )
    raw_strings += pick_clicks

    # Magnetic pickup spatial comb + Gaussian polepiece aperture per string
    out = np.zeros((owners, n_samples))
    body_drive = np.zeros((owners, n_samples))
    w_norm = sum(abs(w) for w in p["weight"])
    for own in range(owners):
        for ch in range(n_channels):
            y = raw_strings[own * n_channels + ch]
            body_drive[own] += y
            if stiffness is not None:
                out[own] += stiff_string.pickups(y, p, open_hz[ch], stiffness[ch]) / w_norm
                continue
            period = SR / (440.0 * 2.0 ** ((pickup_opens[ch] - 69.0) / 12.0))
            picked = np.zeros_like(y)
            for pos, ap, wt in zip(p["position"], p["aperture"], p["weight"]):
                # Round-trip wave time from pickup to bridge and back = (d_p / L_open) * T_open.
                delayed = _fractional_delay(y, pos * period)
                comb = y - delayed
                # Every pickup hears a standing wave at the same moment, midway
                # between the wave's trip to the bridge and its return.
                if pos < max(p["position"]):
                    comb = _fractional_delay(comb, (max(p["position"]) - pos) * period / 2)
                picked += wt * _aperture_smooth(comb, ap * period)
            out[own] += picked / w_norm
    return out, body_drive


def render(events, seconds, owners=1, config=None, *,
           bypass_amp=False, tone=None, drive=None, input_gain=None, bright=None,
           tremolo_depth=None, tremolo_rate_hz=None, spring_mix=None):
    """Render 11-column guitar events through waveguides, magnetic pickups and amp.

    Returns `[owners, samples]` float64 audio at 48 kHz.
    Kinds: 0 pluck, 1 release, 2 pitch ramp, 3 hammer, 4 pull, 5 damp.
    On attacks, column 8 is pluck position override; column 9 is hardness
    (0 preset/pick, 1 flesh/thumb, 2 bright/hard pick).
    """
    c = config or load_config()
    if not math.isfinite(seconds) or seconds < 0 or not isinstance(owners, int) or owners < 1:
        raise ValueError("invalid duration or owner count")
    rows = np.asarray(events, dtype=float).reshape(-1, 11)
    if not np.all(np.isfinite(rows)):
        raise ValueError("events must be finite")
    for row in rows:
        if (row[0] < 0 or row[1] not in range(6) or row[2] not in range(6) or row[3] not in range(owners)
                or not 0 <= row[5] <= 127 or row[10] < 0 or row[10] != round(row[10]) or row[6] < 0
                or row[7] not in (0, 1)
                or (row[9] not in (0, 1, 2) if row[1] != 5 else not (row[9] == 0 or 0.005 <= row[9] <= 2))):
            raise ValueError("invalid event")
        if row[1] == 1 and row[8] not in (0, 1, 2):
            raise ValueError("release policy must be normal, let ring, or force")
        if row[1] in (0, 2, 3, 4):
            assign_string(row[4], c, int(row[2]) + 1)

    rows = rows[np.argsort(rows[:, 0], kind="stable")].copy()
    s, x, b, bridge, p, e = (c[k] for k in ("strings", "excitation", "body", "bridge", "pickup", "engine"))
    n_samples = round(seconds * SR)
    if n_samples == 0:
        return np.zeros((owners, 0), dtype=np.float64)
    detune = np.asarray(s["string_detune_cents"], dtype=float) / 100.0
    opens_base = np.asarray(s["open_midi"], dtype=float) + detune
    # Capo shortens speaking length without changing string wave speed, so the magnetic
    # pickup delay always tracks the un-capoed scale-length open pitch.
    un_capoed_opens = opens_base - float(s.get("capo", 0))

    # Preprocess releases and automatic refret damping on pitch changes.
    current, choked, kept, moves, held = {}, set(), [], {}, {}
    for row in rows:
        token = int(row[10])
        if row[1] == 2:
            moves[int(row[0]), token] = abs(row[4] - current.get(token, row[4]))
        string = int(row[2])
        if row[1] == 0 and string in held:
            start, old, own = held[string]
            if abs(current[old] - row[4]) > 0.01:
                kept.append(np.array([max(start + 1, row[0] - round(s["refret_ms"] * SR / 1000)), 5, string, own,
                                      0, 0, 0, 0, 0, s["refret_t60"], old]))
        if row[1] in (0, 3, 4):
            held[string] = (row[0], token, row[3])
        if row[1] in (0, 2, 3, 4):
            current[token] = row[4]
        elif row[1] == 5:
            choked.add(token)
        elif row[1] == 1:
            pit = current.get(token, s["open_midi"][string] + 1)
            is_open = abs(pit - s["open_midi"][string]) < 0.01
            if token in choked or (is_open and row[8] != 2):
                continue
            f = 440.0 * 2.0 ** ((pit - 69.0) / 12.0)
            row[9] = np.interp(np.log(f), np.log(s["release_hz"]), s["release_t60"])
        kept.append(row)
    rows = np.asarray(kept, dtype=float).reshape(-1, 11)

    # Apply per-string micro-detune to event pitches (subtle chorus on ostrich/real strings).
    if len(rows):
        pitch_mask = np.isin(rows[:, 1], (0, 2, 3, 4))
        rows[pitch_mask, 4] += detune[rows[pitch_mask, 2].astype(int)]

    pos_strings = x.get("position_strings", [x["position"]] * 6)
    pick_strings = x.get("pick_ms_strings", [x["pick_ms"]] * 6)
    lp_strings = x.get("lowpass_hz_strings", [x["lowpass_hz"]] * 6)

    twelve = s["course_mix"] > 1e-6
    n_channels = 12 if twelve else 6
    spread = s["course_position_spread"] if twelve else 0.0

    # A string with a stated stiffness is plucked and picked up by place, not by delay.
    stiffness = s.get("stiffness")
    open_hz = 440.0 * 2.0 ** ((un_capoed_opens - 69.0) / 12.0)
    reach = 512 if stiffness is None else stiff_string.pluck_reach(min(open_hz))
    if stiffness is not None and twelve:
        raise ValueError("strings.stiffness describes six single strings, not courses")
    pulses = np.zeros((len(rows), reach))
    slides = np.zeros((owners, n_samples))
    pick_clicks = np.zeros((owners * n_channels, n_samples))
    nominal_positions = rows[:, 8].copy() if len(rows) else np.zeros(0)

    fretted = "frets" in c
    for i, row in enumerate(rows):
        st = int(row[2])
        own = int(row[3])
        if row[1] == 2 and moves.get((int(row[0]), int(row[10])), 0) >= 2 and x["slide_noise"] > 0:
            rng = np.random.default_rng(np.random.SeedSequence([e["seed"], int(row[10]), int(row[0])]))
            if rng.random() < 0.35:
                length = min(2400, max(144, int(row[6])))
                burst = lfilter([1, -1], [1, -0.8], rng.normal(size=length)) * np.sin(np.pi * np.arange(length) / length) ** 2
                burst /= max(np.sqrt(np.sum(burst * burst)), 1e-12)
                onset = int(row[0])
                end = min(n_samples, onset + length)
                if end > onset:
                    slides[own, onset:end] += burst[:end - onset] * x["slide_noise"]
        if row[1] not in (0, 3, 4):
            continue
        rng = np.random.default_rng(np.random.SeedSequence([e["seed"], int(row[10]), st, own]))
        base_pos = row[8] if row[8] > 0 else pos_strings[st]
        row[8] = (base_pos - spread / 2.0) * rng.uniform(1.0 - x["jitter"], 1.0 + x["jitter"])
        if not 0 < row[8] < 0.5:
            raise ValueError("pluck position must be between 0 and 0.5")
        hardness = int(row[9])
        width = pick_strings[st] * (2.1 if hardness == 1 else 0.72 if hardness == 2 else 1.0)
        pole = math.exp(-2.0 / (SR * width / 1000.0))
        pulse = (1.0 - pole) * pole ** np.arange(512)
        cutoff = lp_strings[st] * (0.55 if hardness == 1 else 1.35 if hardness == 2 else 1.0)
        cutoff = min(20000.0, cutoff * max(row[5] / 127.0, 0.01) ** x["velocity_corner_exponent"])
        alpha = 1.0 - math.exp(-2.0 * math.pi * cutoff / SR)
        amplitude = (row[5] / 127.0) ** x["velocity_exponent"]
        amplitude *= STROKE.get(int(row[1]), 1.0)
        pulse = amplitude * lfilter([alpha], [1.0, -(1.0 - alpha)], pulse)
        if stiffness is not None and not fretted:
            pulse = stiff_string.pluck(pulse, row[8], x.get("pluck_comb", 1.0), open_hz[st], stiffness[st], reach)
        pulses[i, :len(pulse)] = pulse
        if row[1] == 0 and x["pick_noise"] > 0:
            length = 144
            burst = lfilter([1, -1], [1, -0.7], rng.normal(size=length)) * np.exp(-np.arange(length) / 28.0)
            burst /= max(np.sqrt(np.sum(burst * burst)), 1e-12)
            onset = int(row[0])
            end = min(n_samples, onset + length)
            if end > onset:
                pick_clicks[own * n_channels + st, onset:end] += burst[:end - onset] * x["pick_noise"] * amplitude

    if fretted:
        out = _fretted(rows, nominal_positions, n_samples, owners, un_capoed_opens, c) + pick_clicks.reshape(owners, n_channels, -1).sum(1)
        body_drive = np.zeros_like(out)
    else:
        out, body_drive = _waveguides(rows, pulses, nominal_positions, pick_clicks, n_samples, owners, opens_base, un_capoed_opens, c)

    # Optional hollow-body top/cavity resonance coloration
    if b["mix"] > 1e-9:
        out += _hollow_body(body_drive, b, sr=SR)

    out += slides

    # Passive pickup RLC coil resonance + tone pot loading
    out = pickup_circuit(out, p, tone_override=tone, sr=SR)

    # Small valve amplifier, spring reverb, tremolo and loudspeaker cabinet stage
    if not bypass_amp and not c["amp"].get("bypass", False):
        out = amplify(
            out, c["amp"], sr=SR,
            drive=drive,
            input_gain=input_gain,
            bright=bright,
            tremolo_depth=tremolo_depth,
            tremolo_rate_hz=tremolo_rate_hz,
            spring_mix=spring_mix,
        )

    out = out * e["output_gain"]
    return _output_guard(out, 0.85, 0.98)


def note(on, off, pitch, velocity, string, token, sr=SR, owner=0, kind=0, hardness=0, let_ring=False):
    """A pluck or legato destination with an explicit release, in seconds."""
    return [
        [round(on * sr), kind, string - 1, owner, pitch, velocity, 0.008 * sr, 1, 0, hardness, token],
        [round(off * sr), 1, string - 1, owner, 0, 0, 0, 0, int(let_ring), 0, token],
    ]


@lru_cache(maxsize=1)
def stroke_profile():
    return tomllib.loads(data_path("guitar", "stroke.toml").read_text())


def strum(on, duration, pitches, config, velocity=90, direction="down", speed_ms=None,
          strings=None, accent=1.0, muted=False, fingers=1, token=0, owner=0, hardness=0,
          let_ring=True, tempo_bpm=100.0, reach=None, humanize=True):
    """One hand stroke across explicit chord strings, or a rasgueado of sweeps.

    Matches soundbench.scripts.models.guitar.strum conventions and supports
    unison/ostrich tunings where multiple strings carry the same pitch.
    Each call uses tokens token .. token+23.
    """
    if direction not in ("down", "up") or (speed_ms is not None and not 10 <= speed_ms <= 80) or not isinstance(fingers, int) or not 1 <= fingers <= 4:
        raise ValueError("direction down/up, speed 10..80 ms, fingers 1..4")
    if not 0 < accent <= 1.5 or not 1 <= velocity <= 127 or duration <= 0 or not 30 <= tempo_bpm <= 300:
        raise ValueError("invalid strum dynamics, duration or tempo")
    if strings is None or len(strings) != len(pitches) or len(set(strings)) != len(strings) or not len(strings):
        raise ValueError("strum needs distinct explicit strings paired with pitches")
    if reach is not None and (not isinstance(reach, int) or not 1 <= reach <= len(strings)):
        raise ValueError("reach is a string count within the chord")
    if muted is not True and muted is not False and not 0.005 <= muted <= 2:
        raise ValueError("muted is a boolean or a damping T60 of 5 ms to 2 s")
    pairs = sorted(zip(strings, pitches))
    for string, pitch in pairs:
        assign_string(pitch, config, string)
    hand = stroke_profile()
    rng = np.random.default_rng(np.random.SeedSequence([config["engine"]["seed"], token, owner]))
    jitter = lambda sigma, size=None: rng.lognormal(0, sigma, size) if humanize else np.ones(size) if size else 1.0
    exponent = config["excitation"]["velocity_exponent"]
    t60 = config["strings"]["choke_seconds"] if muted is True else muted
    rows, start = [], on
    for finger in range(fingers):
        down = (direction == "down") != bool(finger % 2)
        struck = sorted(pairs, reverse=down)
        count = reach or (len(struck) if down else min(len(struck), int(rng.integers(hand["up_reach"][0], hand["up_reach"][1] + 1)) if humanize else hand["up_reach"][1]))
        struck = struck[:count]
        span = speed_ms
        if span is None:
            six = hand["six_string_ms"] * (90 / velocity) ** hand["velocity_exponent"] * (100 / tempo_bpm) ** hand["tempo_exponent"]
            span = six * (1 if down else hand["up_factor"]) * jitter(hand["spread_sigma"]) * max(1, abs(struck[-1][0] - struck[0][0])) / 5
        weights = np.array([abs(b[0] - a[0]) * (1 + hand["resistance"] * (a[0] - 1) / 5) for a, b in zip(struck, struck[1:])])
        weights = weights * jitter(hand["gap_sigma"], len(weights)) if len(weights) else weights
        offsets = np.r_[0, np.cumsum(weights) / max(weights.sum(), 1e-12) * span / 1000]
        forces = hand["last_first_force"] ** (np.arange(count) / max(1, count - 1)) * 0.92 ** finger * jitter(hand["force_sigma"], count)
        for i, (string, pitch) in enumerate(struck):
            t = start + offsets[i]
            vel = min(127, max(1, round(velocity * (forces[i] * (accent if i == 0 else 1)) ** (1 / exponent))))
            ident = token + finger * 6 + i
            evs = note(t, t + (0.065 if muted is True else duration), pitch, vel, string, ident,
                       owner=owner, hardness=hardness, let_ring=let_ring and not muted)
            # Mark stroke direction in col 7 (0 down / 1 up) for 12-string course crossing.
            evs[0][7] = 0 if down else 1
            rows += evs
            if muted:
                rows.append([round((t + hand["mute_ms"] / 1000) * SR), 5, string - 1, owner, 0, 0, 0, 0, 0, t60, ident])
        start += max(0.035, offsets[-1] + 0.003)
    return rows
