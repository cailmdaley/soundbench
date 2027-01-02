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

import json
import math
from pathlib import Path

import numpy as np
from scipy.signal import butter, lfilter, sosfilt
from soundbench.scripts.models import fretted_string, guitar, stiff_string
from soundbench.scripts.models.amplifier import SPEAKER_PRESETS, amplify
from soundbench.scripts.models.banjo import _output_guard, _render
from soundbench.scripts.models.dsp import (
    aperture_smooth,
    assign_plucked_string,
    hollow_body,
    pickup_circuit as _pickup_circuit,
)
from soundbench.scripts.models.string_loss import dispersion_stages, loss_bank
from soundbench.scripts.paths import PRESETS, read_preset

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
    return assign_plucked_string(pitch, config, explicit, sounding, started, label="electric guitar")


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


def pickup_circuit(y, pickup_cfg, tone_override=None, sr=SR):
    """Passive magnetic pickup RLC resonance + tone pot/capacitor roll-off."""
    return _pickup_circuit(y, pickup_cfg, tone_override=tone_override, sr=sr, min_fc=200.0,
                           default_tone_min_hz=480.0, max_tone_hz=14000.0)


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
    bank12 = loss_bank(s, paired=True, min_t60=10.0)
    stages12 = dispersion_stages(s, SR, min_t60=10.0)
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
                picked += wt * aperture_smooth(comb, ap * period, max_radius=32)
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
    rows, moves = guitar.preprocess_events(rows, s, SR)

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
        out += hollow_body(body_drive, b, sr=SR)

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


note = guitar.note
stroke_profile = guitar.stroke_profile


def strum(on, duration, pitches, config, velocity=90, direction="down", speed_ms=None,
          strings=None, accent=1.0, muted=False, fingers=1, token=0, owner=0, hardness=0,
          let_ring=True, tempo_bpm=100.0, reach=None, humanize=True):
    """One hand stroke across explicit chord strings, marking stroke direction in col 7."""
    return guitar.strum(
        on, duration, pitches, config, velocity=velocity, direction=direction, speed_ms=speed_ms,
        strings=strings, accent=accent, muted=muted, fingers=fingers, token=token, owner=owner,
        hardness=hardness, let_ring=let_ring, tempo_bpm=tempo_bpm, reach=reach, humanize=humanize,
        mark_direction=True,
    )
