"""Egyptian quarter-tone free-reed accordion: pressure-driven reeds, musette chorus and chamber formants.

Each key opens a wooden pallet feeding bellows pressure across one or more
cantilevered steel free reeds (e.g., 8' center reed, detuned 8' musette reeds,
16' bassoon or 4' piccolo). Bellows pressure governs loudness, speech speed,
aerodynamic pitch droop (harder blowing pulls low steel tongues slightly flat)
and asymmetric slot-aperture brightness (even harmonics bloom strongly from
soft to loud). Multi-reed musette detuning tapers gently across the compass so
beat rates stay musical from bass through treble.

Reeds radiate through a bilinear reed-block, cassotto/grille formant bank,
subtle chamber saturation and passive stereo wooden-body reflections, layered
with gated bellows airflow turbulence and wooden/felt pallet clicks.

Acoustic design draws on Fletcher & Rossing free-reed physics and conceptual
ideas (register-tapered musette curves, staggered reed speech, articulated
re-pressurization and felt pallet transients) from `blood-sound` (MIT License,
Anomaly 2026); all code and fitted parameters are original to Soundbench.
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit
from scipy.signal import butter, sosfilt

from .keys_common import SR, load_config as _load, curve, smooth, finish
from .maqam import (
    MaqamTuning,
    note_offset_cents,
    parse_tuning,
    pitch_curve_for_note,
    sample_pitch_curve,
)
from soundbench.scripts.paths import preset_path

CONFIG = preset_path("accordion")
MIN_MIDI = 28
MAX_MIDI = 103
P_REF = 0.72


# ---------------------------------------------------------------------------
# Bilinear filters (exact match to JAX frequency-domain twin)
# ---------------------------------------------------------------------------

def _peaking_sos(fc: float, q: float, gain_db: float, sr: float = SR) -> np.ndarray:
    A = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * math.pi * float(fc) / sr
    cw = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * max(float(q), 0.1))
    b0 = 1.0 + alpha * A
    b1 = -2.0 * cw
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * cw
    a2 = 1.0 - alpha / A
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _butter2_hp_sos(fc: float, sr: float = SR) -> np.ndarray:
    return butter(2, min(max(float(fc), 12.0), sr * 0.44), "highpass", fs=sr, output="sos")


def _butter3_lp_sos(fc: float, sr: float = SR) -> np.ndarray:
    return butter(3, min(max(float(fc), 200.0), sr * 0.44), "lowpass", fs=sr, output="sos")


def build_body_sos(body: dict, sr: float = SR) -> np.ndarray:
    """Build exact cascaded SOS for the wooden reed-block, cassotto and grille radiator."""
    sections = [_butter2_hp_sos(body.get("highpass_hz", 55.0), sr)]
    for hz, q, db in zip(
        body.get("formant_hz", []),
        body.get("formant_q", []),
        body.get("formant_db", []),
    ):
        if abs(float(db)) > 1e-6:
            sections.append(_peaking_sos(float(hz), float(q), float(db), sr))
    sections.append(_butter3_lp_sos(body.get("lowpass_hz", 9000.0), sr))
    return np.vstack(sections)


# ---------------------------------------------------------------------------
# Passive wooden accordion-case stereo early reflections
# ---------------------------------------------------------------------------

@njit(cache=True)
def _allpass_delay(x: np.ndarray, delay: int, g: float) -> np.ndarray:
    n = len(x)
    out = np.empty(n, dtype=np.float64)
    buf = np.zeros(delay, dtype=np.float64)
    p = 0
    for i in range(n):
        v = buf[p]
        u = x[i] - g * v
        buf[p] = u
        out[i] = v + g * u
        p += 1
        if p == delay:
            p = 0
    return out


def _case_early_reflections(stereo: np.ndarray, *, mix: float = 0.16, lp_hz: float = 2800.0, size: float = 0.72, sr: float = SR) -> np.ndarray:
    """Compact passive stereo reflections of the accordion treble grill and bellows chest."""
    if mix <= 1e-6 or len(stereo) == 0:
        return stereo
    n = len(stereo)
    refl_src = sosfilt(butter(2, min(float(lp_hz), sr * 0.44), "lowpass", fs=sr, output="sos"), stereo, axis=0)
    taps_l = [(2.6, 0.34), (4.7, -0.27), (7.3, 0.23), (10.6, -0.18), (14.4, 0.13)]
    taps_r = [(3.1, 0.34), (5.3, -0.26), (8.1, 0.22), (11.7, -0.17), (15.8, 0.12)]
    wet = np.zeros_like(stereo)
    for ch, taps in ((0, taps_l), (1, taps_r)):
        other = 1 - ch
        acc = np.zeros(n, dtype=np.float64)
        for ms, g in taps:
            d = max(1, round(ms * float(size) * sr / 1000.0))
            if d < n:
                acc[d:] += g * (0.76 * refl_src[: n - d, ch] + 0.24 * refl_src[: n - d, other])
        d1 = max(23, round((3.4 if ch == 0 else 3.9) * float(size) * sr / 1000.0))
        d2 = max(37, round((5.8 if ch == 0 else 6.4) * float(size) * sr / 1000.0))
        acc = _allpass_delay(_allpass_delay(acc, d1, 0.40), d2, 0.38)
        wet[:, ch] = acc
    return stereo + float(mix) * wet


# ---------------------------------------------------------------------------
# Configuration loading and validation
# ---------------------------------------------------------------------------

def load_config(path=CONFIG) -> dict:
    cfg = _load("accordion", path)
    eng = cfg["engine"]
    if not 380.0 <= float(eng.get("a4_hz", 440.0)) <= 480.0:
        raise ValueError("accordion a4_hz must be in [380, 480]")
    v = cfg["voice"]
    if not 0.002 <= float(v["attack_s"]) <= 0.4:
        raise ValueError("invalid voice.attack_s")
    if not 0.004 <= float(v["release_s"]) <= 0.5:
        raise ValueError("invalid voice.release_s")
    if not isinstance(v.get("ranks"), list) or not v["ranks"]:
        raise ValueError("accordion voice.ranks must be a nonempty list")
    for rk in v["ranks"]:
        if not -24.0 <= float(rk["semitones"]) <= 24.0:
            raise ValueError("invalid rank semitones")
        if not 0.0 <= float(rk["gain"]) <= 4.0:
            raise ValueError("invalid rank gain")
        if not 0.05 <= float(rk.get("rolloff", 1.0)) <= 4.0:
            raise ValueError("invalid rank rolloff")
        if not 200.0 <= float(rk.get("cutoff_hz", 3000.0)) <= 20000.0:
            raise ValueError("invalid rank cutoff_hz")
    body = cfg["body"]
    fhz, fq, fdb = body.get("formant_hz", []), body.get("formant_q", []), body.get("formant_db", [])
    if not (len(fhz) == len(fq) == len(fdb)):
        raise ValueError("body formant_hz, formant_q, formant_db must have equal length")
    for hz, q, db in zip(fhz, fq, fdb):
        if not 30.0 <= float(hz) <= 18000.0 or not 0.2 <= float(q) <= 18.0 or abs(float(db)) > 24.0:
            raise ValueError("body formant parameters out of range")
    if not 15.0 <= float(body.get("highpass_hz", 55.0)) <= 600.0:
        raise ValueError("invalid body.highpass_hz")
    if not 400.0 <= float(body.get("lowpass_hz", 9000.0)) <= 20000.0:
        raise ValueError("invalid body.lowpass_hz")
    return cfg


def validate_notes(notes, seconds: float, controls) -> None:
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise ValueError("render duration must be positive")
    for n in notes:
        p = n["pitch"]
        if not MIN_MIDI <= p <= MAX_MIDI or int(p) != p:
            raise ValueError(f"accordion compass is MIDI {MIN_MIDI}..{MAX_MIDI}, got {p}")
        if not 1 <= n["velocity"] <= 127:
            raise ValueError("note velocity must be 1..127")
        if (
            n.get("off") is None
            or not all(math.isfinite(n[k]) for k in ("time", "off"))
            or not 0.0 <= n["time"] < n["off"] <= seconds
        ):
            raise ValueError("every note needs a finite note-off inside the render")
    for item in controls:
        t, cc, val = item[0], item[1], item[2]
        if not math.isfinite(t) or not 0.0 <= t <= seconds or type(cc) is not int or not 0 <= cc <= 127 or not 0 <= val <= 127:
            raise ValueError("invalid accordion controller event")


# ---------------------------------------------------------------------------
# Acoustic helpers & Numba free-reed synthesis kernel
# ---------------------------------------------------------------------------

def musette_detune_cents(base_cents: float, taper: float, midi_pitch: float) -> float:
    """Register-scaled musette detuning: slightly wider in bass, tapered in treble."""
    if abs(base_cents) < 1e-6:
        return 0.0
    oct_rel = (float(midi_pitch) - 69.0) / 12.0
    scale = min(1.85, max(0.45, 2.0 ** (-float(taper) * oct_rel)))
    return float(base_cents) * scale


def velocity_to_pressure(velocity: float, v_cfg: dict) -> float:
    """Map MIDI velocity (1..127) smoothly onto nominal bellows pressure."""
    u = max(0.0, min(1.0, float(velocity) / 127.0))
    p_min = float(v_cfg.get("vel_min_pressure", 0.20))
    p_max = float(v_cfg.get("vel_max_pressure", 1.25))
    gamma = float(v_cfg.get("vel_gamma", 1.15))
    return p_min + (p_max - p_min) * (u ** gamma)


@njit(cache=True, fastmath=False)
def _synth_rank_numba(
    f_inst: np.ndarray,
    p_note: np.ndarray,
    h_nums: np.ndarray,
    h_phases: np.ndarray,
    h_ripple: np.ndarray,
    on_samples: int,
    stagger_s: float,
    attack_s: float,
    harm_lag: float,
    release_s: float,
    rolloff0: float,
    p_rolloff: float,
    even0: float,
    p_even: float,
    h2_0: float,
    p_h2: float,
    cutoff0: float,
    p_cutoff: float,
    amp_power: float,
    sr: float,
) -> np.ndarray:
    """Synthesize one free-reed rank with continuous phase and pressure-coupled harmonics.

    Harmonic weights update smoothly every 48 samples (1 ms) with linear
    interpolation so dynamic bellows swells and shakes morph brightness and
    even-harmonic bloom without zipper artifacts.
    """
    n = len(f_inst)
    n_h = len(h_nums)
    out = np.zeros(n, dtype=np.float64)
    if n == 0 or n_h == 0:
        return out

    # Cumulative continuous phase (exact integral of instantaneous f0)
    phi = np.empty(n, dtype=np.float64)
    acc = 0.0
    two_pi_dt = 2.0 * math.pi / sr
    for i in range(n):
        phi[i] = acc
        acc += two_pi_dt * f_inst[i]

    # Precompute per-harmonic onset rates and release decay
    inv_tau_h = np.empty(n_h, dtype=np.float64)
    for k in range(n_h):
        hk = h_nums[k]
        tau_h = max(attack_s * (1.0 + harm_lag * math.sqrt(max(0.0, hk - 1.0))), 5e-4)
        inv_tau_h[k] = 1.0 / tau_h

    inv_rel = 1.0 / max(release_s, 1e-3)
    stagger_n = stagger_s * sr
    block = 48

    amps_prev = np.empty(n_h, dtype=np.float64)
    amps_next = np.empty(n_h, dtype=np.float64)

    # Helper inline calculation at sample idx -> write into buf
    def _calc_amps(idx, buf):
        p = max(0.08, p_note[idx])
        pr = p / P_REF
        lp = math.log(pr)
        f0 = max(25.0, f_inst[idx])
        ro = min(3.6, max(0.10, rolloff0 - p_rolloff * lp))
        ev = min(3.0, max(0.02, even0 * (pr ** p_even)))
        h2b = min(4.0, max(0.04, h2_0 * (pr ** p_h2)))
        fc = min(18000.0, max(220.0, cutoff0 * (pr ** p_cutoff)))
        sq_sum = 0.0
        for k in range(n_h):
            hk = h_nums[k]
            fh = hk * f0
            if fh >= sr * 0.445:
                buf[k] = 0.0
                continue
            r4 = (fh / fc) ** 4
            a = (hk ** (-ro)) / math.sqrt(1.0 + r4)
            hi = int(hk + 0.5)
            if hi == 2:
                a *= ev * h2b
            elif (hi & 1) == 0:
                a *= ev
            a *= h_ripple[k]
            buf[k] = a
            sq_sum += a * a
        norm = math.sqrt(sq_sum * 0.5) + 1e-12
        g_p = (pr ** amp_power) / norm
        for k in range(n_h):
            buf[k] *= g_p

    _calc_amps(0, amps_prev)

    for b0 in range(0, n, block):
        b1 = min(n, b0 + block)
        _calc_amps(b1 - 1, amps_next)
        span = float(max(1, b1 - b0))
        for i in range(b0, b1):
            # Speech age & release envelope
            age_n = float(i) - stagger_n
            if age_n <= 0.0:
                continue
            age_s = age_n / sr
            rel_env = 1.0
            if i > on_samples:
                rel_env = math.exp(-(float(i - on_samples) / sr) * inv_rel)
            u = float(i - b0) / span
            ph = phi[i]
            s_val = 0.0
            for k in range(n_h):
                ak = amps_prev[k] + u * (amps_next[k] - amps_prev[k])
                if ak <= 1e-9:
                    continue
                atk_k = 1.0 - math.exp(-age_s * inv_tau_h[k])
                s_val += ak * atk_k * math.sin(h_nums[k] * ph + h_phases[k])
            out[i] = s_val * rel_env
        for k in range(n_h):
            amps_prev[k] = amps_next[k]

    return out


# ---------------------------------------------------------------------------
# Full stereo renderer & single-note mono twin helper
# ---------------------------------------------------------------------------

def render_single_note_mono(
    midi_pitch: int,
    pressure: float,
    duration_s: float,
    total_s: float,
    cfg: dict,
    *,
    onset_s: float = 0.05,
    include_mechanics: bool = True,
    include_ripple: bool = False,
    include_scatter: bool = False,
    seed: int | None = None,
) -> np.ndarray:
    """Render one isolated mono note at exact constant bellows pressure (matches JAX twin)."""
    n = round(total_s * SR)
    start = round(onset_s * SR)
    off = min(n, round((onset_s + duration_s) * SR))
    if off <= start:
        return np.zeros(n, dtype=np.float64)

    eng = cfg["engine"]
    v = cfg["voice"]
    body = cfg["body"]
    mech = cfg.get("mechanics", {})
    a4_hz = float(eng.get("a4_hz", 440.0))
    use_seed = int(eng["seed"] if seed is None else seed)

    f_nom = a4_hz * (2.0 ** ((midi_pitch - 69.0) / 12.0))
    oct_rel = (midi_pitch - 60.0) / 12.0
    p_eff = max(0.08, float(pressure))

    # Release and attack scaling
    rel_s = float(v["release_s"]) * ((261.63 / max(f_nom, 40.0)) ** float(v.get("release_key_power", 0.25)))
    atk_base = (
        float(v["attack_s"])
        * ((261.63 / max(f_nom, 40.0)) ** float(v.get("attack_key_power", 0.40)))
        * ((P_REF / p_eff) ** float(v.get("attack_pressure_power", 0.25)))
    )
    end = min(n, off + round(max(rel_s * 10.0, 0.12) * SR))
    length = end - start
    p_seg = np.full(length, p_eff, dtype=np.float64)

    # Pitch-pressure droop
    droop_c = (
        float(v.get("pitch_droop_cents", -3.0))
        * ((261.63 / max(f_nom, 45.0)) ** float(v.get("pitch_droop_key_power", 0.65)))
        * (p_eff - P_REF)
    )

    level_tilt = 10.0 ** (float(v.get("level_tilt_db", 0.0)) * oct_rel / 20.0)
    note_scale = float(v.get("note_scale", 0.18)) * level_tilt
    ripple_db = float(v.get("ripple_db", 0.0)) if include_ripple else 0.0
    harm_lag = float(v.get("harmonic_attack_lag", 0.35))
    amp_pow = float(v.get("amp_pressure_power", 1.35))

    sig = np.zeros(n, dtype=np.float64)
    note_sig = np.zeros(length, dtype=np.float64)
    for ri, rk in enumerate(v["ranks"]):
        rk_gain = float(rk["gain"])
        if rk_gain <= 0.0:
            continue
        rk_midi = midi_pitch + float(rk["semitones"])
        det_c = musette_detune_cents(float(rk.get("detune_cents", 0.0)), float(rk.get("musette_taper", 0.35)), rk_midi)
        rs = np.random.default_rng([use_seed, 5171, ri, int(round(rk_midi))])
        if include_scatter:
            sc = float(rk.get("tuning_scatter_cents", v.get("tuning_scatter_cents", 0.0)))
            if sc > 0.0:
                det_c += float(rs.normal(0.0, sc))
        f0 = a4_hz * (2.0 ** ((rk_midi - 69.0 + (det_c + droop_c) / 100.0) / 12.0))
        if f0 >= SR * 0.44:
            continue
        max_h = int(rk.get("max_harmonics", 40))
        n_h = max(1, min(max_h, int(SR * 0.445 / max(f0, 20.0))))
        h_nums = np.arange(1, n_h + 1, dtype=np.float64)
        h_phases = rs.uniform(0.0, 2.0 * math.pi, n_h)
        if ripple_db > 0.0:
            h_rip = 10.0 ** (rs.normal(0.0, ripple_db * 0.5, n_h) / 20.0)
        else:
            h_rip = np.ones(n_h, dtype=np.float64)
        rk_cut = float(rk.get("cutoff_hz", 3000.0)) * (2.0 ** (float(rk.get("key_tilt", v.get("key_tilt", 0.0))) * oct_rel))
        f_arr = np.full(length, f0, dtype=np.float64)
        rk_y = _synth_rank_numba(
            f_arr,
            p_seg,
            h_nums,
            h_phases,
            h_rip,
            off - start,
            float(rk.get("stagger_s", 0.0)),
            atk_base * float(rk.get("attack_mult", 1.0)),
            harm_lag,
            rel_s,
            float(rk.get("rolloff", 1.0)),
            float(rk.get("pressure_rolloff", v.get("pressure_rolloff", 0.0))),
            float(rk.get("even_scale", 0.6)),
            float(rk.get("pressure_even", v.get("pressure_even", 0.0))),
            float(rk.get("h2_scale", 1.0)),
            float(rk.get("pressure_h2", v.get("pressure_h2", 0.0))),
            rk_cut,
            float(rk.get("pressure_cutoff", v.get("pressure_cutoff", 0.0))),
            amp_pow,
            float(SR),
        )
        note_sig += rk_gain * rk_y

    sig[start:end] += note_scale * note_sig

    # Body radiator (exact SOS cascade)
    sig = sosfilt(build_body_sos(body, SR), sig)

    # Optional subtle chamber saturation
    drive = float(body.get("chamber_drive", 0.0))
    if drive > 1e-6:
        asym = float(body.get("chamber_asym", 0.0))
        u = sig * drive
        if abs(asym) > 1e-9:
            sig = (np.tanh(u + asym) - math.tanh(asym)) / (1.0 - math.tanh(asym) ** 2) / drive
        else:
            sig = np.tanh(u) / drive

    # Optional gated bellows air & pallet click
    if include_mechanics:
        air_gain = float(mech.get("air_gain", 0.0))
        if air_gain > 0.0:
            rn_a = np.random.default_rng([use_seed, 7103, midi_pitch])
            gate = np.zeros(n, dtype=np.float64)
            gate[start:off] = 1.0
            gate = smooth(gate, 0.025)
            bp = butter(
                2,
                [float(mech.get("air_lo_hz", 350.0)), min(float(mech.get("air_hi_hz", 4200.0)), SR * 0.44)],
                "bandpass",
                fs=SR,
                output="sos",
            )
            wind = sosfilt(bp, rn_a.standard_normal(n))
            wind /= max(float(np.std(wind)), 1e-12)
            sig += air_gain * ((p_eff / P_REF) ** 0.9) * gate * wind

    return finish(sig, float(eng["output_gain"]))


def render(notes, seconds: float, config: dict | None = None, controls=(), bends=None, tuning=None) -> np.ndarray:
    """Render polyphonic stereo Egyptian quarter-tone accordion audio at 48 kHz.

    `notes`: list of dicts with keys `pitch`, `velocity`, `time`, `off` (and optional `channel`).
    `controls`: sequence of `(time_s, cc, value)` or `(time_s, cc, value, channel)` tuples.
    `bends`: optional `{channel: [(time_s, cents), ...]}` or flat `[(time_s, cents), ...]`.
    `tuning`: optional `MaqamTuning` or dict from `parse_tuning(options)`.
    """
    cfg = config or load_config()
    validate_notes(notes, seconds, controls)
    n = round(seconds * SR)
    if not notes:
        return np.zeros((n, 2), dtype=np.float64)

    eng = cfg["engine"]
    v = cfg["voice"]
    body = cfg["body"]
    mech = cfg.get("mechanics", {})
    seed = int(eng["seed"])
    a4_hz = float(eng.get("a4_hz", 440.0))
    rng = np.random.default_rng(seed)

    # Normalize controls to 3-tuples (t, cc, val) for bellows controls
    ctrl3 = [(float(e[0]), int(e[1]), float(e[2])) for e in controls]

    # Normalize bends to {channel: [(t, cents), ...]} while preserving arrival order at equal timestamps
    if bends is None:
        bends_by_ch = {}
    elif isinstance(bends, dict):
        bends_by_ch = {
            int(ch): sorted(((float(t), float(c)) for t, c in lst), key=lambda x: x[0])
            for ch, lst in bends.items()
        }
    else:
        bends_by_ch = {0: sorted(((float(t), float(c)) for t, c in bends), key=lambda x: x[0])}

    # Resolve MaqamTuning if a raw options dict was passed
    resolved_tuning = parse_tuning(tuning) if tuning is not None and not isinstance(tuning, MaqamTuning) else tuning

    # Active-key trajectory for polyphonic wind-chest sag and gated bellows air
    key_count = np.zeros(n, dtype=np.float64)
    for row in notes:
        s0 = max(0, min(n, round(row["time"] * SR)))
        s1 = max(s0, min(n, round(row["off"] * SR)))
        key_count[s0:s1] += 1.0

    # Continuous bellows expression (CC11) & optional direct bellows pressure (CC2)
    bellows_smooth = float(v.get("bellows_smooth_s", 0.018))
    cc11 = smooth(curve(ctrl3, 11, n, 127.0) / 127.0, bellows_smooth)
    has_cc2 = any(c == 2 for _, c, _ in ctrl3)
    cc2 = smooth(curve(ctrl3, 2, n, 100.0) / 100.0, bellows_smooth) if has_cc2 else np.ones(n, dtype=np.float64)

    # Bellows shake / tremolo (CC1 modwheel scales depth; CC76 optional shake rate 3..10 Hz)
    t_full = np.arange(n, dtype=np.float64) / SR
    has_cc1 = any(c == 1 for _, c, _ in ctrl3)
    shake_depth_base = float(v.get("shake_depth", 0.0))
    shake_max = float(v.get("shake_max_depth", 0.32))
    if has_cc1:
        cc1_u = smooth(curve(ctrl3, 1, n, 0.0) / 127.0, 0.025)
        shake_depth = np.clip(shake_depth_base + shake_max * cc1_u, 0.0, 0.65)
    else:
        shake_depth = np.full(n, shake_depth_base, dtype=np.float64)

    has_cc76 = any(c == 76 for _, c, _ in ctrl3)
    if has_cc76:
        shake_hz = smooth(3.0 + 7.0 * curve(ctrl3, 76, n, 54.0) / 127.0, 0.04)
    else:
        shake_hz = np.full(n, float(v.get("shake_hz", 6.0)), dtype=np.float64)

    shake_ph = 2.0 * math.pi * np.cumsum(shake_hz) / SR + float(rng.uniform(0.0, 2.0 * math.pi))
    shake_mod = 1.0 + shake_depth * np.sin(shake_ph)

    # Organic non-periodic bellows breathing (1 : phi incommensurate drift)
    b_hz = float(v.get("bellows_hz", 0.45))
    b_depth = float(v.get("bellows_depth", 0.025))
    if b_hz > 0.0 and b_depth > 0.0:
        ph1 = float(rng.uniform(0.0, 2.0 * math.pi))
        ph2 = float(rng.uniform(0.0, 2.0 * math.pi))
        breath_wave = 0.68 * np.sin(2.0 * math.pi * b_hz * t_full + ph1) + 0.32 * np.sin(2.0 * math.pi * b_hz * 1.6180339 * t_full + ph2)
    else:
        breath_wave = np.zeros(n, dtype=np.float64)

    # Polyphonic wind-chest pressure sag (glues chords organically)
    chest_sag = float(v.get("chest_sag", 0.022))
    sag_env = smooth(np.minimum(key_count, 8.0), 0.065) * chest_sag if chest_sag > 0.0 else np.zeros(n, dtype=np.float64)

    # Master bellows pressure multiplier
    p_master = np.clip(cc11 * cc2 * shake_mod * (1.0 + b_depth * breath_wave) * np.maximum(0.5, 1.0 - sag_env), 0.0, 1.6)
    # Derivative |dP/dt| drives bellows whoosh during active swells & shakes
    dp_dt = np.abs(np.gradient(p_master)) * SR
    dp_env = smooth(np.minimum(dp_dt, 8.0), 0.025)

    # Legato switch (CC68 >= 64)
    has_cc68 = any(c == 68 for _, c, _ in ctrl3)
    cc68_curve = curve(ctrl3, 68, n, 0.0) if has_cc68 else None

    # Sort notes deterministically and compute per-(channel, pitch) re-strike cutoffs
    ordered = sorted(
        notes,
        key=lambda x: (x["time"], x.get("channel", 0), x["pitch"], x["off"], x["velocity"]),
    )
    key_onsets: dict[tuple[int, int], list[int]] = {}
    for row in ordered:
        ch = int(row.get("channel", 0))
        key_onsets.setdefault((ch, int(row["pitch"])), []).append(round(row["time"] * SR))

    stereo_width = float(v.get("stereo_width", 0.24))
    ripple_db = float(v.get("ripple_db", 0.0))
    harm_lag = float(v.get("harmonic_attack_lag", 0.35))
    amp_pow = float(v.get("amp_pressure_power", 1.35))
    droop_base = float(v.get("pitch_droop_cents", -3.0))
    droop_kp = float(v.get("pitch_droop_key_power", 0.65))
    note_scale_base = float(v.get("note_scale", 0.18))
    level_tilt_db = float(v.get("level_tilt_db", 0.0))
    legato_crisp = float(v.get("legato_crisp", 0.45))

    click_gain = float(mech.get("click_gain", 0.0))
    click_decay_s = float(mech.get("click_decay_s", 0.008))
    click_bp = None
    if click_gain > 0.0:
        c_lo = float(mech.get("click_lo_hz", 260.0))
        c_hi = min(float(mech.get("click_hi_hz", 2200.0)), SR * 0.44)
        click_bp = butter(2, [c_lo, c_hi], "bandpass", fs=SR, output="sos")

    out = np.zeros((n, 2), dtype=np.float64)
    pressurized_until = -1.0
    pending_notes: list[tuple[float, float]] = []

    for row in ordered:
        pitch = int(row["pitch"])
        ch = int(row.get("channel", 0))
        vel = float(row["velocity"])
        start = round(row["time"] * SR)
        off = round(row["off"] * SR)
        if start >= n or off <= start:
            continue

        # Static maqam offset (cents) and persistent/continuous pitchwheel curve via maqam.py
        ch_bends = bends_by_ch.get(ch, bends_by_ch.get(0, [])) if bends_by_ch else []
        p_curve = pitch_curve_for_note(pitch, float(row["time"]), float(row["off"]), ch_bends, resolved_tuning)
        f_nom = a4_hz * (2.0 ** ((p_curve[0][1] - 69.0) / 12.0))
        oct_rel = (pitch - 60.0) / 12.0

        # Per-note base bellows pressure from velocity
        p_vel = velocity_to_pressure(vel, v)

        # Pitch-dependent release & attack time
        rel_s = float(v["release_s"]) * ((261.63 / max(f_nom, 40.0)) ** float(v.get("release_key_power", 0.25)))
        end = min(n, off + round(max(rel_s * 10.0, 0.12) * SR))

        # Same-key re-strike cuts prior instance cleanly (one physical pallet per key)
        later = [t_on for t_on in key_onsets[(ch, pitch)] if t_on > start]
        cut = min(later) if later else None
        was_cut = False
        if cut is not None and cut < end:
            end = max(cut, start + 1)
            was_cut = True
        length = end - start
        if length <= 0:
            continue

        rel_t = np.arange(length, dtype=np.float64) / SR
        p_seg = np.clip(p_vel * p_master[start:end], 0.0, 1.8)
        p_on = max(0.15, float(p_seg[min(length - 1, round(0.02 * SR))]))

        # Legato / rapid Cairo ornamentation re-pressurization: bellows is already pressurized
        # if an earlier note (started >15 ms ago) is still sounding or released within 85 ms.
        t_on_s = float(row["time"])
        still_pending: list[tuple[float, float]] = []
        for p_on_s, p_off_s in pending_notes:
            if p_on_s < t_on_s - 0.015:
                pressurized_until = max(pressurized_until, p_off_s)
            else:
                still_pending.append((p_on_s, p_off_s))
        pending_notes = still_pending
        is_legato = pressurized_until >= 0.0 and (t_on_s - pressurized_until) < 0.085
        if cc68_curve is not None and cc68_curve[min(start, n - 1)] >= 64.0:
            is_legato = True
        pending_notes.append((t_on_s, float(row["off"])))

        atk_mult_leg = (1.0 - legato_crisp) if is_legato else 1.0
        atk_base = (
            float(v["attack_s"])
            * ((261.63 / max(f_nom, 40.0)) ** float(v.get("attack_key_power", 0.40)))
            * ((P_REF / p_on) ** float(v.get("attack_pressure_power", 0.25)))
            * atk_mult_leg
        )

        # Sampled sounding MIDI pitch trajectory (maqam + persistent/continuous pitchwheel)
        sounding_midi = sample_pitch_curve(p_curve, rel_t, smooth_ms=4.0)

        # Aerodynamic pitch-pressure droop trajectory (cents)
        droop_scale = droop_base * ((261.63 / max(f_nom, 45.0)) ** droop_kp)
        droop_c = droop_scale * (p_seg - P_REF)

        # Chromatic keyboard stereo spread
        pan = stereo_width * max(-1.0, min(1.0, (pitch - 62.0) / 24.0))
        angle = (pan + 1.0) * (math.pi / 4.0)
        g_l, g_r = math.cos(angle), math.sin(angle)

        level_tilt = 10.0 ** (level_tilt_db * oct_rel / 20.0)
        note_sig = np.zeros(length, dtype=np.float64)

        for ri, rk in enumerate(v["ranks"]):
            rk_gain = float(rk["gain"])
            if rk_gain <= 0.0:
                continue
            rk_midi = pitch + float(rk["semitones"])
            det_c = musette_detune_cents(
                float(rk.get("detune_cents", 0.0)),
                float(rk.get("musette_taper", 0.35)),
                rk_midi,
            )
            rs = np.random.default_rng([seed, 5171, ri, int(round(rk_midi))])
            sc = float(rk.get("tuning_scatter_cents", v.get("tuning_scatter_cents", 0.0)))
            if sc > 0.0:
                det_c += float(rs.normal(0.0, sc))

            rk_pitch_traj = sounding_midi + float(rk["semitones"]) + (det_c + droop_c) / 100.0
            f_inst = a4_hz * np.power(2.0, (rk_pitch_traj - 69.0) / 12.0)
            if float(np.min(f_inst)) >= SR * 0.44:
                continue

            max_h = int(rk.get("max_harmonics", 40))
            n_h = max(1, min(max_h, int(SR * 0.445 / max(float(np.min(f_inst)), 20.0))))
            h_nums = np.arange(1, n_h + 1, dtype=np.float64)
            h_phases = rs.uniform(0.0, 2.0 * math.pi, n_h)
            if ripple_db > 0.0:
                h_rip = 10.0 ** (rs.normal(0.0, ripple_db * 0.5, n_h) / 20.0)
            else:
                h_rip = np.ones(n_h, dtype=np.float64)

            rk_cut = float(rk.get("cutoff_hz", 3000.0)) * (
                2.0 ** (float(rk.get("key_tilt", v.get("key_tilt", 0.0))) * oct_rel)
            )
            rk_y = _synth_rank_numba(
                f_inst,
                p_seg,
                h_nums,
                h_phases,
                h_rip,
                off - start,
                float(rk.get("stagger_s", 0.0)),
                atk_base * float(rk.get("attack_mult", 1.0)),
                harm_lag,
                rel_s,
                float(rk.get("rolloff", 1.0)),
                float(rk.get("pressure_rolloff", v.get("pressure_rolloff", 0.0))),
                float(rk.get("even_scale", 0.6)),
                float(rk.get("pressure_even", v.get("pressure_even", 0.0))),
                float(rk.get("h2_scale", 1.0)),
                float(rk.get("pressure_h2", v.get("pressure_h2", 0.0))),
                rk_cut,
                float(rk.get("pressure_cutoff", v.get("pressure_cutoff", 0.0))),
                amp_pow,
                float(SR),
            )
            note_sig += rk_gain * rk_y

        note_sig *= note_scale_base * level_tilt
        if was_cut:
            fade = min(length, round(0.005 * SR))
            note_sig[length - fade :] *= np.linspace(1.0, 0.0, fade)

        out[start:end, 0] += g_l * note_sig
        out[start:end, 1] += g_r * note_sig

        # Wooden/felt keybed & pallet click on NoteOn and softer pallet shut on NoteOff
        if click_gain > 0.0 and click_bp is not None:
            rn_c = np.random.default_rng([seed, 4421, pitch, start])
            vel_scale = 0.45 + 0.55 * (vel / 127.0)
            for when, amt in ((start, vel_scale), (off, 0.35 * vel_scale)):
                cnt = min(round(max(click_decay_s * 8.0, 0.018) * SR), n - when)
                if cnt <= 0:
                    continue
                tt = np.arange(cnt, dtype=np.float64) / SR
                burst = sosfilt(click_bp, rn_c.standard_normal(cnt))
                burst /= max(float(np.std(burst)), 1e-12)
                # Subtle low wooden pallet thump (~220 Hz) + felt tap
                thump = np.sin(2.0 * math.pi * 215.0 * tt) * np.exp(-tt / 0.0055)
                c_env = (1.0 - np.exp(-tt / 0.0007)) * np.exp(-tt / click_decay_s)
                cl = click_gain * amt * (0.65 * burst * c_env + 0.35 * thump)
                out[when : when + cnt, 0] += g_l * cl
                out[when : when + cnt, 1] += g_r * cl

    # Exact bilinear wooden reed-block, cassotto & grille formant radiator
    body_sos = build_body_sos(body, SR)
    out = sosfilt(body_sos, out, axis=0)

    # Subtle asymmetric reed-chamber airflow soft saturation (polyphonic glue)
    drive = float(body.get("chamber_drive", 0.0))
    if drive > 1e-6:
        asym = float(body.get("chamber_asym", 0.0))
        u = out * drive
        if abs(asym) > 1e-9:
            out = (np.tanh(u + asym) - math.tanh(asym)) / (1.0 - math.tanh(asym) ** 2) / drive
        else:
            out = np.tanh(u) / drive

    # Gated bellows air rush & reed-aperture turbulence (strictly 0 when all keys released)
    air_gain = float(mech.get("air_gain", 0.0))
    if air_gain > 0.0:
        gate = smooth((key_count > 0.0).astype(np.float64), 0.032)
        air_drive = gate * (np.power(np.maximum(p_master, 0.0), 0.9) + 0.25 * dp_env)
        rn_a = np.random.default_rng([seed, 7103])
        bp_a = butter(
            2,
            [float(mech.get("air_lo_hz", 350.0)), min(float(mech.get("air_hi_hz", 4200.0)), SR * 0.44)],
            "bandpass",
            fs=SR,
            output="sos",
        )
        # Subtle stereo decorrelation of bellows air
        shared_w = sosfilt(bp_a, rn_a.standard_normal(n))
        shared_w /= max(float(np.std(shared_w)), 1e-12)
        for ch_i in range(2):
            side_w = sosfilt(bp_a, rn_a.standard_normal(n))
            side_w /= max(float(np.std(side_w)), 1e-12)
            out[:, ch_i] += air_gain * air_drive * (0.80 * shared_w + 0.20 * side_w)

    # Compact passive stereo wooden-case & grill early reflections
    er_mix = float(body.get("er_mix", 0.14))
    if er_mix > 1e-6:
        out = _case_early_reflections(
            out,
            mix=er_mix,
            lp_hz=float(body.get("er_lp_hz", 2800.0)),
            size=float(body.get("er_size", 0.72)),
            sr=SR,
        )

    return finish(out, float(eng["output_gain"]))
