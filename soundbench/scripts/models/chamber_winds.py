"""Lip-reed brass and orchestral woodwinds: trumpet, French horn, trombone, clarinet and concert flute.

Each is a self-sustained oscillator coupled to a waveguide bore; the note that
sounds is whichever bore resonance the oscillator locks onto.

Brass: a one-mass outward-striking lip valve with Bernoulli flow drives an
equivalent cone (a full-period positive return, so the resonances fall on a
complete harmonic series of the pedal note the valves or slide set). The bell
reflects low frequencies and radiates high ones; the radiated sound is that
transmitted complement, so loud playing, which puts more energy into high
partials, is brighter. Pressure-dependent wave speed steepens loud waves.
Clarinet: a quasi-static beating reed with Bernoulli flow on a cylinder closed
at the reed (a half-period inverted return: odd resonances). Above the break a
register hole at a third (or a fifth) of the bore length shunts the lowest mode.
Flute: an air jet across an open embouchure, deflected by the acoustic flow and
delayed by its transit time, drives a pipe open at both ends; the player
overblows to the octave and twelfth by shortening the jet for the same fingering.
"""
from __future__ import annotations
import math
import numpy as np
from numba import njit
from scipy.signal import butter, sosfilt, sosfilt_zi, lfilter
from soundbench.scripts.models.mallorca_winds import _cc_lane, _read, bag_tremor, reed_formant
from soundbench.scripts.models.note_random import wind_noise
from soundbench.scripts.paths import preset_path, read_preset, data_path

INSTRUMENTS = ("trumpet", "french-horn", "trombone", "clarinet", "flute")
BRASS = ("trumpet", "french-horn", "trombone")
COMMON = {"sample_rate", "seed", "output_gain", "compass", "pressure", "pressure_slope", "attack_s",
          "release_s", "slur_s", "tail_seconds", "vibrato_cents", "vibrato_hz", "tremor_cents",
          "noise", "breath_noise", "lowpass_hz", "formant_hz", "formant_db", "tuning_cents"}
BRASS_KEYS = COMMON | {"lip_ratio", "lip_q", "zeta", "bell_hz", "bell_q", "bell_gain", "steepening",
                       "valve_s", "tongue", "mute"}
KEYS = {
    **{name: BRASS_KEYS for name in BRASS},
    "clarinet": COMMON | {"zeta", "loss_hz", "loss_gain", "register_hz", "register_loss", "radiation"},
    "flute": COMMON | {"jet_ratio", "jet_gain", "jet_offset", "jet_lowpass", "loss_hz", "loss_gain", "jet_noise"},
}
OPTIONAL_KEYS = {
    **{name: {"lip_rest", "bore_lp_pole", "bell_highpass", "radiation_hz", "resonance", "gesture"} for name in BRASS},
    "clarinet": {"gesture", "resonance", "even_loss_hz", "embouchure", "radiation_hz"},
    "flute": {"gesture"},
}


WIND_GESTURE_BOUNDS = {
    "tongue_overshoot": (0.0, 1.0),
    "tongue_tau_s": (0.002, 0.2),
    "attack_curve": (0.2, 5.0),
    "swell_depth": (-0.6, 0.8),
    "swell_peak": (0.05, 0.95),
    "slur_dip": (0.0, 0.8),
    "vibrato_delay_s": (0.0, 2.0),
    "vibrato_ramp_s": (0.01, 2.0),
    "vibrato_cents": (0.0, 50.0),
    "vibrato_hz": (2.0, 10.0),
    "vibrato_breath": (0.0, 0.4),
    "release_sag_cents": (0.0, 50.0),
}


def _finite(v):
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)


def load_config(instrument, path=None):
    c = read_preset(path or preset_path(instrument))
    required = KEYS[instrument]
    allowed = required | OPTIONAL_KEYS[instrument]
    if not (required <= set(c) <= allowed):
        raise ValueError(f"{instrument} preset keys must include {sorted(required)} (optional: {sorted(OPTIONAL_KEYS[instrument])}); "
                         f"missing {sorted(required - set(c))}, extra {sorted(set(c) - allowed)}")
    if c["sample_rate"] != 48000:
        raise ValueError(f"{instrument} renders at 48 kHz")
    if len(c["tuning_cents"]) != len(range(c["compass"][0], c["compass"][1]+1)):
        raise ValueError("tuning_cents needs one entry per note of the compass")
    if "bell_highpass" in c and type(c["bell_highpass"]) is not bool:
        raise ValueError("bell_highpass must be a boolean")
    if "lip_rest" in c:
        v = c["lip_rest"]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0.0 <= v <= 1.0:
            raise ValueError("lip_rest must be a finite number in [0, 1]")
    if "bore_lp_pole" in c:
        v = c["bore_lp_pole"]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0.0 <= v < 0.99:
            raise ValueError("bore_lp_pole must be a finite number in [0, 0.99)")
    if "even_loss_hz" in c and not (_finite(c["even_loss_hz"]) and 300.0 <= c["even_loss_hz"] <= 24000.0):
        raise ValueError("even_loss_hz must be a finite number in [300, 24000]")
    if "embouchure" in c and not (_finite(c["embouchure"]) and 0.0 <= c["embouchure"] <= 8.0):
        raise ValueError("embouchure must be a finite number in [0, 8]")
    if "radiation_hz" in c and not (_finite(c["radiation_hz"]) and 5.0 <= c["radiation_hz"] <= 5000.0):
        raise ValueError("radiation_hz must be a finite number in [5, 5000]")
    if "resonance" in c:
        v = c["resonance"]
        if not (isinstance(v, list) and len(v) == 3 and all(map(_finite, v)) and 50 <= v[0] <= 12000
                and abs(v[1]) <= 24 and 0.2 <= v[2] <= 10):
            raise ValueError("resonance must be [hz, db, q]")
    if "gesture" in c:
        g = c["gesture"]
        if not isinstance(g, dict):
            raise ValueError("gesture must be a table")
        extra = set(g) - set(WIND_GESTURE_BOUNDS)
        if extra:
            raise ValueError(f"unknown wind gesture keys: {sorted(extra)}")
        for k, v in g.items():
            lo, hi = WIND_GESTURE_BOUNDS[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
                raise ValueError(f"gesture.{k} must be a finite number in [{lo}, {hi}]")
    return c


# --- Fingerings -----------------------------------------------------------

# Each side of a brass instrument: (pedal, partials, lowest pitch played on it). The
# pedal is the (unplayed) first resonance with valves open or slide in; the seventh
# partial is flat and avoided. Valves or slide lower the pedal by up to six semitones.
BRASS_SIDES = {
    "trumpet": ((46, (2, 3, 4, 5, 6, 8, 9, 10), 0),),
    # A double horn: the B-flat side from F3 up, the longer F side below it.
    "french-horn": ((34, (2, 3, 4, 5, 6, 8, 9, 10, 12), 53), (29, (2, 3, 4, 5, 6, 8, 9, 10), 0)),
    "trombone": ((34, (2, 3, 4, 5, 6, 8, 9, 10), 0),),
}


def fingering(instrument, pitch):
    """(mode, bore pitch): the resonance that sounds and the pitch whose period is the bore.

    The bore pitch is the note whose first resonance the fingering would sound.
    Brass: the valves or slide lower the pedal by 0–6 semitones and the lips
    choose the partial: the lowest one that reaches the note.
    Clarinet: chalumeau and throat on the first mode; clarion on the third, with
    the register hole, a twelfth above its chalumeau fingering.
    Flute: first octave on the first mode; second octave overblown from the first
    octave's fingerings; third octave on the third and fourth modes.
    """
    if instrument in BRASS:
        for pedal, partials, lowest in BRASS_SIDES[instrument]:
            if pitch < lowest:
                continue
            for k in partials:
                if 0 <= round(pedal + 12*math.log2(k)) - pitch <= 6:
                    return k, pitch - 12*math.log2(k)
        raise ValueError(f"{instrument} has no fingering for MIDI {pitch}")
    if instrument == "clarinet":
        k = 1 if pitch <= 68 else 3
    else:
        k = 1 if pitch <= 73 else 2 if pitch <= 85 else 3
    return k, pitch - 12*math.log2(k)


def frequency(pitch, c):
    low = c["compass"][0]
    return 440 * 2 ** ((pitch - 69 + c["tuning_cents"][pitch-low]/100) / 12)


# --- Score to control lanes ----------------------------------------------

def plan(rows, seconds, c, instrument, controls=(), track_id=0, bends=()):
    """Sample-rate lanes from notes {time, off, pitch, velocity}, controls and pitch bends.

    Monophonic: each onset owns the instrument until the next one. A note that
    begins before the previous one ends, or while CC68 is held at 64 or more and
    within `slur_s` of the previous release, is slurred: breath continues and
    only the fingering (and lips or jet) move. Otherwise it is tongued.
    CC2 breath pressure (96 nominal), CC1 vibrato depth, CC11 radiated level.
    `bends` is a sequence of `{time, cents}` pitch-wheel events.
    """
    sr = c["sample_rate"]
    n = round(seconds * sr)
    if n <= 0:
        raise ValueError(f"{instrument} render duration must be positive")
    rows = sorted(rows, key=lambda r: r["time"])
    low, high = c["compass"]
    for r in rows:
        if not (0 <= r["time"] < r["off"] <= seconds and low <= r["pitch"] <= high and 1 <= r["velocity"] <= 127):
            raise ValueError(f"invalid {instrument} note {r}; compass is MIDI {low}..{high}")
    if any(a["time"] == b["time"] for a, b in zip(rows, rows[1:])):
        raise ValueError(f"the {instrument} is monophonic; simultaneous notes are not allowed")
    note_hz = np.full(n, frequency(rows[0]["pitch"] if rows else low, c))
    bore_hz = np.full(n, note_hz[0] / fingering(instrument, rows[0]["pitch"] if rows else low)[0])
    mode = np.ones(n)
    breath = np.zeros(n)
    tongue = np.zeros(n)
    slur = _cc_lane(controls, 68, n, sr, 0)
    gesture = c.get("gesture") or {}
    has_gesture = bool(gesture)
    g_overshoot = float(gesture.get("tongue_overshoot", 0.0))
    g_tau = max(float(gesture.get("tongue_tau_s", 0.02)), 1e-3)
    g_atk_curve = float(gesture.get("attack_curve", 1.0))
    g_swell = float(gesture.get("swell_depth", 0.0))
    g_peak = float(np.clip(gesture.get("swell_peak", 0.5), 0.05, 0.95))
    g_slur_dip = float(gesture.get("slur_dip", 0.0))
    g_vib_delay = float(gesture.get("vibrato_delay_s", 0.25))
    g_vib_ramp = max(float(gesture.get("vibrato_ramp_s", 0.25)), 0.02)
    g_vib_cents = float(gesture.get("vibrato_cents", 0.0))
    g_vib_hz = float(gesture.get("vibrato_hz", c["vibrato_hz"]))
    g_vib_breath = float(gesture.get("vibrato_breath", 0.0))
    g_rel_sag = float(gesture.get("release_sag_cents", 0.0))
    gesture_cents = np.zeros(n)
    for k, r in enumerate(rows):
        a, b = round(r["time"]*sr), round(r["off"]*sr)
        nxt = round(rows[k+1]["time"]*sr) if k+1 < len(rows) else n
        f = frequency(r["pitch"], c)
        m, _ = fingering(instrument, r["pitch"])
        note_hz[a:nxt], bore_hz[a:nxt], mode[a:nxt] = f, f/m, m
        # Velocity is geometric in breath pressure, so pp sits just above threshold.
        level = c["pressure"][0] * (c["pressure"][1]/c["pressure"][0]) ** (r["velocity"]/127)
        level *= (f/440) ** c["pressure_slope"]
        prev = rows[k-1] if k else None
        nxt_row = rows[k+1] if k+1 < len(rows) else None
        legato = prev is not None and (prev["off"] > r["time"] or (slur[a] >= 64 and r["time"]-prev["off"] <= c["slur_s"]))
        slur_out = nxt_row is not None and (r["off"] > nxt_row["time"] or (slur[nxt] >= 64 and nxt_row["time"]-r["off"] <= c["slur_s"]))
        end = min(n, nxt) if slur_out else min(n, nxt, b + round(c["release_s"]*sr))
        age = np.arange(end-a) / sr
        if legato:
            # Breath glides to the new note's level; the oscillator keeps running.
            start = breath[a-1] if a else 0.0
            env = level + (start-level)*np.exp(-age/c["slur_s"])
            if has_gesture and g_slur_dip > 0.0:
                env = env * (1.0 - g_slur_dip * np.exp(-((age / 0.02) ** 2)))
        else:
            atk = 1-np.exp(-age/c["attack_s"])
            if has_gesture:
                atk = np.power(np.maximum(atk, 0.0), g_atk_curve) * (1.0 + g_overshoot * np.exp(-age / g_tau))
            env = level * atk
            tongue[a:end] = np.exp(-age/.01)
        if has_gesture:
            dur = max(r["off"] - r["time"], 1e-3)
            u = np.clip(age / dur, 0.0, 1.0)
            u_warp = np.where(u <= g_peak, 0.5 * u / g_peak, 0.5 + 0.5 * (u - g_peak) / (1.0 - g_peak))
            dur_gate = float(np.clip((dur - 0.15) / 0.35, 0.0, 1.0))
            if g_swell != 0.0 and dur_gate > 0.0:
                env = env * (1.0 + dur_gate * g_swell * (np.sin(np.pi * u_warp) - 0.5))
            in_rel = (np.arange(a, end) >= b).astype(float) if not slur_out else np.zeros(end - a)
            if g_vib_cents > 0.0 or g_vib_breath > 0.0:
                v_env = np.clip((age - g_vib_delay) / g_vib_ramp, 0.0, 1.0) * (1.0 - in_rel)
                v_wave = v_env * np.sin(2.0 * np.pi * g_vib_hz * np.maximum(0.0, age - g_vib_delay))
                gesture_cents[a:end] += g_vib_cents * v_wave
                if g_vib_breath != 0.0:
                    env = env * (1.0 + g_vib_breath * v_wave)
            if g_rel_sag > 0.0 and not slur_out:
                fall_g = np.maximum(0.0, (np.arange(a, end) - b) / sr)
                gesture_cents[a:end] -= g_rel_sag * in_rel * np.clip(fall_g / max(c["release_s"], 1e-3), 0.0, 1.0)
        if not slur_out:
            fall = np.maximum(0, (np.arange(a, end)-b)/sr)
            env *= np.where(fall > 0, np.exp(-fall/(c["release_s"]/4)), 1)
        breath[a:end] = env
    pressure = _cc_lane(controls, 2, n, sr, 96) / 96
    vib = _cc_lane(controls, 1, n, sr, 0) / 127
    t = np.arange(n) / sr
    bend_cents = np.zeros(n)
    if bends:
        for e in sorted(bends, key=lambda e: e["time"]):
            bend_cents[max(0, min(n, round(e["time"]*sr))):] = float(e["cents"])
        bend_cents = glide(bend_cents, .003, sr)
    vib_cents = c["vibrato_cents"] * vib * np.sin(2*np.pi*c["vibrato_hz"]*t) + bend_cents + gesture_cents
    cents = vib_cents + c["tremor_cents"] * bag_tremor(n, sr, c["seed"], track_id) if c["tremor_cents"] else vib_cents
    # Pressure smoothing: breath cannot step, though the tongue's release nearly does.
    alpha = 1-math.exp(-1/(.001*sr))
    breath = lfilter([alpha], [1, alpha-1], breath*pressure)
    level = _cc_lane(controls, 11, n, sr, 127) / 127
    if any(e["control"] == 11 for e in controls):
        sos = butter(1, 12, fs=sr, output="sos")
        level, _ = sosfilt(sos, level, zi=sosfilt_zi(sos)*level[0])
    return dict(note_hz=note_hz, bore_hz=bore_hz, mode=mode, breath=breath, tongue=tongue,
                cents=cents, vib_cents=vib_cents, bend_cents=bend_cents, level=level)


def glide(lane, seconds, sr):
    """One-pole glide of a control lane (fingers, valves, lips move in milliseconds)."""
    alpha = 1-math.exp(-1/(seconds*sr))
    return lfilter([alpha], [1, alpha-1], lane, zi=[lane[0]*(1-alpha)])[0]


def across_break(segments, breaks, sr, seconds=.0015):
    """The bore segments (rows) each register change leaves behind, and their fading share of the sound."""
    n = segments.shape[1]
    left, leaving = segments.copy(), np.zeros(n)
    fade = .5+.5*np.cos(np.pi*np.arange(round(seconds*sr))/round(seconds*sr))
    for at in breaks:
        end = min(at+len(fade), n)
        left[:, at:end], leaving[at:end] = segments[:, at-1:at], fade[:end-at]
    return left, leaving


def biquad_lowpass(hz, q, sr):
    w = 2*np.pi*hz/sr
    alpha = np.sin(w)/(2*q)
    b = np.array([(1-np.cos(w))/2, 1-np.cos(w), (1-np.cos(w))/2])
    a = np.array([1+alpha, -2*np.cos(w), 1-alpha])
    return b/a[0], a/a[0]


def bell(c, sr):
    """The bell's reflection: a low-pass whose gain never exceeds one, so the bell is passive."""
    b, a = biquad_lowpass(c["bell_hz"], c["bell_q"], sr)
    peak = np.abs(np.polyval(b[::-1], np.exp(-1j*np.linspace(0, np.pi, 4096))) /
                  np.polyval(a[::-1], np.exp(-1j*np.linspace(0, np.pi, 4096)))).max()
    return b/peak, a


def even_loss(corner_hz, sr, reach=14):
    """Symmetric low-pass kernel, a two-sided exponential of the given corner."""
    if not corner_hz:
        return np.ones(1)
    n = np.arange(-reach, reach+1)
    k = np.exp(-2*np.pi*corner_hz/sr*np.abs(n))*np.cos(np.pi*n/(2*reach+2))**2
    return k/k.sum()


def phase_delay(b, a, hz, sr):
    """Phase delay in samples of a digital filter at the given frequencies."""
    hz = np.asarray(hz, dtype=float)
    scalar = hz.ndim == 0
    if not scalar and hz.size > 0 and hz.min() == hz.max():
        val = phase_delay(b, a, float(hz.flat[0]), sr)
        return np.full_like(hz, val)
    w = 2*np.pi*hz/sr
    z = np.exp(-1j*w)
    num = np.zeros_like(z)
    for coeff in b[::-1]:
        num = num*z + coeff
    den = np.zeros_like(z)
    for coeff in a[::-1]:
        den = den*z + coeff
    return -np.angle(num / den) / w


# --- Kernels --------------------------------------------------------------

@njit(cache=True, inline="always")
def _read_pow2(buf, pos, delay, mask):
    x = pos - delay
    i = int(math.floor(x))
    f = x - i
    return buf[i & mask] * (1.0 - f) + buf[(i + 1) & mask] * f


@njit(cache=True)
def _brass(delay, lip_hz, mouth, seed, sr, lip_q, zeta, bb, ba, wall, steep, lip_rest=0.0, bore_lp_pole=0.0):
    """Lip valve and equivalent-cone bore. Returns the bell's radiated (transmitted) wave.

    The bell reflects low frequencies and radiates what it does not reflect,
    so the radiated sound vanishes towards DC as a real bell's does; the bore's
    walls keep `wall` of the reflected wave per round trip (with optional
    one-pole viscothermal damping `bore_lp_pole`), and that loss is heat.
    `lip_rest` sets the equilibrium resting aperture of the lip valve.
    `seed` is an extra force on the lips, as a fraction of mouth pressure.
    """
    bore = np.zeros(8192)
    out = np.zeros(len(delay))
    x = v = P = 0.0
    xa1 = xa2 = ya1 = ya2 = 0.0
    prev = dcx = dcy = wlp = 0.0
    one_minus_lp = 1.0 - bore_lp_pole
    bb0, bb1, bb2 = bb[0], bb[1], bb[2]
    ba1, ba2 = ba[1], ba[2]
    two_pi_inv_sr = 2.0 * math.pi / sr
    inv_q = 1.0 / lip_q
    for i in range(len(delay)):
        pos = i & 8191
        # Loud waves steepen on their way down the bore: high pressure travels
        # faster, so the wave arrives earlier by `steep` samples per unit pressure.
        shift = steep * prev
        if shift > 4.0:
            shift = 4.0
        elif shift < -4.0:
            shift = -4.0
        a = _read_pow2(bore, pos, delay[i] - shift, 8191)
        prev = a
        r = bb0*a + bb1*xa1 + bb2*xa2 - ba1*ya1 - ba2*ya2
        xa2, xa1, ya2, ya1 = xa1, a, ya1, r
        out[i] = a - r
        r *= wall
        wlp = one_minus_lp*r + bore_lp_pole*wlp
        # The open bore carries no static pressure back to the lips (unity-gain DC block).
        dcy = .99925*(wlp - dcx) + .9985*dcy
        dcx = wlp
        incoming = dcy
        # Lips: a damped mass pushed open by mouth pressure, closed by the mouthpiece's.
        w = two_pi_inv_sr * lip_hz[i]
        v += w*w*(mouth[i]*(1.0+seed[i])-P-x) - w*inv_q*v
        x += v
        h_open = x + lip_rest
        cflow = zeta * 0.5 * (h_open + math.sqrt(h_open*h_open + 0.0009))
        q = mouth[i] - 2.0*incoming
        s = 0.5*(-cflow+math.sqrt(cflow*cflow+4.0*abs(q)))
        flow = cflow*s if q >= 0.0 else -cflow*s
        P = 2.0*incoming + flow
        bore[pos] = incoming + flow
    return out


@njit(cache=True, inline="always")
def _reed_flow(zeta, dp):
    return zeta*(1.0-dp if dp < 1.0 else 0.0)*math.sqrt(abs(dp))*(1.0 if dp >= 0.0 else -1.0)


@njit(cache=True)
def _clarinet(upper, lower, left_upper, left_lower, leaving, hole_hz, hole_loss, mouth, noise, sr, zeta, loss_b, loss_a, even_loss):
    """Beating reed on a cylinder in two segments joined at the register hole.

    `upper` and `lower` are one-way delays (samples) of the segments above and
    below the hole; a closed hole (hole_hz 0) joins them transparently. An open
    hole is a shunt of inertance and resistance: the junction pressure is the
    sum of incoming waves through a shelf that passes high frequencies and keeps
    `hole_loss` of the low ones, so the lowest mode is shifted and damped while
    the mode with its pressure node at the hole is untouched. The open end
    reflects through `even_loss` and `loss` with inversion; what it transmits
    radiates. `even_loss` is a symmetric kernel, so it delays all frequencies
    alike and leaves the bore's resonances in line, as a maker's bore profile
    does: only then do the even harmonics of the low register stay weak.
    While fingers move across the break the bore is two bores at once: a share
    `leaving` of every wave still travels the last fingering's segments,
    `left_upper` and `left_lower`.
    """
    n_even = len(even_loss)
    middle = n_even // 2
    ends = np.zeros(4096)
    up_out, up_back = np.zeros(4096), np.zeros(4096)   # reed->hole, hole->reed
    lo_out, lo_back = np.zeros(4096), np.zeros(4096)   # hole->end, end->hole
    out = np.zeros(len(mouth))
    lx1 = ly1 = hx = hy = 0.0
    lb0, lb1, la1 = loss_b[0], loss_b[1], loss_a[1]
    two_pi_inv_sr = 2.0 * math.pi / sr
    prev_hhz = -1.0
    zp = 1.0
    zz = 1.0
    h_gain = 1.0
    for i in range(len(mouth)):
        pos = i & 4095
        # Open end.
        w = leaving[i]
        if w == 0.0:
            ends[pos] = _read_pow2(lo_out, pos, lower[i], 4095)
        else:
            ends[pos] = (1.0 - w)*_read_pow2(lo_out, pos, lower[i], 4095) + w*_read_pow2(lo_out, pos, left_lower[i], 4095)
        arriving = 0.0
        for k in range(n_even):
            arriving += even_loss[k]*ends[(pos-k) & 4095]
        r = lb0*arriving + lb1*lx1 - la1*ly1
        lx1, ly1 = arriving, r
        lo_back[pos] = -r
        out[i] = ends[(pos-middle) & 4095] - r
        # Register hole: junction pressure is the high-passed sum of incoming waves.
        if w == 0.0:
            a1 = _read_pow2(up_out, pos, upper[i], 4095)
            a2 = _read_pow2(lo_back, pos, lower[i], 4095)
        else:
            a1 = (1.0 - w)*_read_pow2(up_out, pos, upper[i], 4095) + w*_read_pow2(up_out, pos, left_upper[i], 4095)
            a2 = (1.0 - w)*_read_pow2(lo_back, pos, lower[i], 4095) + w*_read_pow2(lo_back, pos, left_lower[i], 4095)
        hhz = hole_hz[i]
        if hhz != prev_hhz:
            prev_hhz = hhz
            zp = math.exp(-two_pi_inv_sr * hhz)
            zz = math.exp(-two_pi_inv_sr * hhz * hole_loss)
            h_gain = (1.0 + zp) / (1.0 + zz)
        a_sum = a1 + a2
        hy = h_gain*(a_sum - zz*hx) + zp*hy
        hx = a_sum
        pj = hy if hhz > 0.0 else a_sum
        lo_out[pos] = pj - a2
        up_back[pos] = pj - a1
        # Reed: solve dp + flow(dp) = gamma - 2*incoming by bisection.
        if w == 0.0:
            incoming = _read_pow2(up_back, pos, upper[i], 4095)
        else:
            incoming = (1.0 - w)*_read_pow2(up_back, pos, upper[i], 4095) + w*_read_pow2(up_back, pos, left_upper[i], 4095)
        gamma = mouth[i]*(1.0+noise[i])
        target = gamma - 2.0*incoming
        lo, hi = -4.0, 4.0
        for _ in range(22):
            dp = 0.5*(lo+hi)
            if dp + _reed_flow(zeta, dp) > target:
                hi = dp
            else:
                lo = dp
        dp = 0.5*(lo+hi)
        up_out[pos] = gamma - dp - incoming
    return out


@njit(cache=True)
def _flute(delay, jet_delay, jet_smooth, breath, noise, sr, jet_gain, offset, loss_b, loss_a):
    """Jet-driven pipe open at both ends.

    The wave returning to the embouchure sets the acoustic flow there, which
    deflects the jet; after its transit time (about half a period of the note
    it speaks) the jet's split at the edge injects flow into the pipe, in
    opposition (tanh profile, offset from the edge). Deflection per unit
    acoustic flow falls as the jet speeds up, the injected flow rises with it.
    The jet cannot follow fast disturbances: its deflection is low-passed
    (`jet_smooth`, a per-sample one-pole coefficient).
    """
    bore = np.zeros(8192)
    jet = np.zeros(8192)
    out = np.zeros(len(delay))
    lx1 = ly1 = dcx = dcy = deflect = 0.0
    bias = math.tanh(offset)
    lb0, lb1, la1 = loss_b[0], loss_b[1], loss_a[1]
    prev_u = -1.0
    jg_inv_sqrt_u = 0.0
    for i in range(len(delay)):
        pos = i & 8191
        arriving = _read_pow2(bore, pos, delay[i], 8191)
        r = lb0*arriving + lb1*lx1 - la1*ly1
        lx1, ly1 = arriving, r
        out[i] = arriving - r
        dcy = r - dcx + 0.995*dcy
        dcx = r
        incoming = dcy
        u = breath[i]
        if u < 1e-6:
            u = 1e-6
        if u != prev_u:
            prev_u = u
            jg_inv_sqrt_u = jet_gain / math.sqrt(u)
        deflect += jet_smooth[i]*(jg_inv_sqrt_u*incoming + noise[i] - deflect)
        jet[pos] = deflect
        eta = _read_pow2(jet, pos, jet_delay[i], 8191)
        bore[pos] = incoming - u*(math.tanh(eta+offset)-bias)
    return out


# --- Render ---------------------------------------------------------------

def render(rows, seconds, c, instrument, controls=(), track_id=0, bends=()):
    """Finite mono audio for one monophonic part."""
    sr = c["sample_rate"]
    p = plan(rows, seconds, c, instrument, controls, track_id, bends)
    n = len(p["breath"])
    bend = 2 ** (p["cents"]/1200)
    noise = wind_noise(rows, n, sr, c["seed"], track_id, 0)
    # Mouth pressure turbulence is low-frequency; normalize one-pole lowpass to unit RMS.
    t_alpha = 1 - math.exp(-2*math.pi*500/sr)
    mouth_noise = lfilter([t_alpha], [1, t_alpha-1], noise) / math.sqrt(t_alpha / (2 - t_alpha))
    if instrument in BRASS:
        bb, ba = bell(c, sr)
        vib_only = 2 ** ((p["vib_cents"] - p["bend_cents"])/1200)
        wheel_bend = 2 ** (p["bend_cents"]/1200)
        bore_hz = glide(p["bore_hz"], c["valve_s"], sr) * (vib_only ** 0.6) * wheel_bend
        note_hz = glide(p["note_hz"], c["slur_s"]/3, sr)
        lip_rest = float(c.get("lip_rest", 0.0))
        bore_lp = float(c.get("bore_lp_pole", 0.0))
        pd_wall = phase_delay([1.0 - bore_lp], [1.0, -bore_lp], note_hz, sr) if bore_lp > 1e-6 else 0.0
        # Tune the loop so that the chosen resonance sits on the note.
        delay = sr/bore_hz - phase_delay(bb, ba, note_hz, sr) - phase_delay([1, -1], [1, -.9985], note_hz, sr) - pd_wall
        mouth = p["breath"]*(1+c["noise"]*mouth_noise)
        # The player pitches the note before tonguing it: the release sets the
        # lips moving at that pitch, and the bore takes over within a few periods.
        seed = c["tongue"]*p["tongue"]*np.sin(2*np.pi*np.cumsum(note_hz)/sr)
        audio = _brass(delay, note_hz*c["lip_ratio"]*bend, mouth, seed, sr, c["lip_q"], c["zeta"], bb, ba,
                       c["bell_gain"], c["steepening"], lip_rest, bore_lp)
        # The bell transmission `a - r` is already a 2nd-order high-pass; presets with
        # `bell_highpass = false` only block DC at 25 Hz instead of stacking a second bell HP.
        hp_hz = c["bell_hz"] if c.get("bell_highpass", True) else 25.0
        audio = sosfilt(butter(1, hp_hz, btype="highpass", fs=sr, output="sos"), audio)
        # A bell this size is a poor radiator of wavelengths much longer than itself.
        if "radiation_hz" in c:
            audio = sosfilt(butter(2, c["radiation_hz"], btype="highpass", fs=sr, output="sos"), audio)
    elif instrument == "clarinet":
        g = math.exp(-2*np.pi*c["loss_hz"]/sr)
        lb, la = np.array([c["loss_gain"]*(1-g), 0.0]), np.array([1.0, -g])
        mode = p["mode"]
        # Fingers glide within a register. Across the break they all move at once, and the
        # bore changes from one length to the other without sounding those between.
        breaks = np.flatnonzero(np.diff(mode))+1
        note_hz, bore_hz = (np.concatenate([glide(part, .004, sr) for part in np.split(p[lane]*bend, breaks)])
                            for lane in ("note_hz", "bore_hz"))
        # Closed at the reed, open at the bell: the mode-th odd resonance on the note.
        even = even_loss(c.get("even_loss_hz"), sr)
        one_way = sr/(4*bore_hz) - phase_delay(lb, la, note_hz, sr)/2 - len(even)//2/2
        # Open, the register hole sits at the sounding mode's pressure node nearest the reed.
        # Closed, its place makes no difference, so it stays near there for the next slur.
        upper = np.where(mode > 1, sr/(4*note_hz), np.minimum(.95*one_way, sr/1846))
        (left_upper, left_lower), leaving = across_break(np.array([upper, one_way-upper]), breaks, sr)
        hole = np.where(mode > 1, c["register_hz"], 0.0)
        audio = _clarinet(upper, one_way-upper, left_upper, left_lower, leaving, hole, c["register_loss"], p["breath"], c["noise"]*mouth_noise, sr, c["zeta"], lb, la, even)
        # Open holes radiate the reed's upper partials beyond the lattice cutoff.
        hp = sosfilt(butter(1, c["loss_hz"], btype="highpass", fs=sr, output="sos"), audio)
        audio = audio + c["radiation"]*hp
        # Small holes radiate long wavelengths poorly, so the bore keeps most of its fundamental.
        if "radiation_hz" in c:
            audio = sosfilt(butter(1, c["radiation_hz"], btype="highpass", fs=sr, output="sos"), audio)
        # The reed model works in units of the pressure that closes the reed. A player who
        # blows harder also grips harder, which raises that pressure and the level with it.
        audio = audio*(np.maximum(p["breath"], 0)/c["pressure"][1])**c.get("embouchure", 0.0)
        # Far-field radiated pressure carries no DC offset from the static reed flow.
        audio = sosfilt(butter(1, 20, btype="highpass", fs=sr, output="sos"), audio)
    else:
        g = math.exp(-2*np.pi*c["loss_hz"]/sr)
        lb, la = np.array([c["loss_gain"]*(1-g), 0.0]), np.array([1.0, -g])
        note_hz = glide(p["note_hz"]*bend, .004, sr)
        bore_hz = glide(p["bore_hz"]*bend, .004, sr)
        # Two open ends: two inversions, a full-period positive return.
        delay = sr/bore_hz - phase_delay(lb, la, note_hz, sr) - phase_delay([1, -1], [1, -.995], note_hz, sr)
        # Vibrato is breath: pressure swings with the vibrato/tremor pitch modulation, not MIDI pitchwheel.
        vib_mod = np.maximum(0.05, 1.0 + (p["cents"] - p["bend_cents"]) / 300.0)
        speed = np.sqrt(p["breath"] * vib_mod)
        jet_delay = c["jet_ratio"]*sr/note_hz
        jet_noise = c["jet_noise"]*wind_noise(rows, n, sr, c["seed"], track_id, 1, normal=True)
        jet_smooth = 1-np.exp(-2*np.pi*c["jet_lowpass"]*note_hz/sr)
        audio = _flute(delay, jet_delay, jet_smooth, speed, jet_noise, sr, c["jet_gain"], c["jet_offset"], lb, la)
        # Far-field radiated pressure carries no DC offset from the asymmetric jet profile.
        audio = sosfilt(butter(1, 20, btype="highpass", fs=sr, output="sos"), audio)
    # The bell's own resonance, the player's hand in a horn's bell, or a reed's body.
    if "resonance" in c:
        hz, db, q = c["resonance"]
        audio = lfilter(*reed_formant(hz, db, sr, q), audio)
    if instrument in BRASS:
        # A mute in the bell is a resonator: its transmission has peaks and troughs.
        for hz, db, q in c["mute"]:
            audio = lfilter(*reed_formant(hz, db, sr, q), audio)
    if c["formant_db"]:
        audio = lfilter(*reed_formant(c["formant_hz"], c["formant_db"], sr), audio)
    # Breath that escapes past the lips, reed or embouchure without sounding.
    air = sosfilt(butter(2, [1500, 12000], btype="bandpass", fs=sr, output="sos"),
                  wind_noise(rows, n, sr, c["seed"], track_id, 8171, normal=True))
    audio = audio + c["breath_noise"]*air*np.sqrt(p["breath"])*(1+3*p["tongue"])
    audio = sosfilt(butter(3, c["lowpass_hz"], fs=sr, output="sos"), audio)
    audio = audio * c["output_gain"] * p["level"]
    if not np.isfinite(audio).all():
        raise ValueError(f"unstable {instrument} render")
    return audio
