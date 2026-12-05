"""Lip-reed brass and orchestral woodwinds: a trumpet, a clarinet and a concert flute.

Each is a self-sustained oscillator coupled to a waveguide bore; the note that
sounds is whichever bore resonance the oscillator locks onto.

Trumpet: a one-mass outward-striking lip valve with Bernoulli flow drives an
equivalent cone (a full-period positive return, so the resonances fall on a
complete harmonic series of the valve combination's pedal note). The bell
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

INSTRUMENTS = ("trumpet", "clarinet", "flute")
COMMON = {"sample_rate", "seed", "output_gain", "compass", "pressure", "pressure_slope", "attack_s",
          "release_s", "slur_s", "tail_seconds", "vibrato_cents", "vibrato_hz", "tremor_cents",
          "noise", "breath_noise", "lowpass_hz", "formant_hz", "formant_db", "tuning_cents"}
KEYS = {
    "trumpet": COMMON | {"lip_ratio", "lip_q", "zeta", "bell_hz", "bell_q", "bell_gain", "steepening",
                         "valve_s", "tongue", "mute"},
    "clarinet": COMMON | {"zeta", "loss_hz", "loss_gain", "register_hz", "register_loss", "radiation"},
    "flute": COMMON | {"jet_ratio", "jet_gain", "jet_offset", "jet_lowpass", "loss_hz", "loss_gain", "jet_noise"},
}


def load_config(instrument, path=None):
    c = read_preset(path or preset_path(instrument))
    if set(c) != KEYS[instrument]:
        raise ValueError(f"{instrument} preset keys must be {sorted(KEYS[instrument])}; "
                         f"missing {sorted(KEYS[instrument]-set(c))}, extra {sorted(set(c)-KEYS[instrument])}")
    if c["sample_rate"] != 48000:
        raise ValueError(f"{instrument} renders at 48 kHz")
    if len(c["tuning_cents"]) != len(range(c["compass"][0], c["compass"][1]+1)):
        raise ValueError("tuning_cents needs one entry per note of the compass")
    return c


# --- Fingerings -----------------------------------------------------------

TRUMPET_PEDAL = 46  # B-flat 2: the open trumpet's (unplayed) first resonance
TRUMPET_PARTIALS = (2, 3, 4, 5, 6, 8, 9, 10)  # the seventh is flat and avoided


def fingering(instrument, pitch):
    """(mode, bore pitch): the resonance that sounds and the pitch whose period is the bore.

    The bore pitch is the note whose first resonance the fingering would sound.
    Trumpet: the valve combination lowers the pedal by 0–6 semitones and the lips
    choose the partial; of the possible fingerings, the one with fewest valves.
    Clarinet: chalumeau and throat on the first mode; clarion on the third, with
    the register hole, a twelfth above its chalumeau fingering.
    Flute: first octave on the first mode; second octave overblown from the first
    octave's fingerings; third octave on the third and fourth modes.
    """
    if instrument == "trumpet":
        for k in TRUMPET_PARTIALS:
            valves = round(TRUMPET_PEDAL + 12*math.log2(k)) - pitch
            if 0 <= valves <= 6:
                return k, pitch - 12*math.log2(k)
        raise ValueError(f"trumpet has no fingering for MIDI {pitch}")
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
        else:
            env = level * (1-np.exp(-age/c["attack_s"]))
            tongue[a:end] = np.exp(-age/.01)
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
    vib_cents = c["vibrato_cents"] * vib * np.sin(2*np.pi*c["vibrato_hz"]*t) + bend_cents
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

@njit(cache=True)
def _brass(delay, lip_hz, mouth, seed, sr, lip_q, zeta, bb, ba, wall, steep):
    """Lip valve and equivalent-cone bore. Returns the bell's radiated (transmitted) wave.

    The bell reflects low frequencies and radiates what it does not reflect,
    so the radiated sound vanishes towards DC as a real bell's does; the bore's
    walls keep `wall` of the reflected wave per round trip, and that loss is heat.
    `seed` is an extra force on the lips, as a fraction of mouth pressure.
    """
    size = 8192
    bore = np.zeros(size)
    out = np.zeros(len(delay))
    x = v = P = 0.0
    xa1 = xa2 = ya1 = ya2 = 0.0
    prev = dcx = dcy = 0.0
    for i in range(len(delay)):
        pos = i % size
        # Loud waves steepen on their way down the bore: high pressure travels
        # faster, so the wave arrives earlier by `steep` samples per unit pressure.
        a = _read(bore, pos, delay[i] - min(4.0, max(-4.0, steep*prev)))
        prev = a
        r = bb[0]*a + bb[1]*xa1 + bb[2]*xa2 - ba[1]*ya1 - ba[2]*ya2
        xa2, xa1, ya2, ya1 = xa1, a, ya1, r
        out[i] = a - r
        r *= wall
        # The open bore carries no static pressure back to the lips (unity-gain DC block).
        dcy = .99925*(r - dcx) + .9985*dcy
        dcx = r
        incoming = dcy
        # Lips: a damped mass pushed open by mouth pressure, closed by the mouthpiece's.
        w = 2*np.pi*lip_hz[i]/sr
        v += w*w*(mouth[i]*(1+seed[i])-P-x) - w/lip_q*v
        x += v
        cflow = zeta * 0.5 * (x + np.sqrt(x*x + 0.0009))
        q = mouth[i] - 2*incoming
        s = .5*(-cflow+np.sqrt(cflow*cflow+4*abs(q)))
        flow = cflow*s if q >= 0 else -cflow*s
        P = 2*incoming + flow
        bore[pos] = incoming + flow
    return out


@njit(cache=True)
def _reed_flow(zeta, dp):
    return zeta*max(0.0, 1-dp)*np.sqrt(abs(dp))*(1 if dp >= 0 else -1)


@njit(cache=True)
def _clarinet(upper, lower, hole_hz, hole_loss, mouth, noise, sr, zeta, loss_b, loss_a):
    """Beating reed on a cylinder in two segments joined at the register hole.

    `upper` and `lower` are one-way delays (samples) of the segments above and
    below the hole; a closed hole (hole_hz 0) joins them transparently. An open
    hole is a shunt of inertance and resistance: the junction pressure is the
    sum of incoming waves through a shelf that passes high frequencies and keeps
    `hole_loss` of the low ones, so the lowest mode is shifted and damped while
    the mode with its pressure node at the hole is untouched. The open end
    reflects through `loss` with inversion; what it transmits radiates.
    """
    size = 4096
    up_out, up_back = np.zeros(size), np.zeros(size)   # reed->hole, hole->reed
    lo_out, lo_back = np.zeros(size), np.zeros(size)   # hole->end, end->hole
    out = np.zeros(len(mouth))
    lx1 = ly1 = hx = hy = 0.0
    for i in range(len(mouth)):
        pos = i % size
        # Open end.
        arriving = _read(lo_out, pos, lower[i])
        r = loss_b[0]*arriving + loss_b[1]*lx1 - loss_a[1]*ly1
        lx1, ly1 = arriving, r
        lo_back[pos] = -r
        out[i] = arriving - r
        # Register hole: junction pressure is the high-passed sum of incoming waves.
        a1 = _read(up_out, pos, upper[i])
        a2 = _read(lo_back, pos, lower[i])
        zp = np.exp(-2*np.pi*hole_hz[i]/sr)
        zz = np.exp(-2*np.pi*hole_hz[i]*hole_loss/sr)
        hy = (1+zp)/(1+zz)*(a1+a2-zz*hx) + zp*hy
        hx = a1 + a2
        pj = hy if hole_hz[i] > 0 else a1 + a2
        lo_out[pos] = pj - a2
        up_back[pos] = pj - a1
        # Reed: solve dp + flow(dp) = gamma - 2*incoming by bisection.
        incoming = _read(up_back, pos, upper[i])
        gamma = mouth[i]*(1+noise[i])
        target = gamma - 2*incoming
        lo, hi = -4.0, 4.0
        for _ in range(22):
            dp = .5*(lo+hi)
            if dp + _reed_flow(zeta, dp) > target:
                hi = dp
            else:
                lo = dp
        dp = .5*(lo+hi)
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
    size = 8192
    bore = np.zeros(size)
    jet = np.zeros(size)
    out = np.zeros(len(delay))
    lx1 = ly1 = dcx = dcy = deflect = 0.0
    bias = np.tanh(offset)
    for i in range(len(delay)):
        pos = i % size
        arriving = _read(bore, pos, delay[i])
        r = loss_b[0]*arriving + loss_b[1]*lx1 - loss_a[1]*ly1
        lx1, ly1 = arriving, r
        out[i] = arriving - r
        dcy = r - dcx + .995*dcy
        dcx = r
        incoming = dcy
        u = max(breath[i], 1e-6)
        deflect += jet_smooth[i]*(jet_gain*incoming/np.sqrt(u) + noise[i] - deflect)
        jet[pos] = deflect
        eta = _read(jet, pos, jet_delay[i])
        bore[pos] = incoming - u*(np.tanh(eta+offset)-bias)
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
    if instrument == "trumpet":
        bb, ba = bell(c, sr)
        vib_only = 2 ** ((p["vib_cents"] - p["bend_cents"])/1200)
        wheel_bend = 2 ** (p["bend_cents"]/1200)
        bore_hz = glide(p["bore_hz"], c["valve_s"], sr) * (vib_only ** 0.6) * wheel_bend
        note_hz = glide(p["note_hz"], c["slur_s"]/3, sr)
        # Tune the loop so that the chosen resonance sits on the note.
        delay = sr/bore_hz - phase_delay(bb, ba, note_hz, sr) - phase_delay([1, -1], [1, -.9985], note_hz, sr)
        mouth = p["breath"]*(1+c["noise"]*mouth_noise)
        # The player pitches the note before tonguing it: the release sets the
        # lips moving at that pitch, and the bore takes over within a few periods.
        seed = c["tongue"]*p["tongue"]*np.sin(2*np.pi*np.cumsum(note_hz)/sr)
        audio = _brass(delay, note_hz*c["lip_ratio"]*bend, mouth, seed, sr, c["lip_q"], c["zeta"], bb, ba,
                       c["bell_gain"], c["steepening"])
        # The flaring horn's radiation high-pass meets its bell cutoff; flat above ka ~ 1.
        audio = sosfilt(butter(1, c["bell_hz"], btype="highpass", fs=sr, output="sos"), audio)
    elif instrument == "clarinet":
        g = math.exp(-2*np.pi*c["loss_hz"]/sr)
        lb, la = np.array([c["loss_gain"]*(1-g), 0.0]), np.array([1.0, -g])
        note_hz = glide(p["note_hz"]*bend, .004, sr)
        bore_hz = glide(p["bore_hz"]*bend, .004, sr)
        mode = p["mode"]
        # Closed at the reed, open at the bell: the mode-th odd resonance on the note.
        one_way = sr/(4*bore_hz) - phase_delay(lb, la, note_hz, sr)/2
        # The register hole sits at the sounding mode's pressure node nearest the reed.
        upper = np.where(mode > 1, sr/(4*note_hz), one_way/2)
        hole = np.where(mode > 1, c["register_hz"], 0.0)
        audio = _clarinet(upper, one_way-upper, hole, c["register_loss"], p["breath"], c["noise"]*mouth_noise, sr, c["zeta"], lb, la)
        # Open holes radiate the reed's upper partials beyond the lattice cutoff.
        hp = sosfilt(butter(1, c["loss_hz"], btype="highpass", fs=sr, output="sos"), audio)
        audio = audio + c["radiation"]*hp
        # Far-field radiated pressure carries no DC offset from the static reed flow.
        audio = sosfilt(butter(1, 20, btype="highpass", fs=sr, output="sos"), audio)
    else:
        g = math.exp(-2*np.pi*c["loss_hz"]/sr)
        lb, la = np.array([c["loss_gain"]*(1-g), 0.0]), np.array([1.0, -g])
        note_hz = glide(p["note_hz"]*bend, .004, sr)
        bore_hz = glide(p["bore_hz"]*bend, .004, sr)
        # Two open ends: two inversions, a full-period positive return.
        delay = sr/bore_hz - phase_delay(lb, la, note_hz, sr) - phase_delay([1, -1], [1, -.995], note_hz, sr)
        # Vibrato is breath: pressure swings with the pitch it pulls.
        speed = np.sqrt(p["breath"]*(1+p["cents"]/300))
        jet_delay = c["jet_ratio"]*sr/note_hz
        jet_noise = c["jet_noise"]*wind_noise(rows, n, sr, c["seed"], track_id, 1, normal=True)
        jet_smooth = 1-np.exp(-2*np.pi*c["jet_lowpass"]*note_hz/sr)
        audio = _flute(delay, jet_delay, jet_smooth, speed, jet_noise, sr, c["jet_gain"], c["jet_offset"], lb, la)
    if instrument == "trumpet":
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
