"""Hand percussion of many small collisions: tambourine, shaker and handclaps.

Tambourine and shaker follow Perry Cook's stochastic particle model (PhISEM).
The hand's stroke puts kinetic energy into a set of loose objects (jingle pairs,
beads). They collide at a rate proportional to the square root of that energy,
each collision an impulse of random size proportional to the square root of the
energy, and collisions and friction drain it. On the shaker, energy decays
exponentially and collisions stop below a settle threshold (`rest`). On the
tambourine, the jingles' rattle speed v = sqrt(E) loses a viscous fraction each
sample plus a constant dry (Coulomb) friction on the pins (`friction`), settling
to zero in finite time at every velocity without a dead zone; after a shake
stroke or roll ends, the hand arrests the frame (`arrest`), adding damping that
separates rhythmic strokes while leaving free palm hits and taps to ring out.
Each jingle pair rings through a two-zero bandpass modal bank (zeros at DC for
a +6 dB/oct low-frequency roll-off and at Nyquist, approximating a small disc's
weak low-frequency radiation), tuned slightly differently from its neighbours;
a bead rings its own modes and the shell. The frame or shell also hears every collision, and a palm on the
tambourine's head rings the head.

A hand shakes in alternating strokes: the push and the pull carry different
energy and fall at slightly different times, and every stroke varies a little
in level and time. `hand.level_db` and `hand.pull_level` act on a stroke's
energy (`level_db` is its spread in dB of energy); the sound's power goes as
energy^1.5, so its level varies about 1.5 times as much. A roll is a fast
tremolo of shorter strokes held to note-off, each carrying `roll_level` times a
shake's energy.

Handclaps follow Peltola et al. (2007): each clap is a short burst of air from
the cavity between the palms, a noise impulse through that cavity's resonance,
plus the slap of skin on skin, low-passed by the soft contact. Every clapper has a hand shape of their own
(their resonance), and every clap varies around it in shape, time and level.

Mono, fixed gain, no normalization.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit
from scipy.signal import lfilter

from .mallorca_percussion import contact, modal_signal
from .note_random import note_rng
from soundbench.scripts.paths import preset_path, read_preset

SR = 48000
INSTRUMENTS = ("tambourine", "shaker", "handclaps")
# 60 shake, 61 palm/dum on the head, 62 roll (held), 63 fingertip tap / tak.
# Presets carrying a `[strokes]` table (such as `tambourine/riqq.toml`) also
# unlock 64 ka (soft off-hand rim), 65 slap (muted sak with hand-arrested
# jingles), and 66 jingle_hit (direct heavy hammered brass zill strike).
KEYS = {"tambourine": (60, 61, 62, 63), "shaker": (60, 62), "handclaps": (60,)}
RIQQ_KEYS = (60, 61, 62, 63, 64, 65, 66)
ENGINE = {"sample_rate", "seed", "tail_seconds", "output_gain"}
HAND = {"stroke_ms", "pull_level", "pull_ms", "timing_ms", "level_db", "roll_hz", "roll_level", "velocity_exponent"}
TAMBOURINE_HAND = HAND | {"arrest"}
PARTICLES = {"objects", "rate", "decay_ms", "rest", "spread_cents", "frequencies", "t60", "weights",
             "shell_frequencies", "shell_t60", "shell_weights", "shell_gain"}
TAMBOURINE_PARTICLES = (PARTICLES - {"rest"}) | {"friction"}
HEAD = {"frequencies", "t60", "weights", "palm_ms", "gain", "jingle_energy", "tap_energy", "velocity_exponent"}
RIQQ_STROKES = {
    "doublet_cents", "loud_bright_db", "bright_pivot_hz", "zill_ring_scale",
    "head_bend_cents", "head_bend_ms", "head_buzz_gain", "head_choke_ms",
    "tak_head_gain", "tak_head_weights", "tak_contact_ms", "tak_jingle_energy", "tak_zill_ping", "tak_arrest",
    "ka_head_gain", "ka_head_weights", "ka_contact_ms", "ka_jingle_energy", "ka_zill_ping", "ka_arrest",
    "slap_head_gain", "slap_head_weights", "slap_head_t60_scale", "slap_contact_ms",
    "slap_noise_gain", "slap_noise_hz", "slap_noise_q", "slap_noise_ms",
    "slap_jingle_energy", "slap_jingle_ms", "slap_arrest",
    "zill_direct_gain", "zill_contact_ms", "zill_jingle_energy", "zill_head_gain", "zill_head_weights",
}
CLAPS = {"clappers", "frequency_hz", "spread_cents", "variation_cents", "q", "q_spread",
         "burst_ms", "slap_gain", "slap_hz", "timing_ms", "level_db", "velocity_exponent"}
SCHEMA = {"tambourine": {"engine": ENGINE, "hand": TAMBOURINE_HAND, "particles": TAMBOURINE_PARTICLES, "head": HEAD},
          "shaker": {"engine": ENGINE, "hand": HAND, "particles": PARTICLES},
          "handclaps": {"engine": ENGINE, "claps": CLAPS}}


def allowed_keys(config):
    """MIDI keys accepted by this loaded preset."""
    if config["instrument"] == "tambourine" and "strokes" in config:
        return RIQQ_KEYS
    return KEYS[config["instrument"]]


def load_config(instrument, path=None):
    c = read_preset(path or preset_path(instrument))
    if c.get("instrument") != instrument or instrument not in INSTRUMENTS:
        raise ValueError("preset instrument does not match model")
    schema = dict(SCHEMA[instrument])
    if instrument == "tambourine" and "strokes" in c:
        schema["strokes"] = RIQQ_STROKES
    if set(c) - {"instrument"} != set(schema) or any(set(c[s]) != keys for s, keys in schema.items()):
        raise ValueError(f"unexpected {instrument} preset schema")
    for section in schema:
        for key, value in c[section].items():
            a = np.asarray(value, float)
            if not np.all(np.isfinite(a)) or np.any(a < 0):
                raise ValueError(f"{section}.{key} must be finite and nonnegative")
    e = c["engine"]
    if e["sample_rate"] != SR or type(e["seed"]) is not int or not 0 < e["output_gain"] <= 50 or not .3 <= e["tail_seconds"] <= 10:
        raise ValueError("invalid engine parameters")
    if "particles" in c:
        p = c["particles"]
        if type(p["objects"]) is not int or not 1 <= p["objects"] <= 64 or p["decay_ms"] <= 0:
            raise ValueError("invalid particles")
        for prefix in ("", "shell_"):
            f, t, w = (np.asarray(p[prefix+k], float) for k in ("frequencies", "t60", "weights"))
            if f.ndim != 1 or f.shape != t.shape or f.shape != w.shape or np.any(f < 20) or np.any(f > 20000) or np.any(t <= 0):
                raise ValueError(f"invalid {prefix or 'object '}modes")
    if "strokes" in c:
        s = c["strokes"]
        n_head = len(c["head"]["frequencies"])
        for wk in ("tak_head_weights", "ka_head_weights", "slap_head_weights", "zill_head_weights"):
            a = np.asarray(s[wk], float)
            if a.ndim != 1 or len(a) != n_head:
                raise ValueError(f"strokes.{wk} must match head mode count ({n_head})")
        if s["bright_pivot_hz"] < 200 or s["bright_pivot_hz"] > 18000 or s["zill_ring_scale"] <= 0:
            raise ValueError("invalid strokes brass parameters")
        if s["head_bend_ms"] <= 0 or s["head_choke_ms"] <= 0 or s["slap_head_t60_scale"] <= 0:
            raise ValueError("invalid strokes head parameters")
        if s["slap_noise_hz"] < 200 or s["slap_noise_hz"] > 18000 or s["slap_noise_q"] <= 0 or s["slap_noise_ms"] <= 0:
            raise ValueError("invalid strokes slap noise parameters")
        if s["tak_contact_ms"] <= 0 or s["ka_contact_ms"] <= 0 or s["slap_contact_ms"] <= 0 or s["zill_contact_ms"] <= 0 or s["slap_jingle_ms"] <= 0:
            raise ValueError("invalid strokes contact durations")
    if instrument == "handclaps":
        k = c["claps"]
        if type(k["clappers"]) is not int or not 1 <= k["clappers"] <= 32 or not 100 <= k["frequency_hz"] <= 8000 or k["q"] <= 0 or k["burst_ms"] <= 0:
            raise ValueError("invalid claps")
    return c


@njit(cache=True)
def _collide(injection, keep, rest, rate, uniform, choice, size):
    """Collisions (sample, object fraction, impulse) from the energy the hand injects.

    Energy decays by `keep` per sample; above `rest`, collisions arrive at
    rate*sqrt(E) per second with a random size proportional to sqrt(E). A
    sample holds a Poisson number of collisions (drawn by inverting its CDF at
    the sample's uniform draw). Several in one sample strike different objects
    with unrelated phases, so they sound as one impulse of the same total
    power: sqrt(count) times one collision's size, on one object.
    """
    n = len(injection)
    at = np.empty(max(16, n//64), np.int64)
    which = np.empty(len(at))
    impulse = np.empty(len(at))
    count = 0
    energy = 0.
    for i in range(n):
        energy = energy*keep+injection[i]
        root = math.sqrt(energy)
        hits = 0
        if energy > rest:
            expected = rate*root/48000.
            prob = math.exp(-expected)
            cum = prob
            while uniform[i] > cum and prob > 0.:
                hits += 1
                prob *= expected/hits
                cum += prob
        if hits > 0:
            if count == len(at):
                at = np.concatenate((at, np.empty(len(at), np.int64)))
                which = np.concatenate((which, np.empty(len(which))))
                impulse = np.concatenate((impulse, np.empty(len(impulse))))
            at[count], which[count], impulse[count] = i, choice[i], root*size[i]*math.sqrt(hits)
            count += 1
    return at[:count], which[:count], impulse[:count]


@njit(cache=True)
def _collide_friction(injection, brake, gamma0, friction, rate, uniform, choice, size):
    """Collisions from jingle rattle speed v = sqrt(E) under viscous damping,
    hand arrest (`brake`) and dry Coulomb friction (`friction`).

    Each sample adds kinetic energy from `injection`, decays speed by
    exp(-(gamma0 + brake[i])/SR), and subtracts constant pin friction
    `friction/SR`, reaching exact zero in finite time at every velocity.
    """
    n = len(injection)
    dt = 1. / 48000.
    at = np.empty(max(16, n//64), np.int64)
    which = np.empty(len(at))
    impulse = np.empty(len(at))
    count = 0
    v = 0.
    for i in range(n):
        if injection[i] > 0.:
            v = math.sqrt(v*v+injection[i])
        if v > 0.:
            v = v*math.exp(-(gamma0+brake[i])*dt)-friction*dt
            if v < 0.:
                v = 0.
        hits = 0
        if v > 0.:
            expected = rate*v*dt
            if expected > 50.:
                hits = int(round(expected))
            else:
                prob = math.exp(-expected)
                cum = prob
                while uniform[i] > cum and prob > 0.:
                    hits += 1
                    prob *= expected/hits
                    cum += prob
        if hits > 0:
            if count == len(at):
                at = np.concatenate((at, np.empty(len(at), np.int64)))
                which = np.concatenate((which, np.empty(len(which))))
                impulse = np.concatenate((impulse, np.empty(len(impulse))))
            at[count], which[count], impulse[count] = i, choice[i], v*size[i]*math.sqrt(hits)
            count += 1
    return at[:count], which[:count], impulse[:count]


@njit(cache=True)
def _collide_friction_vel(injection, brake, gamma0, friction, rate, uniform, choice, size):
    """PhISEM collision loop also returning instantaneous rattle speed `v` per collision
    for velocity-dependent dynamic jingle brightness coupling."""
    n = len(injection)
    dt = 1. / 48000.
    at = np.empty(max(16, n//64), np.int64)
    which = np.empty(len(at))
    impulse = np.empty(len(at))
    speed = np.empty(len(at))
    count = 0
    v = 0.
    for i in range(n):
        if injection[i] > 0.:
            v = math.sqrt(v*v+injection[i])
        if v > 0.:
            v = v*math.exp(-(gamma0+brake[i])*dt)-friction*dt
            if v < 0.:
                v = 0.
        hits = 0
        if v > 0.:
            expected = rate*v*dt
            if expected > 50.:
                hits = int(round(expected))
            else:
                prob = math.exp(-expected)
                cum = prob
                while uniform[i] > cum and prob > 0.:
                    hits += 1
                    prob *= expected/hits
                    cum += prob
        if hits > 0:
            if count == len(at):
                at = np.concatenate((at, np.empty(len(at), np.int64)))
                which = np.concatenate((which, np.empty(len(which))))
                impulse = np.concatenate((impulse, np.empty(len(impulse))))
                speed = np.concatenate((speed, np.empty(len(speed))))
            at[count] = i
            which[count] = choice[i]
            impulse[count] = v*size[i]*math.sqrt(hits)
            speed[count] = v
            count += 1
    return at[:count], which[:count], impulse[:count], speed[:count]


@njit(cache=True)
def _modal_head_stroke(force, frequencies, t60, weights, bend_cents, bend_ms, choke_at, choke_ms, sr):
    """Coupled-form state-space modal head synthesis with tapered tension-bend
    pitch drop and optional post-onset hand choke (unconditionally stable under
    time-varying frequency and damping)."""
    n = len(force)
    m_count = len(frequencies)
    out = np.zeros(n)
    dt = 1. / sr
    tau_b = max(1e-4, bend_ms / 1000.)
    choke_mul = math.exp(-dt / max(1e-4, choke_ms / 1000.)) if choke_at >= 0 else 1.
    for m in range(m_count):
        w_m = weights[m]
        if w_m == 0. or frequencies[m] >= .45*sr:
            continue
        r0 = math.exp(-math.log(1000.) / (t60[m] * sr))
        bend_w = 1. - .6 * (m / max(1., float(m_count - 1)))
        b_st = bend_cents * bend_w / 1200.
        re = 0.
        im = 0.
        b_env = 1.
        b_dec = math.exp(-dt / tau_b)
        has_bend = b_st > 1e-6
        w_const = 2. * math.pi * frequencies[m] * dt
        cw_c = math.cos(w_const)
        sw_c = math.sin(w_const)
        for i in range(n):
            f_in = force[i]
            if f_in == 0. and re == 0. and im == 0.:
                continue
            r = r0 * choke_mul if (choke_at >= 0 and i >= choke_at) else r0
            if has_bend and b_env > 1e-5:
                wi = w_const * (2. ** (b_st * b_env))
                cw = math.cos(wi)
                sw = math.sin(wi)
                b_env *= b_dec
            else:
                cw = cw_c
                sw = sw_c
            re_new = r * (cw * re - sw * im) + f_in
            im_new = r * (sw * re + cw * im)
            if -1e-25 < re_new < 1e-25 and -1e-25 < im_new < 1e-25 and f_in == 0.:
                re_new = 0.
                im_new = 0.
            re = re_new
            im = im_new
            out[i] += w_m * re
    return out


@njit(cache=True)
def _bandpass_bank_riqq(n, at, which, impulse, speed, tuning, signs, frequencies, t60, weights,
                        doublet_cents, loud_bright_db, bright_pivot_hz, sr):
    """Two-zero bandpass modal bank for hand-hammered brass jingles with flexural
    doublet splitting and soft-to-loud dynamic brightness coupling."""
    out = np.zeros(n)
    force_base = np.zeros(n)
    force_hi = np.zeros(n)
    n_ev = len(at)
    n_modes = len(frequencies)
    use_doublet = doublet_cents > 1e-4
    d_hi = 2. ** (doublet_cents / 2400.) if use_doublet else 1.
    d_lo = 1. / d_hi
    d_scale = 0.7071067811865476 if use_doublet else 1.
    hi_boost = np.zeros(n_modes)
    if loud_bright_db > 1e-4:
        lin_delta = 10. ** (loud_bright_db / 20.) - 1.
        for m in range(n_modes):
            u_f = 1. / (1. + math.exp(-4. * math.log(max(frequencies[m], 20.) / max(bright_pivot_hz, 200.))))
            hi_boost[m] = lin_delta * u_f
    for j in range(len(tuning)):
        has_any = False
        for k in range(n_ev):
            if which[k] == j:
                idx = at[k]
                imp = impulse[k]
                force_base[idx] += imp
                bf = min(1., speed[k] / 0.85) ** 1.2
                force_hi[idx] += imp * bf
                has_any = True
        if has_any:
            tj = tuning[j]
            for m in range(n_modes):
                f_base = frequencies[m] * tj
                if f_base >= .45 * sr:
                    continue
                hb = hi_boost[m]
                n_sub = 2 if use_doublet else 1
                for sub in range(n_sub):
                    f = f_base * (d_lo if sub == 0 else d_hi) if use_doublet else f_base
                    if f >= .45 * sr:
                        continue
                    tm = t60[m] * (1. if sub == 0 else 0.92)
                    r = math.exp(-math.log(1000.) / (tm * sr))
                    w = 2. * math.pi * f / sr
                    a1 = 2. * r * math.cos(w)
                    a2 = r * r
                    sgn = signs[j, m] if sub == 0 else -signs[j, m]
                    gain = .5 * weights[m] * d_scale * sgn
                    y1 = 0.
                    y2 = 0.
                    x1 = 0.
                    x2 = 0.
                    for i in range(n):
                        x0 = force_base[i] + hb * force_hi[i]
                        if x0 != 0. or x1 != 0. or x2 != 0. or y1 != 0. or y2 != 0.:
                            y0 = gain * (x0 - x2) + a1 * y1 - a2 * y2
                            if -1e-25 < y0 < 1e-25 and -1e-25 < y1 < 1e-25 and x0 == 0. and x1 == 0.:
                                y0 = 0.
                                y1 = 0.
                            out[i] += y0
                            x2 = x1
                            x1 = x0
                            y2 = y1
                            y1 = y0
            for k in range(n_ev):
                if which[k] == j:
                    idx = at[k]
                    force_base[idx] = 0.
                    force_hi[idx] = 0.
    return out


@njit(cache=True)
def _bandpass_direct_zill(force, tuning_j, signs_j, frequencies, t60, weights,
                          doublet_cents, loud_bright_db, bright_pivot_hz, vel_frac,
                          choke_at, choke_ms, sr):
    """Direct brass zill strike into one hammered brass disc pair with flexural
    doublets, velocity brightness coupling, and optional subsequent hand choke."""
    n = len(force)
    out = np.zeros(n)
    use_doublet = doublet_cents > 1e-4
    d_hi = 2. ** (doublet_cents / 2400.) if use_doublet else 1.
    d_lo = 1. / d_hi
    d_scale = 0.7071067811865476 if use_doublet else 1.
    bf = min(1., max(0., vel_frac)) ** 1.2
    lin_delta = (10. ** (loud_bright_db / 20.) - 1.) if loud_bright_db > 1e-4 else 0.
    dt = 1. / sr
    choke_mul = math.exp(-dt / max(1e-4, choke_ms / 1000.)) if choke_at >= 0 else 1.
    for m in range(len(frequencies)):
        f_base = frequencies[m] * tuning_j
        if f_base >= .45 * sr:
            continue
        u_f = 1. / (1. + math.exp(-4. * math.log(max(frequencies[m], 20.) / max(bright_pivot_hz, 200.))))
        scale_m = 1. + lin_delta * u_f * bf
        n_sub = 2 if use_doublet else 1
        for sub in range(n_sub):
            f = f_base * (d_lo if sub == 0 else d_hi) if use_doublet else f_base
            if f >= .45 * sr:
                continue
            tm = t60[m] * (1. if sub == 0 else 0.92)
            r0 = math.exp(-math.log(1000.) / (tm * sr))
            w = 2. * math.pi * f * dt
            cw = math.cos(w)
            sw = math.sin(w)
            sgn = signs_j[m] if sub == 0 else -signs_j[m]
            # Coupled-form bandpass response matched in peak gain to two-zero bandpass
            gain = weights[m] * d_scale * sgn * scale_m
            re = 0.
            im = 0.
            for i in range(n):
                x0 = force[i]
                if x0 == 0. and re == 0. and im == 0.:
                    continue
                r = r0 * choke_mul if (choke_at >= 0 and i >= choke_at) else r0
                re_new = r * (cw * re - sw * im) + gain * x0
                im_new = r * (sw * re + cw * im)
                if -1e-25 < re_new < 1e-25 and -1e-25 < im_new < 1e-25 and x0 == 0.:
                    re_new = 0.
                    im_new = 0.
                re = re_new
                im = im_new
                out[i] += im
    return out


@njit(cache=True)
def _bandpass_bank(n, at, which, impulse, tuning, signs, frequencies, t60, weights, sr):
    """Two-zero bandpass modal bank (zeros at DC and Nyquist) over tuned objects.

    Each mode's resonant peak gain equals modal_signal's 1/(2*(1-r)), while
    low frequencies roll off cleanly instead of leaving a DC pedestal. Per-object
    modal signs (±1) keep off-resonance tails incoherent across plate modes.
    """
    out = np.zeros(n)
    force = np.zeros(n)
    n_ev = len(at)
    n_obj = len(tuning)
    counts = np.zeros(n_obj, np.int64)
    for k in range(n_ev):
        j = which[k]
        if 0 <= j < n_obj:
            counts[j] += 1
    offsets = np.zeros(n_obj + 1, np.int64)
    for j in range(n_obj):
        offsets[j + 1] = offsets[j] + counts[j]
    cursor = offsets[:-1].copy()
    order = np.empty(n_ev, np.int64)
    for k in range(n_ev):
        j = which[k]
        if 0 <= j < n_obj:
            order[cursor[j]] = k
            cursor[j] += 1
    ln1000 = math.log(1000.0)
    two_pi_inv_sr = 2.0 * math.pi / sr
    nyq_lim = 0.45 * sr
    for j in range(n_obj):
        c0 = offsets[j]
        c1 = offsets[j + 1]
        if c0 == c1:
            continue
        first_i = n
        for idx in range(c0, c1):
            k = order[idx]
            a_k = at[k]
            force[a_k] += impulse[k]
            if a_k < first_i:
                first_i = a_k
        tj = tuning[j]
        for m in range(len(frequencies)):
            f = frequencies[m] * tj
            if f >= nyq_lim:
                continue
            r = math.exp(-ln1000 / (t60[m] * sr))
            w = two_pi_inv_sr * f
            a1 = 2.0 * r * math.cos(w)
            a2 = r * r
            gain = 0.5 * weights[m] * signs[j, m]
            y1 = 0.0
            y2 = 0.0
            x1 = 0.0
            x2 = 0.0
            for i in range(first_i, n):
                x0 = force[i]
                if x0 != 0.0 or x1 != 0.0 or x2 != 0.0 or y1 != 0.0 or y2 != 0.0:
                    y0 = gain * (x0 - x2) + a1 * y1 - a2 * y2
                    if -1e-25 < y0 < 1e-25 and -1e-25 < y1 < 1e-25 and x0 == 0.0 and x1 == 0.0:
                        y0 = 0.0
                        y1 = 0.0
                    out[i] += y0
                    x2 = x1
                    x1 = x0
                    y2 = y1
                    y1 = y0
        for idx in range(c0, c1):
            force[at[order[idx]]] = 0.0
    return out


@njit(cache=True)
def _modal_bank(n, at, which, impulse, tuning, frequencies, t60, weights, sr):
    """Damped modal bank over tuned objects, skipping inactive samples."""
    out = np.zeros(n)
    force = np.zeros(n)
    n_ev = len(at)
    n_obj = len(tuning)
    counts = np.zeros(n_obj, np.int64)
    for k in range(n_ev):
        j = which[k]
        if 0 <= j < n_obj:
            counts[j] += 1
    offsets = np.zeros(n_obj + 1, np.int64)
    for j in range(n_obj):
        offsets[j + 1] = offsets[j] + counts[j]
    cursor = offsets[:-1].copy()
    order = np.empty(n_ev, np.int64)
    for k in range(n_ev):
        j = which[k]
        if 0 <= j < n_obj:
            order[cursor[j]] = k
            cursor[j] += 1
    ln1000 = math.log(1000.0)
    two_pi_inv_sr = 2.0 * math.pi / sr
    nyq_lim = 0.45 * sr
    for j in range(n_obj):
        c0 = offsets[j]
        c1 = offsets[j + 1]
        if c0 == c1:
            continue
        first_i = n
        for idx in range(c0, c1):
            k = order[idx]
            a_k = at[k]
            force[a_k] += impulse[k]
            if a_k < first_i:
                first_i = a_k
        tj = tuning[j]
        for m in range(len(frequencies)):
            f = frequencies[m] * tj
            if f >= nyq_lim:
                continue
            r = math.exp(-ln1000 / (t60[m] * sr))
            w = two_pi_inv_sr * f
            rc = r * math.cos(w)
            a1 = 2.0 * rc
            a2 = r * r
            wt = weights[m]
            y1 = 0.0
            y2 = 0.0
            x1 = 0.0
            for i in range(first_i, n):
                x0 = force[i]
                if x0 != 0.0 or x1 != 0.0 or y1 != 0.0 or y2 != 0.0:
                    y0 = x0 - rc * x1 + a1 * y1 - a2 * y2
                    if -1e-25 < y0 < 1e-25 and -1e-25 < y1 < 1e-25 and x0 == 0.0:
                        y0 = 0.0
                        y1 = 0.0
                    out[i] += wt * y0
                    x1 = x0
                    y2 = y1
                    y1 = y0
        for idx in range(c0, c1):
            force[at[order[idx]]] = 0.0
    return out


def bandpass_modal(force, frequencies, times, weights, sr=48000):
    """Two-zero bandpass modal responses (zeros at DC and Nyquist) on one force stream."""
    out = np.zeros(len(force))
    for f, t60, weight in zip(frequencies, times, weights):
        r = math.exp(-math.log(1000)/(t60*sr))
        w = 2*math.pi*f/sr
        out += weight*lfilter([.5, 0., -.5], [1., -2*r*math.cos(w), r*r], force)
    return out


def draws(seed, track_id, n):
    """Per-sample collision draws, one stream per second of the render, so a
    stroke's collisions depend on when it sounds and never on the render's length."""
    parts = []
    for second in range(-(-n//SR)):
        r = np.random.default_rng(np.random.SeedSequence([seed, track_id, 7919, second]))
        parts.append((r.random(SR), r.random(SR), r.exponential(1., SR)))
    return (np.concatenate(a)[:n] for a in zip(*parts))


def _add_stroke(target, sr, at, width_ms, energy):
    """Add a raised-cosine energy injection centred on `at` seconds directly into `target`."""
    width = max(2, round(width_ms*sr/1000))
    start = max(0, round(at*sr)-width//2)
    a, b = max(0, start), min(len(target), start+width)
    if b > a:
        pulse = np.sin(np.pi*(np.arange(width)+.5)/width)**2
        target[a:b] += pulse[a-start:b-start]*(energy/pulse.sum())


def stroke(n, sr, at, width_ms, energy):
    """Raised-cosine energy injection centred on `at` seconds, summing to `energy`.

    A stroke too close to the start of the render to be centred starts at zero."""
    out = np.zeros(n)
    _add_stroke(out, sr, at, width_ms, energy)
    return out


def hand_strokes(rows, c, track_id):
    """Strokes (time, energy, width_ms), open hand intervals (start_s, end_s), and palm/tap contacts.

    Consecutive shakes less than 0.6 s apart alternate push and pull. Each
    shake's throw and each held roll keep the hand open; once a shake's throw
    or a roll ends, the hand arrests the frame until the next gesture.
    """
    e, h = c["engine"], c["hand"]
    strokes, windows, contacts, pull, last = [], [], [], False, -1.
    for row in sorted(rows, key=lambda r: (r["time"], r["pitch"])):
        rng = note_rng(e["seed"], track_id, row["time"], SR, row["pitch"])
        level = (row["velocity"]/127)**h["velocity_exponent"]
        p = row["pitch"]
        if p == 60:
            pull = not pull if row["time"]-last < .6 else False
            last = row["time"]
            at = max(0., row["time"]+(h["pull_ms"]/1000 if pull else 0)+rng.normal(0, h["timing_ms"]/1000))
            gain = (h["pull_level"] if pull else 1.)*10**(rng.normal(0, h["level_db"])/10)
            w_ms = h["stroke_ms"]
            strokes.append((at, level*gain, w_ms))
            width = max(2, round(w_ms*SR/1000))
            start = max(0, round(at*SR)-width//2)
            windows.append((start/SR, (start+width)/SR))
        elif p == 62:
            t, flip, end = row["time"], False, row["off"]
            w_ms = h["stroke_ms"]*.6
            width = max(2, round(w_ms*SR/1000))
            while t < row["off"]:
                gain = (h["pull_level"] if flip else 1.)*10**(rng.normal(0, h["level_db"])/10)
                strokes.append((t, level*gain*h["roll_level"], w_ms))
                start = max(0, round(t*SR)-width//2)
                end = max(end, (start+width)/SR)
                t += 1/h["roll_hz"]*(1+rng.normal(0, .06))
                flip = not flip
            windows.append((row["time"], end))
        else:
            # A palm or fingertip's energy follows its own velocity law: a soft
            # roll still keeps the jingles moving, a soft tap barely does.
            contacts.append((row["time"], p, (row["velocity"]/127)**c["head"]["velocity_exponent"]))
    return strokes, windows, contacts


def hand_brake(n, windows, contacts, arrest):
    """Per-sample extra damping rate when the hand arrests the frame after a shake or roll."""
    brake = np.zeros(n)
    if arrest <= 0.:
        return brake
    # At one sample, endings (order 0) precede new throws, rolls or hits (order 1).
    events = []
    for a, b in windows:
        events.append((max(0, min(n, round(a*SR))), 1, 1))
        events.append((max(0, min(n, round(b*SR))), 0, -1))
    for at, _, _ in contacts:
        events.append((max(0, min(n, round(at*SR))), 1, 0))
    events.sort()
    open_count, arrested, pos = 0, False, 0
    for idx, _, kind in events:
        if idx > pos and arrested:
            brake[pos:idx] = arrest
        pos = idx
        if kind == 1:
            open_count += 1
            arrested = False
        elif kind == -1:
            open_count = max(0, open_count-1)
            if open_count == 0:
                arrested = True
        else:
            arrested = False
    if pos < n and arrested:
        brake[pos:n] = arrest
    return brake


def hand_brake_riqq(n, intervals):
    """Per-sample arrest rate across riqq gestures.

    Each interval is `(open_start_s, open_end_s, post_arrest)`. While any
    gesture's open window is active the hand releases the frame (`0.0`); once
    all open windows close, the most recently ended gesture's `post_arrest`
    governs the jingle damping (0 on open dum/jingle_hit, `hand.arrest` on
    shakes/rolls, strong `slap_arrest` on muted slaps).
    """
    brake = np.zeros(n)
    events = []
    for a, b, post in intervals:
        sa = max(0, min(n, round(a * SR)))
        sb = max(sa, min(n, round(b * SR)))
        events.append((sa, 1, 1, 0.))
        events.append((sb, 0, -1, float(post)))
    events.sort()
    open_count, cur_arrest, pos = 0, 0., 0
    for idx, _, kind, post in events:
        if idx > pos and open_count == 0 and cur_arrest > 0.:
            brake[pos:idx] = cur_arrest
        pos = idx
        if kind == 1:
            open_count += 1
        else:
            open_count = max(0, open_count - 1)
            cur_arrest = post
    if pos < n and open_count == 0 and cur_arrest > 0.:
        brake[pos:n] = cur_arrest
    return brake


def riqq_render(rows, seconds, c, track_id=0):
    """Extended tambourine renderer for Egyptian riqq (keys 60..66)."""
    e, h, p, head, s = c["engine"], c["hand"], c["particles"], c["head"], c["strokes"]
    n = round(seconds * SR)
    sorted_rows = sorted(rows, key=lambda r: (r["time"], r["pitch"]))
    slap_times = [r["time"] for r in sorted_rows if r["pitch"] == 65]

    def next_slap_after(t):
        for ts in slap_times:
            if ts > t + 1e-4:
                return ts
        return None

    strokes, intervals, contacts = [], [], []
    pull, last_shake = False, -1.
    for row in sorted_rows:
        rng = note_rng(e["seed"], track_id, row["time"], SR, row["pitch"])
        pitch, vel = row["pitch"], row["velocity"]
        v_frac = vel / 127.
        if pitch == 60:
            pull = not pull if row["time"] - last_shake < .6 else False
            last_shake = row["time"]
            at = max(0., row["time"] + (h["pull_ms"] / 1000 if pull else 0) + rng.normal(0, h["timing_ms"] / 1000))
            gain = (h["pull_level"] if pull else 1.) * 10 ** (rng.normal(0, h["level_db"]) / 10)
            w_ms = h["stroke_ms"]
            strokes.append((at, (v_frac ** h["velocity_exponent"]) * gain, w_ms))
            width = max(2, round(w_ms * SR / 1000))
            start = max(0, round(at * SR) - width // 2)
            intervals.append((start / SR, (start + width) / SR, h["arrest"]))
        elif pitch == 62:
            t, flip, end = row["time"], False, row["off"]
            w_ms = h["stroke_ms"] * .6
            width = max(2, round(w_ms * SR / 1000))
            lvl = v_frac ** h["velocity_exponent"]
            while t < row["off"]:
                gain = (h["pull_level"] if flip else 1.) * 10 ** (rng.normal(0, h["level_db"]) / 10)
                strokes.append((t, lvl * gain * h["roll_level"], w_ms))
                start = max(0, round(t * SR) - width // 2)
                end = max(end, (start + width) / SR)
                t += 1 / h["roll_hz"] * (1 + rng.normal(0, .06))
                flip = not flip
            intervals.append((row["time"], end, h["arrest"]))
        else:
            lvl = v_frac ** head["velocity_exponent"]
            contacts.append((row["time"], pitch, lvl, v_frac, rng))
            if pitch in (61, 66):
                intervals.append((row["time"], row["time"] + .005, 0.))
            elif pitch == 63:
                intervals.append((row["time"], row["time"] + .018, s["tak_arrest"]))
            elif pitch == 64:
                intervals.append((row["time"], row["time"] + .014, s["ka_arrest"]))
            elif pitch == 65:
                intervals.append((row["time"], row["time"] + s["slap_jingle_ms"] / 1000., s["slap_arrest"]))

    injection = np.zeros(n)
    for at, energy, width in strokes:
        injection += stroke(n, SR, at, width, energy)

    obj_rng = np.random.default_rng(e["seed"])
    tuning = 2 ** (obj_rng.normal(0, p["spread_cents"], p["objects"]) / 1200)
    jf, jt60, jw = (np.asarray(p[k], float) for k in ("frequencies", "t60", "weights"))
    signs = np.where(obj_rng.random((p["objects"], len(jf))) < .5, -1., 1.)
    hf, ht60, hw = (np.asarray(head[k], float) for k in ("frequencies", "t60", "weights"))
    tak_hw = np.asarray(s["tak_head_weights"], float)
    ka_hw = np.asarray(s["ka_head_weights"], float)
    slap_hw = np.asarray(s["slap_head_weights"], float)
    zill_hw = np.asarray(s["zill_head_weights"], float)

    out = np.zeros(n)
    buzz_src = np.zeros(n)
    for at, pitch, level, v_frac, rng in contacts:
        start = round(at * SR)
        if start >= n:
            continue
        rem = n - start
        slap_after = next_slap_after(at)
        choke_idx = max(0, round((slap_after - at) * SR)) if slap_after is not None else -1

        if pitch == 61:  # riqq_dum
            injection += stroke(n, SR, at, 2., level * head["jingle_energy"])
            h_len = min(rem, round(.9 * SR))
            force = contact(h_len, SR, head["palm_ms"]) * level
            bend = s["head_bend_cents"] * (v_frac ** 2)
            h_sig = head["gain"] * _modal_head_stroke(
                force, hf, ht60, hw, bend, s["head_bend_ms"], choke_idx, s["head_choke_ms"], SR
            )
            out[start:start + h_len] += h_sig
            if s["head_buzz_gain"] > 0.:
                # Fixed-length deterministic buzz so render duration never alters a stroke.
                b_noise = rng.normal(size=h_len)
                pk = max(float(np.max(np.abs(h_sig))), 1e-9)
                ov = np.maximum(0., np.abs(h_sig) / pk - .12)
                buzz = (ov * ov / (ov + .18)) * b_noise * pk * s["head_buzz_gain"]
                buzz_src[start:start + h_len] += buzz
        elif pitch == 63:  # riqq_tak
            injection += stroke(n, SR, at, 1.5, level * s["tak_jingle_energy"])
            h_len = min(rem, round(.7 * SR))
            force = contact(h_len, SR, s["tak_contact_ms"]) * level
            out[start:start + h_len] += s["tak_head_gain"] * _modal_head_stroke(
                force, hf, ht60, tak_hw, .2 * s["head_bend_cents"] * (v_frac ** 2),
                s["head_bend_ms"], choke_idx, s["head_choke_ms"], SR
            )
            if s["tak_zill_ping"] > 0.:
                j_idx = int(rng.integers(0, p["objects"]))
                z_len = min(rem, round(.55 * SR))
                z_force = contact(z_len, SR, s["zill_contact_ms"]) * level * s["tak_zill_ping"]
                out[start:start + z_len] += _bandpass_direct_zill(
                    z_force, tuning[j_idx], signs[j_idx], jf, jt60, jw,
                    s["doublet_cents"], s["loud_bright_db"], s["bright_pivot_hz"],
                    v_frac, choke_idx, s["head_choke_ms"], SR
                )
        elif pitch == 64:  # riqq_ka
            injection += stroke(n, SR, at, 1.2, level * s["ka_jingle_energy"])
            h_len = min(rem, round(.6 * SR))
            force = contact(h_len, SR, s["ka_contact_ms"]) * level
            out[start:start + h_len] += s["ka_head_gain"] * _modal_head_stroke(
                force, hf, ht60 * .85, ka_hw, 0., s["head_bend_ms"], choke_idx, s["head_choke_ms"], SR
            )
            if s["ka_zill_ping"] > 0.:
                j_idx = int(rng.integers(0, p["objects"]))
                z_len = min(rem, round(.45 * SR))
                z_force = contact(z_len, SR, s["zill_contact_ms"]) * level * s["ka_zill_ping"]
                out[start:start + z_len] += _bandpass_direct_zill(
                    z_force, tuning[j_idx], signs[j_idx], jf, jt60 * .85, jw,
                    s["doublet_cents"], s["loud_bright_db"], s["bright_pivot_hz"],
                    v_frac * .8, choke_idx, s["head_choke_ms"], SR
                )
        elif pitch == 65:  # riqq_slap (muted sak)
            injection += stroke(n, SR, at, s["slap_jingle_ms"], level * s["slap_jingle_energy"])
            h_len = min(rem, round(.45 * SR))
            force = contact(h_len, SR, s["slap_contact_ms"]) * level
            out[start:start + h_len] += s["slap_head_gain"] * _modal_head_stroke(
                force, hf, ht60 * s["slap_head_t60_scale"], slap_hw, 0., s["head_bend_ms"], -1, s["head_choke_ms"], SR
            )
            if s["slap_noise_gain"] > 0.:
                n_len = min(rem, round(.12 * SR))
                tt = np.arange(n_len) / SR
                env = np.exp(-tt / (s["slap_noise_ms"] / 1000.)) * (1. - np.exp(-tt / .00025))
                raw_n = rng.normal(size=n_len) * env
                r_bp = math.exp(-math.pi * s["slap_noise_hz"] / (s["slap_noise_q"] * SR))
                w_bp = 2. * math.pi * s["slap_noise_hz"] / SR
                slap_n = lfilter([1. - r_bp, 0., -(1. - r_bp)], [1., -2. * r_bp * math.cos(w_bp), r_bp * r_bp], raw_n)
                out[start:start + n_len] += s["slap_noise_gain"] * level * slap_n
        elif pitch == 66:  # riqq_jingle_hit (direct heavy brass zill strike)
            injection += stroke(n, SR, at, 1.5, level * s["zill_jingle_energy"])
            z_len = min(rem, round(1.5 * SR))
            z_force = contact(z_len, SR, s["zill_contact_ms"]) * level * s["zill_direct_gain"]
            j1 = int(rng.integers(0, p["objects"]))
            j2 = (j1 + 1) % p["objects"]
            zt60 = jt60 * s["zill_ring_scale"]
            out[start:start + z_len] += _bandpass_direct_zill(
                z_force, tuning[j1], signs[j1], jf, zt60, jw,
                s["doublet_cents"], s["loud_bright_db"], s["bright_pivot_hz"],
                v_frac, choke_idx, s["head_choke_ms"], SR
            )
            if p["objects"] > 1:
                out[start:start + z_len] += .35 * _bandpass_direct_zill(
                    z_force, tuning[j2], signs[j2], jf, zt60 * .85, jw,
                    s["doublet_cents"], s["loud_bright_db"], s["bright_pivot_hz"],
                    v_frac, choke_idx, s["head_choke_ms"], SR
                )
            if s["zill_head_gain"] > 0.:
                h_len = min(rem, round(.4 * SR))
                h_force = contact(h_len, SR, s["tak_contact_ms"]) * level
                out[start:start + h_len] += s["zill_head_gain"] * _modal_head_stroke(
                    h_force, hf, ht60 * .5, zill_hw, 0., s["head_bend_ms"], choke_idx, s["head_choke_ms"], SR
                )

    gamma0 = 1. / (2. * p["decay_ms"] / 1000.)
    brake = hand_brake_riqq(n, intervals)
    at_c, which_c, imp_c, spd_c = _collide_friction_vel(
        injection, brake, gamma0, p["friction"], p["rate"], *draws(e["seed"], track_id, n)
    )
    which_i = (which_c * p["objects"]).astype(np.int64)
    out += _bandpass_bank_riqq(
        n, at_c, which_i, imp_c, spd_c, tuning, signs, jf, jt60, jw,
        s["doublet_cents"], s["loud_bright_db"], s["bright_pivot_hz"], SR
    )
    total = np.zeros(n)
    np.add.at(total, at_c, imp_c)
    out += p["shell_gain"] * bandpass_modal(total, p["shell_frequencies"], p["shell_t60"], p["shell_weights"], SR)
    if s["head_buzz_gain"] > 0. and np.any(buzz_src):
        out += bandpass_modal(buzz_src, jf[:min(6, len(jf))], jt60[:min(6, len(jt60))] * .35, jw[:min(6, len(jw))] * .15, SR)
    return out


def particle_render(rows, seconds, c, track_id=0):
    if c["instrument"] == "tambourine" and "strokes" in c:
        return riqq_render(rows, seconds, c, track_id)
    e, p = c["engine"], c["particles"]
    n = round(seconds*SR)
    strokes, windows, contacts = hand_strokes(rows, c, track_id)
    injection = np.zeros(n)
    for at, energy, width in strokes:
        _add_stroke(injection, SR, at, width, energy)
    head = c.get("head")
    out = np.zeros(n)
    for at, pitch, level in contacts:
        if pitch == 61:
            _add_stroke(injection, SR, at, 2., level*head["jingle_energy"])
            start = round(at*SR)
            force = contact(n-start, SR, head["palm_ms"])*level
            out[start:] += head["gain"]*modal_signal(force, head["frequencies"], head["t60"], head["weights"], SR)
        else:
            _add_stroke(injection, SR, at, 1., level*head["tap_energy"])
    if c["instrument"] == "tambourine":
        gamma0 = 1./(2.*p["decay_ms"]/1000.)
        brake = hand_brake(n, windows, contacts, c["hand"]["arrest"])
        at, which, impulse = _collide_friction(injection, brake, gamma0, p["friction"], p["rate"], *draws(e["seed"], track_id, n))
    else:
        keep = math.exp(-1/(p["decay_ms"]*SR/1000))
        at, which, impulse = _collide(injection, keep, p["rest"], p["rate"], *draws(e["seed"], track_id, n))
    which = (which*p["objects"]).astype(np.int64)
    # Each jingle pair (or bead group) is its own object, tuned around the mean.
    obj_rng = np.random.default_rng(e["seed"])
    tuning = 2**(obj_rng.normal(0, p["spread_cents"], p["objects"])/1200)
    f, t60, w = (np.asarray(p[k], float) for k in ("frequencies", "t60", "weights"))
    if c["instrument"] == "tambourine":
        signs = np.where(obj_rng.random((p["objects"], len(f))) < .5, -1., 1.)
        out += _bandpass_bank(n, at, which, impulse, tuning, signs, f, t60, w, SR)
        total = np.zeros(n)
        np.add.at(total, at, impulse)
        out += p["shell_gain"]*bandpass_modal(total, p["shell_frequencies"], p["shell_t60"], p["shell_weights"], SR)
    else:
        out += _modal_bank(n, at, which, impulse, tuning, f, t60, w, SR)
        total = np.zeros(n)
        np.add.at(total, at, impulse)
        out += p["shell_gain"]*modal_signal(total, p["shell_frequencies"], p["shell_t60"], p["shell_weights"], SR)
    return out


def clap_render(rows, seconds, c, track_id=0):
    e, k = c["engine"], c["claps"]
    n = round(seconds*SR)
    out = np.zeros(n)
    people = np.random.default_rng(np.random.SeedSequence([e["seed"], track_id, 104729]))
    hands = k["frequency_hz"]*2**(people.normal(0, k["spread_cents"], k["clappers"])/1200)
    qs = k["q"]*np.exp(people.normal(0, k["q_spread"], k["clappers"]))
    bias = people.normal(0, k["timing_ms"]/1000, k["clappers"])
    loud = 10**(people.normal(0, k["level_db"], k["clappers"])/20)
    burst = round(k["burst_ms"]*SR/1000*6)
    for row in rows:
        rng = note_rng(e["seed"], track_id, row["time"], SR, row["pitch"])
        level = (row["velocity"]/127)**k["velocity_exponent"]/math.sqrt(k["clappers"])
        for person in range(k["clappers"]):
            # A clap is drawn whole and then placed, so the render's length never
            # changes it; a clapper who lands before the render starts loses the
            # front of their clap.
            start = round((row["time"]+bias[person]+rng.normal(0, k["timing_ms"]/3000))*SR)
            size = burst+round(.25*SR)
            t = np.arange(size)/SR
            # Air leaves the closing cavity in a few milliseconds.
            envelope = np.exp(-t/(k["burst_ms"]/1000))*(1-np.exp(-t/.0003))
            noise = rng.normal(size=size)*envelope
            f0 = hands[person]*2**(rng.normal(0, k["variation_cents"])/1200)
            q = qs[person]*math.exp(rng.normal(0, k["q_spread"]/2))
            r = math.exp(-math.pi*f0/(q*SR))
            w = 2*math.pi*f0/SR
            air = lfilter([1-r, 0, -(1-r)], [1, -2*r*math.cos(w), r*r], noise)
            # Skin meets skin through soft flesh: a pressure pulse (differentiated, so
            # little below a few hundred hertz) whose contact rolls off above slap_hz.
            # It is a source of its own, independent of the air leaving the cavity.
            a = math.exp(-2*math.pi*k["slap_hz"]/SR)
            skin = np.diff(rng.normal(size=size+1)*np.r_[envelope, 0.])
            slap = lfilter([(1-a)**2], [1, -2*a, a*a], skin)
            gain = level*loud[person]*10**(rng.normal(0, k["level_db"]/2)/20)
            clap = gain*(air+k["slap_gain"]*slap)
            lo, hi = max(0, start), min(n, start+size)
            if hi > lo:
                out[lo:hi] += clap[lo-start:hi-start]
    return out


def render(rows, seconds, config, track_id=0):
    c = config
    instrument = c["instrument"]
    if not math.isfinite(seconds) or not 0 < seconds <= 3600:
        raise ValueError("render duration must be finite and in (0, 3600]")
    keys = allowed_keys(c)
    for row in rows:
        if row["pitch"] not in keys or not 1 <= row["velocity"] <= 127:
            raise ValueError(f"{instrument} keys are {keys}, velocity 1–127")
        if not all(math.isfinite(row[k]) for k in ("time", "off")) or not 0 <= row["time"] < row["off"] <= seconds:
            raise ValueError(f"invalid {instrument} gesture {row}")
    y = (clap_render if instrument == "handclaps" else particle_render)(rows, seconds, c, track_id)
    # Static DC rejection only.
    y = lfilter([1, -1], [1, -math.exp(-2*math.pi*10/SR)], y)
    return y*c["engine"]["output_gain"]
