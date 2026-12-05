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
# 60 shake, 61 palm on the head, 62 roll (held), 63 fingertip tap.
KEYS = {"tambourine": (60, 61, 62, 63), "shaker": (60, 62), "handclaps": (60,)}
ENGINE = {"sample_rate", "seed", "tail_seconds", "output_gain"}
HAND = {"stroke_ms", "pull_level", "pull_ms", "timing_ms", "level_db", "roll_hz", "roll_level", "velocity_exponent"}
TAMBOURINE_HAND = HAND | {"arrest"}
PARTICLES = {"objects", "rate", "decay_ms", "rest", "spread_cents", "frequencies", "t60", "weights",
             "shell_frequencies", "shell_t60", "shell_weights", "shell_gain"}
TAMBOURINE_PARTICLES = (PARTICLES - {"rest"}) | {"friction"}
HEAD = {"frequencies", "t60", "weights", "palm_ms", "gain", "jingle_energy", "tap_energy", "velocity_exponent"}
CLAPS = {"clappers", "frequency_hz", "spread_cents", "variation_cents", "q", "q_spread",
         "burst_ms", "slap_gain", "slap_hz", "timing_ms", "level_db", "velocity_exponent"}
SCHEMA = {"tambourine": {"engine": ENGINE, "hand": TAMBOURINE_HAND, "particles": TAMBOURINE_PARTICLES, "head": HEAD},
          "shaker": {"engine": ENGINE, "hand": HAND, "particles": PARTICLES},
          "handclaps": {"engine": ENGINE, "claps": CLAPS}}


def load_config(instrument, path=None):
    c = read_preset(path or preset_path(instrument))
    if c.get("instrument") != instrument or instrument not in INSTRUMENTS:
        raise ValueError("preset instrument does not match model")
    schema = SCHEMA[instrument]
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
def _bandpass_bank(n, at, which, impulse, tuning, signs, frequencies, t60, weights, sr):
    """Two-zero bandpass modal bank (zeros at DC and Nyquist) over tuned objects.

    Each mode's resonant peak gain equals modal_signal's 1/(2*(1-r)), while
    low frequencies roll off cleanly instead of leaving a DC pedestal. Per-object
    modal signs (±1) keep off-resonance tails incoherent across plate modes.
    """
    out = np.zeros(n)
    force = np.zeros(n)
    n_ev = len(at)
    for j in range(len(tuning)):
        has_any = False
        for k in range(n_ev):
            if which[k] == j:
                force[at[k]] += impulse[k]
                has_any = True
        if has_any:
            tj = tuning[j]
            for m in range(len(frequencies)):
                f = frequencies[m]*tj
                if f >= .45*sr:
                    continue
                r = math.exp(-math.log(1000.)/(t60[m]*sr))
                w = 2.*math.pi*f/sr
                a1 = 2.*r*math.cos(w)
                a2 = r*r
                gain = .5*weights[m]*signs[j, m]
                y1 = 0.
                y2 = 0.
                x1 = 0.
                x2 = 0.
                for i in range(n):
                    x0 = force[i]
                    if x0 != 0. or x1 != 0. or x2 != 0. or y1 != 0. or y2 != 0.:
                        y0 = gain*(x0-x2)+a1*y1-a2*y2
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
                    force[at[k]] = 0.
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


def stroke(n, sr, at, width_ms, energy):
    """Raised-cosine energy injection centred on `at` seconds, summing to `energy`.

    A stroke too close to the start of the render to be centred starts at zero."""
    width = max(2, round(width_ms*sr/1000))
    start = max(0, round(at*sr)-width//2)
    pulse = np.sin(np.pi*(np.arange(width)+.5)/width)**2
    out = np.zeros(n)
    a, b = max(0, start), min(n, start+width)
    if b > a:
        out[a:b] = pulse[a-start:b-start]*energy/pulse.sum()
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


def particle_render(rows, seconds, c, track_id=0):
    e, p = c["engine"], c["particles"]
    n = round(seconds*SR)
    strokes, windows, contacts = hand_strokes(rows, c, track_id)
    injection = np.zeros(n)
    for at, energy, width in strokes:
        injection += stroke(n, SR, at, width, energy)
    head = c.get("head")
    out = np.zeros(n)
    for at, pitch, level in contacts:
        if pitch == 61:
            injection += stroke(n, SR, at, 2., level*head["jingle_energy"])
            start = round(at*SR)
            force = contact(n-start, SR, head["palm_ms"])*level
            out[start:] += head["gain"]*modal_signal(force, head["frequencies"], head["t60"], head["weights"], SR)
        else:
            injection += stroke(n, SR, at, 1., level*head["tap_energy"])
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
        for j in range(p["objects"]):
            mine = which == j
            if mine.any():
                force = np.zeros(n)
                np.add.at(force, at[mine], impulse[mine])
                keep = f*tuning[j] < .45*SR
                out += modal_signal(force, f[keep]*tuning[j], t60[keep], w[keep], SR)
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
    for row in rows:
        if row["pitch"] not in KEYS[instrument] or not 1 <= row["velocity"] <= 127:
            raise ValueError(f"{instrument} keys are {KEYS[instrument]}, velocity 1–127")
        if not all(math.isfinite(row[k]) for k in ("time", "off")) or not 0 <= row["time"] < row["off"] <= seconds:
            raise ValueError(f"invalid {instrument} gesture {row}")
    y = (clap_render if instrument == "handclaps" else particle_render)(rows, seconds, c, track_id)
    # Static DC rejection only.
    y = lfilter([1, -1], [1, -math.exp(-2*math.pi*10/SR)], y)
    return y*c["engine"]["output_gain"]
