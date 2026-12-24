"""Struck steel bars: the glockenspiel and the celesta.

Each bar is a set of damped modes: its fundamental and a few partials, each
partial on a branch whose ratio to the fundamental changes smoothly along the
compass, between its lowest and highest pitch (a branch measured only in the
treble doesn't sound below it). A branch's ratio is its thin-bar ratio R lowered by a Timoshenko
factor 1/sqrt(1 + shear (f1/1 kHz)(R-1)), which flattens the upper partials of
short treble bars, and by a power law (f1/1 kHz)^-e for branches (such as
torsion) whose ratio falls as the bar shortens. Each branch's level relative to
the fundamental is a line in dB against the octave of f1 (never more than
3 dB above the fundamental), measured at the
recordings' dynamic (velocity 112); a softer stroke keeps the mallet on the bar
longer (width proportional to velocity^-hardness), which rolls off the
partials through the contact's spectrum, a low-pass of order `rolloff`. The fundamental
decays at sigma0 + a (f1/1 kHz)^p dB per second; each branch at its own
rate times (f1/1 kHz)^q. The mallet or the celesta's action adds a short noise click.

A celesta's damper stops a bar once its key is up and the sustain pedal (CC64)
is up; a glockenspiel has none (release_s = 0) and rings on.

Mono, fixed gain, no normalization.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.signal import lfilter

from .mallorca_percussion import modal_signal
from .note_random import note_rng
from soundbench.scripts.paths import preset_path, read_preset

SR = 48000
REFERENCE_VELOCITY = 112
COMPASS = {"glockenspiel": (72, 112), "celesta": (60, 108)}
SCHEMA = {
    "engine": {"sample_rate", "seed", "tail_seconds", "output_gain"},
    "bar": {"tuning_cents", "shear", "ratios", "ratio_exponents", "levels_db", "level_slopes_db",
            "decays_db", "decay_slopes", "lowest", "highest", "fundamental_sigma0", "fundamental_decay",
            "fundamental_exponent"},
    "mallet": {"contact_ms", "hardness", "rolloff", "velocity_exponent", "click_db", "click_ms", "click_hz"},
    "damper": {"release_s"},
}
BRANCH_KEYS = ("ratios", "ratio_exponents", "levels_db", "level_slopes_db", "decays_db", "decay_slopes", "lowest", "highest")


def load_config(instrument, path=None):
    c = read_preset(path or preset_path(instrument))
    if c.get("instrument") != instrument or instrument not in COMPASS:
        raise ValueError("preset instrument does not match model")
    if set(c) - {"instrument"} != set(SCHEMA) or any(set(c[s]) != keys for s, keys in SCHEMA.items()):
        raise ValueError(f"unexpected {instrument} preset schema")
    e, b, m = c["engine"], c["bar"], c["mallet"]
    if e["sample_rate"] != SR or type(e["seed"]) is not int or not 0 < e["output_gain"] <= 4 or not .5 <= e["tail_seconds"] <= 12:
        raise ValueError("invalid engine parameters")
    branches = [np.asarray(b[k], float) for k in BRANCH_KEYS]
    if any(a.ndim != 1 or len(a) != len(branches[0]) or not np.all(np.isfinite(a)) for a in branches) or np.any(branches[0] <= 1):
        raise ValueError("bar branches need equal-length finite lists, ratios above 1")
    if np.any(branches[4] <= 0):
        raise ValueError("bar.decays_db must be positive")
    for k in ("shear", "fundamental_sigma0", "fundamental_decay"):
        if not math.isfinite(b[k]) or b[k] < 0:
            raise ValueError(f"bar.{k} must be finite and nonnegative")
    if not .02 <= m["contact_ms"] <= 5 or not 0 <= m["hardness"] <= 1 or not 1 <= m["rolloff"] <= 8 or m["click_ms"] <= 0 or not 100 <= m["click_hz"] <= 20000:
        raise ValueError("invalid mallet")
    if c["damper"]["release_s"] < 0:
        raise ValueError("invalid damper")
    return c


def contact_spectrum(f, width_ms, order):
    """Smooth magnitude of a contact pulse of the given width: flat, then a roll-off of the given order."""
    return 1/np.sqrt(1+(np.asarray(f)*width_ms/1000*1.6)**(2*order))


def contact_width(velocity, m):
    return m["contact_ms"]*(velocity/REFERENCE_VELOCITY)**(-m["hardness"])


def partials(pitch, c, velocity=REFERENCE_VELOCITY):
    """(frequencies Hz, t60 seconds, amplitudes) of one bar's modes, fundamental first."""
    b, m = c["bar"], c["mallet"]
    rng = note_rng(c["engine"]["seed"], 0, 0., SR, pitch)
    f1 = 440*2**((pitch-69)/12 + rng.normal(0, b["tuning_cents"])/1200)
    x = f1/1000
    R, e, level, slope, decay, decay_slope, lowest, highest = (np.asarray(b[k], float) for k in BRANCH_KEYS)
    here = (lowest <= pitch) & (pitch <= highest)
    R, e, level, slope, decay, decay_slope = R[here], e[here], level[here], slope[here], decay[here], decay_slope[here]
    ratio = R*x**(-e)/np.sqrt(1+b["shear"]*x*(R-1))
    f = f1*np.r_[1., ratio]
    db = np.r_[0., np.minimum(level+slope*math.log2(x), 3.)]
    # The recordings fix each partial's level at the reference stroke; another
    # velocity changes the contact's spectrum relative to it.
    db += 20*np.log10(contact_spectrum(f, contact_width(velocity, m), m["rolloff"])/contact_spectrum(f, m["contact_ms"], m["rolloff"]))
    fundamental = b["fundamental_sigma0"]+b["fundamental_decay"]*x**b["fundamental_exponent"]
    # No partial outlasts the fundamental.
    sigma = np.r_[fundamental, np.maximum(decay*x**decay_slope, fundamental)]
    return f, 60/sigma, 10**(db/20)


def strike(pitch, velocity, n, c, rng):
    """One struck bar, undamped, n samples long."""
    m = c["mallet"]
    f, t60, amp = partials(pitch, c, velocity)
    keep = f < .45*SR
    force = np.zeros(n)
    force[0] = 1.
    y = modal_signal(force, f[keep], t60[keep], amp[keep], SR)
    # The click: noise through a one-pole low-pass, decaying in click_ms.
    k = min(n, round(m["click_ms"]/1000*SR*8))
    t = np.arange(k)/SR
    a = math.exp(-2*math.pi*m["click_hz"]*(velocity/REFERENCE_VELOCITY)/SR)
    click = lfilter([1-a], [1, -a], rng.normal(size=k))*np.exp(-t/(m["click_ms"]/1000))
    y[:k] += 10**(m["click_db"]/20)*click*math.sqrt(m["click_hz"]/SR)
    return y*(velocity/REFERENCE_VELOCITY)**m["velocity_exponent"]


def damper_times(rows, controls, seconds):
    """When each strike's damper falls.

    A key has one damper. It falls once the key is up and the sustain pedal
    (CC64) is up: at the strike's note-off, or later when the pedal lifts or
    when a later strike of the same key, held at that moment, is released.
    Events at one instant keep their order: a row's "on_seq" and "off_seq" and a
    control's optional fourth element place them in the MIDI stream; without
    them a note-off comes before a pedal change and a pedal change before an
    onset at the same time, as in a MIDI file written from a note list.
    """
    # Event keys (time, place in the track, place in `controls`).
    pedal = sorted(((t, cc_seq[0] if cc_seq else 1, i), v >= 64) for i, (t, cc, v, *cc_seq) in enumerate(controls) if cc == 64)

    def down_at(key):
        state = False
        for k, s in pedal:
            if k <= key:
                state = s
        return state

    def onset(row):
        return (row["time"], row.get("on_seq", 2), -1)

    def release(row):
        return (row["off"], row.get("off_seq", 0), -1)

    falls = []
    for row in rows:
        key = release(row)
        while True:
            if down_at(key):
                lift = next((k for k, s in pedal if k > key and not s), None)
                if lift is None:
                    key = (seconds,)
                    break
                key = lift
                continue
            holders = [r for r in rows if r is not row and r["pitch"] == row["pitch"] and onset(r) <= key < release(r)]
            if not holders:
                break
            key = min(release(r) for r in holders)
        falls.append(key[0])
    return falls


def render(rows, seconds, config, controls=(), track_id=0):
    c = config
    instrument, e = c["instrument"], c["engine"]
    low, high = COMPASS[instrument]
    if not math.isfinite(seconds) or not 0 < seconds <= 3600:
        raise ValueError("render duration must be finite and in (0, 3600]")
    for row in rows:
        if not low <= row["pitch"] <= high or not 1 <= row["velocity"] <= 127:
            raise ValueError(f"{instrument} sounds MIDI {low}–{high}, velocity 1–127")
        if not all(math.isfinite(row[k]) for k in ("time", "off")) or not 0 <= row["time"] < row["off"] <= seconds:
            raise ValueError(f"invalid {instrument} note {row}")
    n = round(seconds*SR)
    out = np.zeros(n)
    release = c["damper"]["release_s"]
    for row, fall in zip(rows, damper_times(rows, controls, seconds)):
        start = round(row["time"]*SR)
        _, t60, _ = partials(row["pitch"], c, row["velocity"])
        ring = 1.5*t60.max() if release == 0 else min(1.5*t60.max(), fall-row["time"]+1.5*release)
        length = min(n-start, round(ring*SR)+1)
        rng = note_rng(e["seed"], track_id, row["time"], SR, row["pitch"])
        y = strike(row["pitch"], row["velocity"], length, c, rng)
        if release > 0:
            t = np.arange(length)/SR
            y *= np.exp(-math.log(1000)*np.maximum(t-(fall-row["time"]), 0)/release)
        out[start:start+length] += y
    # The render's last quarter second fades out.
    fade = min(n, round(.25*SR))
    out[n-fade:] *= np.linspace(1, 0, fade)
    return out*e["output_gain"]
