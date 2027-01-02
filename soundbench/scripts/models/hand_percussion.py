"""Hand percussion: Latin (bongos, congas, claves, cowbell, guiro) and
Cairo/Nubian (tar, duff, dohola, darbuka, sagat) kits.

Each key is one stroke on one instrument, sounded by `drums.measured_stroke`:
ringing modes (up to 16 kHz for brass finger cymbals) with optional per-mode
tension pitch-bend and nonlinear bloom, plus half-octave noise bands fitted to
recorded strokes, both growing with strike force at measured rates. A key may
retune its stroke. Strokes in one `choke` group share a head, bell or cymbal
pair: a new stroke stops the ringing of the last over its `choke_ms` (or the
engine's `release_ms`), so muted slaps and closed cymbals damp sharply while
open re-strikes overlap gently (asymmetric choke idea from Anomaly
`blood-sound`, MIT).

A key with `damp_t60` rings free only while its note is held; at note-off the
player's fingers close on the metal and it dies with that decay time.

A key with `notches` is a scrape: the stick crosses that many ridges while the
note is held, each ridge one light stroke, gathering speed and weight toward
the end. A scrape too short to cross them all at `max_ticks_per_s` crosses part.

A key with `roll_hz` is a held finger roll: alternating primary and secondary
strokes (`stroke` and `roll_alt_stroke`) with natural hand timing, velocity
swell, and per-tap self-damping for as long as the note is held.

Mono, fixed gain, no normalization.
"""
from __future__ import annotations

import math

import numpy as np

from .drums import measured_stroke
from .note_random import note_rng
from soundbench.scripts.paths import preset_path, read_preset

SR = 48000
INSTRUMENT = "hand-percussion"
ENGINE = {"sample_rate", "seed", "tail_seconds", "output_gain", "velocity_exponent", "release_ms"}
KEY = {"stroke", "gain_db", "tune", "choke"}
KEY_OPTIONAL = {"choke_ms", "damp_t60"}
SCRAPE = {"notches", "max_ticks_per_s", "rise_db", "scatter_db"}
ROLL = {"roll_hz", "roll_alt_stroke", "roll_alt_db", "roll_level_db", "roll_arch_db", "roll_jitter"}
STROKE = {"tune", "modes_hz", "modes_t60", "modes_db", "modes_growth", "modes_phase", "bend_cents", "scatter_db",
          "bands_db", "bands_growth", "bands_fast_ms", "bands_slow_ms", "bands_slow_share"}
STROKE_OPTIONAL = {"modes_bend_w", "bend_ms", "attack_ms", "bloom_depth", "bloom_ms"}


def load_config(instrument, path=None):
    c = read_preset(path or preset_path(INSTRUMENT))
    if instrument != INSTRUMENT or c.get("instrument") != INSTRUMENT:
        raise ValueError("preset instrument does not match model")
    if set(c) != {"instrument", "engine", "keys", "strokes"} or set(c["engine"]) != ENGINE:
        raise ValueError("unexpected hand-percussion preset schema")
    for name, m in c["strokes"].items():
        extra_s = set(m) - STROKE
        if not STROKE <= set(m) or not extra_s <= STROKE_OPTIONAL:
            raise ValueError(f"invalid stroke {name}")
        if not all(np.all(np.isfinite(np.asarray(v, float))) for v in m.values()):
            raise ValueError(f"non-finite parameter in stroke {name}")
        n_modes = len(m["modes_hz"])
        if n_modes == 0 or any(len(m[k]) != n_modes for k in ("modes_t60", "modes_db", "modes_growth", "modes_phase")):
            raise ValueError(f"mismatched modal arrays in stroke {name}")
        if "modes_bend_w" in m and len(m["modes_bend_w"]) != n_modes:
            raise ValueError(f"mismatched modes_bend_w in stroke {name}")
        if "bend_ms" in m and not 0.5 <= float(m["bend_ms"]) <= 2000:
            raise ValueError(f"invalid bend_ms in stroke {name}")
        if "attack_ms" in m and not 0.05 <= float(m["attack_ms"]) <= 30:
            raise ValueError(f"invalid attack_ms in stroke {name}")
        if "bloom_depth" in m and not 0 <= float(m["bloom_depth"]) <= 0.95:
            raise ValueError(f"invalid bloom_depth in stroke {name}")
        if "bloom_ms" in m and not 0.5 <= float(m["bloom_ms"]) <= 500:
            raise ValueError(f"invalid bloom_ms in stroke {name}")
    for key, k in c["keys"].items():
        extra = set(k) - KEY - KEY_OPTIONAL
        if not key.isdigit() or not KEY <= set(k) or extra not in (set(), SCRAPE, ROLL) or k["stroke"] not in c["strokes"]:
            raise ValueError(f"invalid key {key}")
        if "choke_ms" in k and not 2.0 <= float(k["choke_ms"]) <= 300.0:
            raise ValueError(f"invalid choke_ms on key {key}")
        if "damp_t60" in k and not .02 <= float(k["damp_t60"]) <= 5:
            raise ValueError(f"invalid damp_t60 on key {key}")
        if "roll_hz" in k:
            if k["roll_alt_stroke"] not in c["strokes"] or not 4.0 <= float(k["roll_hz"]) <= 45.0 or not 0.0 <= float(k["roll_jitter"]) <= 0.35:
                raise ValueError(f"invalid roll parameters on key {key}")
    e = c["engine"]
    if e["sample_rate"] != SR or type(e["seed"]) is not int or not 0 < e["output_gain"] <= 50 or not .3 <= e["tail_seconds"] <= 10:
        raise ValueError("invalid engine parameters")
    return c


def scrape(m, k, strength, held, rng):
    """One pull of the stick across the ridges."""
    ticks = max(2, min(k["notches"], round(held*k["max_ticks_per_s"])))
    place = np.arange(ticks)/(ticks-1)
    at = held*(1.35*place-.35*place**2)+rng.normal(0, .04*held/ticks, ticks)
    level = k["rise_db"]*(place-1)*min(1, held/.3)+rng.normal(0, k["scatter_db"], ticks)
    size = int(.35*SR)
    max_t = max(held+.1, float(np.max(at))+.01) if len(at) else held+.1
    y = np.zeros(int(math.ceil(max_t*SR))+size)
    for t, db in zip(at, level):
        i = max(0, int(t*SR))
        y[i:i+size] += measured_stroke(m, strength*10**(db/20), size, SR, rng, k["tune"]*m["tune"])
    return y


def roll(c, k, strength, held, rng, stroke_len):
    """Alternating rapid finger/edge roll for the held duration of a note."""
    primary = c["strokes"][k["stroke"]]
    alt = c["strokes"][k["roll_alt_stroke"]]
    rate = float(k["roll_hz"]) * (0.88 + 0.22 * min(strength, 1.3))
    count = max(2, int(round(held * rate)))
    dt = held / count
    at = np.arange(count, dtype=float) * dt
    # Subtle R-L hand asymmetry + organic micro-timing jitter, kept monotonic.
    at[1::2] += 0.03 * dt
    if count > 2:
        at[1:] += rng.normal(0.0, float(k["roll_jitter"]) * dt, count - 1)
    min_step = max(0.014, 0.45 * dt)
    for j in range(1, count):
        if at[j] < at[j - 1] + min_step:
            at[j] = at[j - 1] + min_step
    if at[-1] > held:
        at *= held / max(at[-1], 1e-6)
    place = np.arange(count, dtype=float) / max(1, count - 1)
    arch = float(k["roll_arch_db"]) * (place - 1.0) * min(1.0, held / 0.25)
    tap_fade = max(1, int(0.028 * SR))
    short_len = min(stroke_len, int(0.45 * SR))
    y = np.zeros(int(math.ceil((held + 0.05) * SR)) + stroke_len)
    for j, t_tap in enumerate(at):
        is_alt = (j % 2) == 1
        m_tap = alt if is_alt else primary
        accent_db = 0.8 if (j % 4 == 0 and j > 0) else 0.0
        alt_db = float(k["roll_alt_db"]) if is_alt else 0.0
        db = float(k["roll_level_db"]) + arch[j] + alt_db + accent_db + rng.normal(0.0, 1.1)
        tap_strength = strength * 10.0 ** (db / 20.0)
        tap_tune = k["tune"] * m_tap["tune"] * (2.0 ** (rng.normal(0.0, 6.0) / 1200.0))
        seg_len = stroke_len if j == count - 1 else short_len
        tap = measured_stroke(m_tap, tap_strength, seg_len, SR, rng, tap_tune)
        if j < count - 1:
            cut = max(1, int((at[j + 1] - t_tap) * SR))
            if cut < len(tap):
                tap = tap[:cut + tap_fade]
                nf = len(tap) - cut
                tap[cut:] *= np.cos(np.linspace(0.0, np.pi / 2.0, nf)) ** 2
        else:
            taper = min(SR // 5, len(tap) // 5)
            tap[-taper:] *= np.linspace(1.0, 0.0, taper)
        i0 = max(0, int(round(t_tap * SR)))
        n_add = min(len(tap), len(y) - i0)
        if n_add > 0:
            y[i0:i0 + n_add] += tap[:n_add]
    return y


def render(rows, seconds, c, track_id=0):
    e = c["engine"]
    out = np.zeros(math.ceil(seconds*SR))
    rows = sorted(rows, key=lambda r: r["time"])
    keys = {int(k): v for k, v in c["keys"].items()}
    default_fade = int(e["release_ms"]*SR/1000)
    stroke_len = max(SR, round(e["tail_seconds"]*SR))
    taper = min(SR//5, stroke_len//5)
    for i, row in enumerate(rows):
        if row["pitch"] not in keys:
            raise ValueError(f"hand-percussion has no key {row['pitch']}")
        k = keys[row["pitch"]]
        m = c["strokes"][k["stroke"]]
        rng = note_rng(e["seed"], track_id, row["time"], SR, stream=row["pitch"])
        strength = (row["velocity"]/127)**e["velocity_exponent"]
        if "notches" in k:
            y = scrape(m, k, strength, max(.03, row["off"]-row["time"]), rng)
        elif "roll_hz" in k:
            y = roll(c, k, strength, max(.04, row["off"]-row["time"]), rng, stroke_len)
        else:
            y = measured_stroke(m, strength, stroke_len, SR, rng, k["tune"]*m["tune"])
            y[-taper:] *= np.linspace(1, 0, taper)
            if "damp_t60" in k:
                held = min(len(y), int((row["off"]-row["time"])*SR))
                y[held:] *= 10.0**(-3*np.arange(len(y)-held)/(SR*k["damp_t60"]))
        if k["choke"]:
            nxt = next((r for r in rows[i+1:] if r["time"] > row["time"] and keys.get(r["pitch"], {}).get("choke") == k["choke"]), None)
            if nxt is not None and (cut := int((nxt["time"]-row["time"])*SR)) < len(y):
                nk = keys[nxt["pitch"]]
                fade = max(1, int(float(nk["choke_ms"])*SR/1000)) if "choke_ms" in nk else default_fade
                y = y[:cut+fade]
                n = len(y)-cut
                y[cut:] *= np.cos(np.linspace(0, np.pi/2, n))**2
        at = round(row["time"]*SR)
        n = min(len(y), len(out)-at)
        if n > 0:
            out[at:at+n] += y[:n]*10**(k["gain_db"]/20)*e["output_gain"]
    return out
