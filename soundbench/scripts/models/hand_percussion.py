"""Latin hand percussion: bongos, congas, claves, cowbell and guiro.

Each key is one stroke on one instrument, sounded by `drums.measured_stroke`:
ringing modes and half-octave noise bands measured from recorded strokes by
`hand_percussion_fit.py`, both growing with the stroke at measured rates. A key
may retune its stroke. Strokes in one `choke` group share a head or a bell: a
new one stops the ringing of the last, as a hand landing on the skin does.

A key with `notches` is a scrape: the stick crosses that many ridges while the
note is held, each ridge one light stroke, gathering speed and weight toward
the end. A scrape too short to cross them all at `max_ticks_per_s` crosses part.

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
SCRAPE = {"notches", "max_ticks_per_s", "rise_db", "scatter_db"}
STROKE = {"tune", "modes_hz", "modes_t60", "modes_db", "modes_growth", "modes_phase", "bend_cents", "scatter_db",
          "bands_db", "bands_growth", "bands_fast_ms", "bands_slow_ms", "bands_slow_share"}


def load_config(instrument, path=None):
    c = read_preset(path or preset_path(INSTRUMENT))
    if instrument != INSTRUMENT or c.get("instrument") != INSTRUMENT:
        raise ValueError("preset instrument does not match model")
    if set(c) != {"instrument", "engine", "keys", "strokes"} or set(c["engine"]) != ENGINE:
        raise ValueError("unexpected hand-percussion preset schema")
    for name, m in c["strokes"].items():
        if set(m) != STROKE or not all(np.all(np.isfinite(np.asarray(v, float))) for v in m.values()):
            raise ValueError(f"invalid stroke {name}")
    for key, k in c["keys"].items():
        if not key.isdigit() or not KEY <= set(k) or set(k)-KEY not in (set(), SCRAPE) or k["stroke"] not in c["strokes"]:
            raise ValueError(f"invalid key {key}")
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
    y = np.zeros(int((held+.1)*SR)+size)
    for t, db in zip(at, level):
        i = max(0, int(t*SR))
        y[i:i+size] += measured_stroke(m, strength*10**(db/20), size, SR, rng, k["tune"]*m["tune"])
    return y


def render(rows, seconds, c, track_id=0):
    e = c["engine"]
    out = np.zeros(math.ceil(seconds*SR))
    rows = sorted(rows, key=lambda r: r["time"])
    keys = {int(k): v for k, v in c["keys"].items()}
    fade = int(e["release_ms"]*SR/1000)
    for i, row in enumerate(rows):
        if row["pitch"] not in keys:
            raise ValueError(f"hand-percussion has no key {row['pitch']}")
        k = keys[row["pitch"]]
        m = c["strokes"][k["stroke"]]
        rng = note_rng(e["seed"], track_id, row["time"], SR, stream=row["pitch"])
        strength = (row["velocity"]/127)**e["velocity_exponent"]
        if "notches" in k:
            y = scrape(m, k, strength, max(.03, row["off"]-row["time"]), rng)
        else:
            y = measured_stroke(m, strength, SR, SR, rng, k["tune"]*m["tune"])
            y[-SR//5:] *= np.linspace(1, 0, SR//5)
        if k["choke"]:
            stop = next((r["time"] for r in rows[i+1:] if r["time"] > row["time"] and keys.get(r["pitch"], {}).get("choke") == k["choke"]), None)
            if stop is not None and (cut := int((stop-row["time"])*SR)) < len(y):
                y = y[:cut+fade]
                n = len(y)-cut
                y[cut:] *= np.cos(np.linspace(0, np.pi/2, n))**2
        at = round(row["time"]*SR)
        n = min(len(y), len(out)-at)
        if n > 0:
            out[at:at+n] += y[:n]*10**(k["gain_db"]/20)*e["output_gain"]
    return out
