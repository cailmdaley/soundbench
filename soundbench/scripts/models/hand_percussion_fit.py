"""Measure the `hand-percussion` kit from recorded single strokes.

    uv run python -m soundbench.scripts.models.hand_percussion_fit VCSL_CHECKOUT > strokes.toml

Each stroke of the kit is measured by `drum_fit.fit`: shared ringing modes and
half-octave noise bands, each growing with the stroke at its own rate. Skins
ring below 1 kHz; claves, bells and the guiro's gourd are measured up to 7 kHz
over a shorter window. With five or more recordings, every third by level is
held out. The errors go to standard error. The guiro's `ticks_per_s` is read
from the spacing of the level peaks in its fast scrape.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from .drum_fit import SR, error, fit, level, stroke, toml
from .drums import measured_stroke

SKIN = dict(count=14)
HARD = dict(count=16, low_sr=16000, top_hz=7000, fastest=300, window=.16)
DRUMS, STRUCK = "Membranophones/Struck Membranophones/", "Idiophones/Struck Idiophones/"
STROKES = {
    "bongo_high_open": (DRUMS+"Bongos/BongoH_Hit1_*.wav", SKIN),
    "bongo_high_muted": (DRUMS+"Bongos/BongoH_HitMuted1_*.wav", SKIN),
    "bongo_low_open": (DRUMS+"Bongos/BongoL_Hit1_*.wav", SKIN),
    "bongo_low_muted": (DRUMS+"Bongos/BongoL_HitMuted2_*.wav", SKIN),
    "quinto_open": (DRUMS+"Conga/Quinto_HitN_*.wav", SKIN),
    "quinto_muted": (DRUMS+"Conga/Quinto_HitFM1_*.wav", SKIN),
    "conga_open": (DRUMS+"Conga/Conga_HitN_*.wav", SKIN),
    "conga_muted": (DRUMS+"Conga/Conga_HitFM_*.wav", SKIN),
    "tumba_open": (DRUMS+"Conga/Tumba_HitN_v[234]_*.wav", SKIN),
    "claves": (STRUCK+"Claves/Claves2_Hit_*.wav", HARD),
    "cowbell_mouth": (STRUCK+"Cowbells/Cowbell2_Normal_*.wav", HARD),
    "cowbell_neck": (STRUCK+"Cowbells/Cowbell1_Normal_*.wav", HARD),
    "guiro": (STRUCK+"Guiro/Guiro_Hit_*.wav", HARD),
}
SCRAPE = STRUCK+"Guiro/Guiro_Fast_rr1_Mid.wav"


def tick_rate(path):
    """Ticks per second of a scrape, from the autocorrelation of its level."""
    x, sr = sf.read(path, always_2d=True)
    e = np.abs(sosfiltfilt(butter(4, 1200, "highpass", fs=sr, output="sos"), x.mean(1)))
    e = sosfiltfilt(butter(4, 350, "lowpass", fs=sr, output="sos"), e)[int(.04*sr):int(.2*sr)]
    e = sosfiltfilt(butter(2, 40, "highpass", fs=sr, output="sos"), e)
    r = np.correlate(e, e, "full")[len(e)-1:]
    lags = np.arange(int(sr/300), int(sr/50))
    return sr/lags[np.argmax(r[lags])]


def measure(paths, options):
    strokes = sorted((stroke(p) for p in paths), key=level)
    held = [x for i, x in enumerate(strokes) if len(strokes) >= 5 and i % 3 == 1]
    train = [x for i, x in enumerate(strokes) if len(strokes) < 5 or i % 3 != 1]
    top = level(train[-1])
    d = fit(train, **options)
    errors = [np.mean([error(x/10**(top/20), measured_stroke(d, 10**((level(x)-top)/20), SR, SR, np.random.default_rng(i)))
                       for i, x in enumerate(group)]) if group else float("nan") for group in (train, held)]
    return d, errors, len(train), len(held)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("library", type=Path)
    root = p.parse_args().library
    for name, (pattern, options) in STROKES.items():
        paths = sorted(root.glob(pattern))
        if not paths:
            raise SystemExit(f"no recordings match {pattern}")
        d, (trained, unseen), n, m = measure(paths, options)
        print(f"{name}: {trained:.1f} dB per band over {n} trained, {unseen:.1f} over {m} held out", file=sys.stderr)
        print(toml(name, d)+"\n")
    print(f"guiro ticks per second: {tick_rate(root/SCRAPE):.0f}", file=sys.stderr)


if __name__ == "__main__":
    main()
