"""Fit the electric bass to directly recorded notes of a Squier Jazz Bass (CC0).

    git clone --depth 1 https://github.com/sfzinstruments/karoryfer.growlybass references/audio/fit/growlybass
    uv run python -m soundbench.scripts.models.string_fit.bass \\
        --recordings references/audio/fit/growlybass --out build/string-fit/bass

Growlybass is roundwound, fingered and recorded direct with both pickups and
every knob full up, so nothing but the string, finger and pickups shapes it.
About half of its files were pitch-corrected by resynthesis, which leaves their
partials exactly harmonic; those are left out. The stretch of the other files'
partials also says which string each was played on, since the stiffness of a
string grows by a fixed ratio at every fret.
"""
import argparse
import math
from pathlib import Path
import re
import numpy as np
from soundbench.scripts.models import electric_bass as eb
from soundbench.scripts.paths import preset_path
from soundbench.scripts.models.string_fit import fit
from soundbench.scripts.models.string_fit.partials import NOTES, load, measure

FORCE = {"pp": 0, "p": 1, "f": 2, "ff": 3}
NATURAL = 4e-5   # stiffness below this marks a resynthesized file
# Stiffness of each open string, high to low, read from the natural files.
OPEN_STIFFNESS = (2.45e-5, 3.6e-5, 5.4e-5, 7.7e-5)
# The dips in the notes' partials fall at the same distances along the string on
# every pitch, and place the two pickups 2.6 and 6.2 inches from the bridge, a
# Jazz Bass's 3.6-inch spacing. Their ranges stay near that. The finger leaves
# hardly any dips of its own, so how deep they are is fitted with its place.
KIND = fit.Instrument(
    open_midi=[43, 38, 33, 28], pickups=2, dynamics=4, held=(30, 45, 51, 57),
    knots=[40.0, 100.0, 200.0, 400.0, 800.0, 1600.0, 3200.0, 6400.0, 24000.0],
    space={
        "softest": (.15, .7, False),
        "position": (.05, .2, False), "pluck_comb": (0, 1, False), "pluck_ms": (.05, 6, True), "lowpass_hz": (300, 12000, True),
        "velocity_corner_exponent": (0, 3, False), "velocity_exponent": (.3, 3, False),
        "pickup_1": (.07, .085, False), "pickup_2": (.175, .19, False), "weight_1": (.4, 2, True),
        "aperture": (.004, .06, True), "resonant_hz": (1500, 13000, True), "resonant_q": (.45, 4, True),
    })


def recorded(folder):
    notes = []
    for path in sorted((Path(folder)/"sustain").glob("*.wav")):
        name, octave, dynamic = re.match(r"([a-g]b?)(\d)_(\w+)_rr\d", path.name).groups()
        pitch = 12*int(octave)+NOTES[name]
        if pitch < min(KIND.open_midi):
            continue
        m = measure(load(path), fit.hertz(pitch))
        if m["stiffness"] < NATURAL:
            continue
        reach = [s for s in range(4) if 0 <= pitch-KIND.open_midi[s] <= 24]
        string = min(reach, key=lambda s: abs(math.log(m["stiffness"]/(OPEN_STIFFNESS[s]*2**((pitch-KIND.open_midi[s])/6)))))
        notes.append(dict(m, pitch=pitch, force=FORCE[dynamic], string=string, path=path.name))
    return notes


def preset(p, strings):
    r = lambda v: round(float(v), 4)
    return dict(
        inherits="waveguide",
        strings={k: strings[k] for k in ("decay_hz", "decay_t60", "stiffness", "dispersion", "dispersion_stages")},
        excitation=dict(position=r(p["position"]), pluck_comb=r(p["pluck_comb"]), finger_ms=r(p["pluck_ms"]),
                        lowpass_hz=round(p["lowpass_hz"], 1), velocity_exponent=r(p["velocity_exponent"]),
                        velocity_corner_exponent=r(p["velocity_corner_exponent"])),
        pickup=dict(position=[r(p["pickup_1"]), r(p["pickup_2"])], aperture=[r(p["aperture"])]*2,
                    weight=[r(p["weight_1"]), 1.0], aperture_mode="gaussian",
                    resonant_hz=round(p["resonant_hz"], 1), resonant_q=r(p["resonant_q"]), tone=1.0),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recordings", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--starts", type=int, default=8)
    ap.add_argument("--generations", type=int, default=250)
    args = ap.parse_args()
    p, strings, report = fit.fit(recorded(args.recordings), eb.load_config(preset_path("electric-bass", "waveguide"))["strings"], KIND, args.starts, args.generations)
    fit.save(args.out, preset(p, strings), p, report)


if __name__ == "__main__":
    main()
