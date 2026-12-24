"""Fit the hollow-body electric guitar to recorded notes of a Gretsch Anniversary (CC0).

    git clone --depth 1 https://github.com/sfzinstruments/karoryfer.black-and-green-guitars references/audio/fit/black-and-green
    uv run python -m soundbench.scripts.models.string_fit.guitar \\
        --recordings references/audio/fit/black-and-green/Samples/green/ord --out build/string-fit/guitar

Every pitch from the open low E to the twenty-second fret of the high E was
picked at three dynamics, up to four times each, and recorded direct. The
stretch of the partials jumps wherever the player changed string, which puts
each note at the lowest place on the neck it can be played. All decay in one
straight line, so the strings get a single polarization.

The repository's .gitattributes rewrites line endings in the audio when git
checks it out. Clone with `-c core.attributesFile=/dev/null --no-checkout`, add
`* -text` to .git/info/attributes, and then check out.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
from soundbench.scripts.models import electric_guitar as eg
from soundbench.scripts.models.string_fit import fit
from soundbench.scripts.models.string_fit.partials import NOTES, load, measure

# The dips in the partials fall every 13.7 and every 5.3 harmonics of the open
# string: the sharp ones are the bridge pickup's, 1.8 inches from the bridge, and
# the shallow ones the pick's, 4.7 inches from it, between the pickups. The two
# ranges keep the fit from swapping them.
FORCE = {"p": 0, "mf": 1, "f": 2}
KIND = fit.Instrument(
    open_midi=[64, 59, 55, 50, 45, 40], pickups=1, dynamics=3, longest=10, held=(42, 47, 53, 57, 61, 68, 77),
    knots=[80.0, 160.0, 320.0, 640.0, 1000.0, 2000.0, 3000.0, 5000.0, 8000.0, 24000.0],
    space={
        "position": (.12, .35, False), "pluck_comb": (0, 1, False), "pluck_ms": (.03, 4.9, True), "lowpass_hz": (200, 15000, True),
        "velocity_corner_exponent": (0, 3, False), "velocity_exponent": (.3, 3, False),
        "pickup_1": (.03, .12, False),
        "aperture": (.004, .118, True), "resonant_hz": (800, 13000, True), "resonant_q": (.45, 4, True),
        **{f"string_{i}": (.3, 6, True) for i in range(2, 7)},
    })


def note(path):
    name, octave, dynamic = re.search(r"_([a-g]b?)(\d)_(\w+?)_rr\d", path.name).groups()
    pitch = 12*int(octave)+NOTES[name]
    string = next(s for s, low in enumerate(KIND.open_midi) if pitch >= low)
    return dict(measure(load(path), fit.hertz(pitch)), pitch=pitch, force=FORCE[dynamic], string=string, path=path.name)


def recorded(folder):
    with ProcessPoolExecutor() as pool:
        return list(pool.map(note, sorted(Path(folder).glob("*.wav"))))


def preset(p, strings):
    r = lambda v: round(float(v), 4)
    return dict(
        inherits="default",
        strings=dict({k: strings[k] for k in ("decay_hz", "decay_t60", "stiffness", "dispersion", "dispersion_stages")},
                     t60=[row[0] for row in strings["decay_t60"]], polarization_mix=[0.0]*6),
        excitation=dict(position=r(p["position"]), position_strings=[r(p["position"])]*6,
                        pick_ms_strings=[r(p["pluck_ms"])]*6, pluck_comb=r(p["pluck_comb"]), pick_ms=r(p["pluck_ms"]),
                        lowpass_hz=round(p["lowpass_hz"], 1), velocity_exponent=r(p["velocity_exponent"]),
                        velocity_corner_exponent=r(p["velocity_corner_exponent"]),
                        lowpass_hz_strings=[round(p["lowpass_hz"]*p.get(f"string_{i+1}", 1.), 1) for i in range(6)]),
        pickup=dict(position=[r(p["pickup_1"])], aperture=[r(p["aperture"])], weight=[1.0],
                    resonant_hz=round(p["resonant_hz"], 1), resonant_q=r(p["resonant_q"]), tone=1.0),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recordings", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--starts", type=int, default=8)
    ap.add_argument("--generations", type=int, default=250)
    args = ap.parse_args()
    p, strings, report = fit.fit(recorded(args.recordings), eg.load_config()["strings"], KIND, args.starts, args.generations)
    fit.save(args.out, preset(p, strings), p, report)


if __name__ == "__main__":
    main()
