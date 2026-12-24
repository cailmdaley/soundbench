"""Fit the mandolin to the notes of a picked solo.

    # the previews of https://freesound.org/s/553216/ and https://freesound.org/s/835127/ (both CC0 1.0), as wav
    uv run python -m soundbench.scripts.models.string_fit.mandolin \\
        --solo references/audio/fit/mandolin/553216.wav --ringing references/audio/fit/mandolin/835127.wav \\
        --out build/string-fit/mandolin

One player improvises on one voice, close to one microphone. The notes that
sound alone for long enough are found by their attacks and their pitch, and
each is given to the course that plays it lowest on the neck, which is also
where its stiffness belongs. Whole pitches are held out. A second mandolin,
whose loosely tuned open courses ring for seconds, checks the sustain.
"""
import argparse
import math
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import find_peaks, resample_poly
from soundbench.scripts.models.string_fit import body, fit
from soundbench.scripts.models.string_fit.partials import SR, measure

HELD = (67, 74, 81)
ALONE = .28           # seconds a note has to sound alone
KIND = body.Picked(open_midi=[76, 69, 62, 55], space={"position": (.05, .45, False)}, pickups=0, dynamics=1, held=HELD,
                   knots=[190.0, 320.0, 640.0, 1200.0, 2400.0, 5000.0, 8000.0, 24000.0], slow_share=.46, slow_rate=.9, longest=8,
                   engine="mandolin", cents=(3., 2.5, 2., 1.5), modes=14, first_modes=(220, 6000), lowest_mode=180, window=4096)


def load(path):
    x, sr = sf.read(path, always_2d=True)
    g = math.gcd(sr, SR)
    return resample_poly(x.mean(1), SR//g, sr//g)


def attacks(x, size=1024, hop=480):
    """Times where the spectrum rises at once."""
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (0, size)), size)[::hop]
    level = np.log(1e-4+np.abs(np.fft.rfft(frames*np.hanning(size), axis=1)))[:, 8:200]
    rise = np.maximum(level[2:]-level[:-2], 0).mean(1)
    peaks, _ = find_peaks(rise-np.convolve(rise, np.ones(31)/31, "same"), height=.25, distance=6)
    return (peaks+2)*hop/SR


def pitch(y, low=54, high=92):
    """(MIDI pitch, clarity): the pitch whose harmonics stand highest above the gaps between them."""
    size = 1 << 17
    power = np.abs(np.fft.rfft(y*np.hanning(len(y)), size))
    level = np.log(power/power.max()+1e-3)-math.log(1e-3)
    h, weight = np.arange(1, 9), .84**np.arange(8)
    grid = np.arange(low, high, .05)
    bins = fit.hertz(grid)[:, None]*size/SR
    score = ((level[(bins*h).round().astype(int)]-level[(bins*(h-.5)).round().astype(int)])*weight).sum(1)
    return grid[score.argmax()], score.max()


def notes_of(path, alone, window):
    x = load(path)
    times = np.r_[attacks(x), len(x)/SR]
    out = []
    for a, b in zip(times, times[1:]):
        y = x[max(0, int((a-.005)*SR)):int((b-.015)*SR)]
        if b-a < alone:
            continue
        midi, clarity = pitch(y[1200:])
        if clarity < 12 or midi < KIND.open_midi[-1]-.5:
            continue
        r = measure(y, fit.hertz(midi), seconds=min(len(y)/SR, 4.), window=window)
        if len(r["freqs"]) >= 6:
            string = next(s for s, low in enumerate(KIND.open_midi) if midi > low-.6)
            out.append(dict(r, seconds=len(y)/SR, pitch=round(midi), string=string, force=0, time=a))
    return out


def ringing(notes, config):
    """Median decay time of the first eight partials, recorded and played by the engine, for each long note."""
    rows = []
    for r in notes:
        mine = body.engine(r, config, KIND)
        rows.append([r["pitch"]]+[round(float(np.log(1000)/np.median(m["rate"][m["number"] <= 8])), 1) for m in (r, mine)])
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solo", type=Path, required=True)
    ap.add_argument("--ringing", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    notes = notes_of(args.solo, ALONE, KIND.window)+notes_of(args.ringing, .4, 8192)
    train = [r for r in notes if r["pitch"] not in HELD]
    preset, p, report = body.fit_all(train, {"pitches": [r for r in notes if r["pitch"] in HELD]}, KIND, args.seeds)
    report["ringing_s"] = ringing(notes_of(args.ringing, .8, 8192), preset)
    print("seconds to fall 60 dB, recorded and played:", report["ringing_s"])
    fit.save(args.out, preset, {k: np.asarray(v).tolist() for k, v in p.items()}, report)


if __name__ == "__main__":
    main()
