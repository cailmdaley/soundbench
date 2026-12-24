"""Fit the resonator guitar to the open strings of one being tuned and to a lick on another.

    # the previews of https://freesound.org/s/82662/, /82683/, /82684/ (CC BY 4.0) and /660467/ (CC0 1.0), as wav
    uv run python -m soundbench.scripts.models.string_fit.dobro \\
        --audio references/audio/fit/resonator --out build/string-fit/dobro

A metal-bodied guitar in an open tuning is brought to pitch in front of a
handheld recorder. Its strings ring on while the next is plucked and share
most of their partials, so each pluck is told apart by what its attack adds:
the string is the one whose partials rise, and only partials that rise by
RISE dB are measured. One of the three recordings is held out.

Strings plucked to be tuned are plucked softly with the thumb, and the
recorder stands off. The close recording of a lick therefore has a pick of its
own in the fit, which is the preset's; body and strings are common to both.
"""
import argparse
from pathlib import Path
import numpy as np
from soundbench.scripts.models.string_fit import body, fit
from soundbench.scripts.models.string_fit.mandolin import attacks, load
from soundbench.scripts.models.string_fit.partials import SR, measure

TUNED = [65, 62, 58, 53, 46, 41]     # as recorded: the open G of a bottleneck guitar, a minor third up
HELD = "82684"
ALONE, RISE, SIZE = .35, 8, 1 << 17
LICK = [(0., .55, 62, 1), (1.65, .48, 62, 1), (2.2, 1.05, 60, 2), (3.25, .5, 63, 1)]     # (time, seconds, pitch, string) in 660467
KIND = body.Picked(open_midi=TUNED, space={"position": (.05, .45, False)}, pickups=0, dynamics=1, held=(),
                   knots=[80.0, 170.0, 320.0, 640.0, 1200.0, 2400.0, 5000.0, 8000.0, 24000.0], slow_share=.2, slow_rate=.65, longest=14,
                   engine="dobro", cents=(.8,)*6, alone=False, players=2, alike=8., modes=12, first_modes=(120, 5500), lowest_mode=90)


def spectrum(y):
    return np.abs(np.fft.rfft(y*np.hanning(len(y)), SIZE))**2


def added(x, at, size=SR//4):
    """Power spectra of the quarter second after an attack and of the one before it."""
    i = int(at*SR)
    before = x[max(0, i-size-200):max(0, i-200)]
    return spectrum(x[i+1000:i+1000+size]), spectrum(np.pad(before, (size-len(before), 0)))


def pitch(after, before, low=36, high=80):
    """(MIDI pitch, clarity) of the harmonic series that rises most."""
    level = np.log(np.maximum(after-1.2*before, 0)/after.max()+1e-5)-np.log(1e-5)
    h, weight = np.arange(1, 13), .88**np.arange(12)
    grid = np.arange(low, high, .05)
    bins = fit.hertz(grid)[:, None]*SIZE/SR
    score = ((level[(bins*h).round().astype(int)]-level[(bins*(h-.5)).round().astype(int)])*weight).sum(1)
    return grid[score.argmax()], score.max()


def notes_of(path):
    x = load(path)
    times = np.r_[attacks(x), len(x)/SR]
    out = []
    for a, b in zip(times, times[1:]):
        if b-a < ALONE:
            continue
        after, before = added(x, a)
        midi, clarity = pitch(after, before)
        string = int(np.abs(np.array(TUNED)-midi).argmin())
        if clarity < 20 or abs(TUNED[string]-midi) > .5 or string == 0:     # the top string's pitch is also the low ones' touched harmonic
            continue
        y = x[max(0, int((a-.005)*SR)):int((b-.015)*SR)]
        r = measure(y, fit.hertz(midi), seconds=min(len(y)/SR, 4.))
        bins = (r["freqs"]*SIZE/SR).round().astype(int)[:, None]+np.arange(-3, 4)
        rises = 10*np.log10(after[bins].sum(1)/(before[bins].sum(1)+1e-12)) > RISE
        if rises.sum() >= 6:
            out.append(dict({k: v[rises] if np.ndim(v) else v for k, v in r.items()}, seconds=len(y)/SR,
                            pitch=TUNED[string], string=string, force=0, time=a, path=path.name))
    return out


def lick(path):
    x, out = load(path), []
    for at, seconds, midi, string in LICK:
        y = x[max(0, int((at-.005)*SR)):int((at+seconds-.015)*SR)]
        out.append(dict(measure(y, fit.hertz(midi), seconds=len(y)/SR), seconds=len(y)/SR, pitch=midi, string=string, force=0, player=1,
                        time=at, path=path.name))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    notes = [r for p in sorted(args.audio.glob("826*.wav")) for r in notes_of(p)]
    train = [r for r in notes if not r["path"].startswith(HELD)]+[r for p in args.audio.glob("660467*.wav") for r in lick(p)]
    preset, p, report = body.fit_all(train, {"recording": [r for r in notes if r["path"].startswith(HELD)]}, KIND, args.seeds)
    fit.save(args.out, preset, {k: np.asarray(v).tolist() for k, v in p.items()}, report)


if __name__ == "__main__":
    main()
