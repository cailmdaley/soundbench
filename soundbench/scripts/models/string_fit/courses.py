"""Measure how a twelve-string's courses are tuned and balanced.

Reads the slow single-course plucks that open Zesty17's recording of an
open-E-flat twelve-string (https://freesound.org/s/669114/, CC0 1.0, its preview
as wav). Each partial is a cluster of sinusoids a fraction of a hertz apart. A
matrix pencil separates them, and two stretched harmonic series, one per string
of the course, are laid through the clusters of all partials at once. Their
spacing is the course's detuning. The level of one series over the other is
compared with the electric guitar's own render of the course, measured alike,
which gives `course_mix`.

    python -m soundbench.scripts.models.string_fit.courses RECORDING.wav
"""
import argparse
import copy
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.optimize import differential_evolution
from scipy.signal import fftconvolve, firwin

from soundbench.scripts.models import electric_guitar as guitar

PRESET = Path(guitar.CONFIG).with_name("twelve-string.toml")
# (pluck and next pluck in seconds, string, companion), highest course first
PLUCKS = [(33.99, 39.42, 63, 63), (27.06, 33.99, 58, 58), (22.22, 27.06, 55, 67),
          (14.93, 22.22, 51, 63), (7.52, 14.93, 46, 58), (.14, 7.52, 39, 51)]
SECONDS = 6.3
NEAR = 1.5              # cents within which a component belongs to a series
ENOUGH = 7              # partials that must show both strings before a level counts


def components(x, sr, hz, width, order=4):
    """(hertz, dB, t60) of the decaying sinusoids within `width` of `hz`, loudest first."""
    hop = int(sr/(4*width))
    low = firwin(4*hop+1, width, fs=sr)
    y = fftconvolve(x*np.exp(-2j*np.pi*hz*np.arange(len(x))/sr), low, "same")[2*hop::hop][:int(5*sr/hop)]
    rate, half = sr/hop, len(y)//2
    v = np.linalg.svd(np.lib.stride_tricks.sliding_window_view(y, half+1), full_matrices=False)[2][:order].T
    z = np.linalg.eigvals(np.linalg.pinv(v[:-1].conj())@v[1:].conj()).conj()
    size = np.abs(np.linalg.lstsq(np.vander(z, len(y), increasing=True).T, y, rcond=None)[0])
    t60 = -6.91/np.minimum(np.log(np.abs(z))*rate, -1e-3)
    off = np.angle(z)*rate/2/np.pi
    return sorted(((hz+o, 20*np.log10(2*a), t) for o, a, t in zip(off, size, t60) if abs(o) < width and .4 < t < 60), key=lambda c: -c[1])


def course(x, sr, midi, companion):
    """Cents and stiffness of string and companion, and the companion's level over the string's at shared partials."""
    low, high = (440*2**((m-69)/12) for m in (midi, companion))
    rows = []
    for n in range(1, int(min(6000/low, 24))+1):
        found = components(x, sr, low*n*(1+2e-5*n*n), max(8., min(30., .012*low*n+6)))
        rows += [(n, hz, db) for hz, db, _ in found if db > found[0][1]-26]
    n, hz, db = np.array(rows).T
    weight = 10**(db/20*.3)

    def off(cents, stiffness, base, k):
        return np.where(k % 1 == 0, 1200*np.log2(hz/(base*2**(cents/1200)*k*np.sqrt(1+10**stiffness*k*k))), 1e9)

    def both(p):
        return off(p[0], p[1], low, n), off(p[2], p[3], high, n/round(high/low))

    p = differential_evolution(lambda p: np.sum(weight*np.minimum(np.minimum(*np.abs(both(p))), 3.)),
                               [(-25, 25), (-5.5, -3.3)]*2, seed=1, tol=1e-7, maxiter=400, popsize=20).x
    if midi == companion and p[0] > p[2]:
        p = np.r_[p[2:], p[:2]]
    one, two = np.abs(both(p))
    power = 10**(db/10)
    levels = [10*np.log10(power[(n == k) & (two < NEAR) & (two < one)].sum()/power[(n == k) & (one < NEAR) & (one <= two)].sum())
              for k in np.unique(n) if ((n == k) & (two < NEAR) & (two < one)).any() and ((n == k) & (one < NEAR) & (one <= two)).any()]
    return p, np.array(levels)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=Path)
    x, sr = sf.read(parser.parse_args().recording, always_2d=True)
    x, config = x.mean(1), copy.deepcopy(guitar.load_config(PRESET))
    detune, change = [], []
    for s, (start, stop, midi, companion) in enumerate(PLUCKS):
        p, heard = course(x[int((start+.03)*sr):int((min(stop, start+SECONDS)-.05)*sr)], sr, midi, companion)
        detune.append(round(float(p[2]-p[0]), 1))
        note = f"{midi}/{companion}: companion {detune[-1]:+.1f} cents"
        if len(heard) >= ENOUGH:
            pitch = config["strings"]["open_midi"][s]
            y = guitar.render(guitar.note(0, SECONDS, pitch, 90, s+1, 1), SECONDS, config=config, bypass_amp=True)[0]
            made = course(np.ravel(y)[int(.03*guitar.SR):], guitar.SR, pitch, pitch+config["strings"]["course_octave"][s])[1]
            change.append(heard.mean()-made.mean())
            note += f", {heard.mean():+.1f} dB over its string at {len(heard)} partials (engine {made.mean():+.1f})"
        print(note)
    mix = config["strings"]["course_mix"]
    ratio = mix/(1-mix)*10**(np.mean(change)/20)
    print("course_detune_cents =", detune)
    print(f"course_mix = {ratio/(1+ratio):.3f}")


if __name__ == "__main__":
    main()
