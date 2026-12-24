"""Fit the Leslie's room to one held key of a recorded slow Leslie.

As the rotor turns, each partial fades on its own. This compares the quantiles
of those fades, and how fast they move, with the same partials heard from a
rotor in many small rooms, and fits the walls' reflection, the microphone's
distance and the directivity of horn and drum. Phases, room shape and rotor
start are unknown for the recording, so the fit scores its place within the
spread over rooms rather than matching its waveform.

    python -m soundbench.scripts.models.leslie_fit e4.wav --key 64
"""
import argparse
import numpy as np
import soundfile as sf
from scipy.optimize import differential_evolution
from scipy.signal import fftconvolve, firwin
from . import organ

RATE = 500
QUANTILES = (2, 10, 50, 90, 98)
NAMES = ('room_reflection', 'distance_m', 'horn_am_depth', 'drum_am_depth')
BOUNDS = ((.3, .95), (.5, 3.), (0., 1.), (0., 1.))


def partial(x, sr, hz, width=18.):
    """Complex envelope of one partial."""
    taps = firwin(int(sr/width*2) | 1, width, fs=sr)
    return 2*fftconvolve(x*np.exp(-2j*np.pi*hz*np.arange(len(x))/sr), taps, 'same')


def fades(z, rate):
    """Quantiles of the level about its mean power in dB, and the Doppler spread in semitones re 1 Hz."""
    level = 20*np.log10(abs(z)+1e-9)-10*np.log10(np.mean(abs(z)**2))
    spread = np.sqrt(np.sum(abs(np.diff(z)*rate)**2)/np.sum(abs(z)**2))/(2*np.pi)
    return np.r_[np.maximum(np.percentile(level, QUANTILES), -30), 12*np.log2(spread+.3)]


def rooms(values, partials, seconds, seeds, cfg):
    """Fade statistics [room, partial, statistic] over random rooms and rotor starts."""
    reflection, distance, horn, drum = values; l = cfg['leslie']; result = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        size = rng.uniform([4., 3.4, 2.4], [7., 5., 3.]); at = np.r_[rng.uniform(.9, 1.6, 2), .9]; angle = rng.uniform(.3, 1.2)
        d, azimuth, level, gain = organ.room_paths(size, at, at+[distance*np.cos(angle), distance*np.sin(angle), .2], reflection).T
        turn = 2*np.pi*np.arange(round(seconds*RATE))/RATE; start = rng.uniform(0, 2*np.pi); rows = []
        for hz in partials:
            name, depth = ('horn', horn) if hz > l['crossover_hz'] else ('drum', drum)
            facing = np.cos((turn*l[name+'_slow_hz']+start)[:, None]*(1 if name == 'horn' else -1)-azimuth)
            path = d-l[name+'_radius_m']*level*facing
            rows.append(fades(np.sum(gain*(1+depth*facing)*np.exp(-2j*np.pi*hz*path/343), 1), RATE))
        result.append(rows)
    return np.array(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('recording'); parser.add_argument('--key', type=int, default=64); parser.add_argument('--partials', type=int, default=6)
    args = parser.parse_args()
    cfg = organ.load_config(); x, sr = sf.read(args.recording, always_2d=True); x = x.mean(1)
    partials = organ.wheel_frequency(args.key)*np.arange(1, args.partials+1); step = round(sr/RATE); trim = round(.11*sr)
    recorded = np.array([fades(partial(x, sr, hz)[trim:-trim][::step], sr/step) for hz in partials])
    seconds = (len(x)-2*trim)/sr

    def loss(values):
        draws = rooms(values, partials, seconds, range(24), cfg); spread = np.sqrt(draws.var(0)+1)
        return np.mean(((recorded-draws.mean(0))/spread)**2)+2/3*np.mean(np.log(spread))

    best = differential_evolution(loss, BOUNDS, maxiter=14, popsize=8, seed=1, polish=False).x
    difference = recorded-rooms(best, partials, seconds, range(100, 140), cfg).mean(0)
    print('[leslie]'); print('\n'.join(f'{name} = {value:.2f}' for name, value in zip(NAMES, best)))
    print(f'# {np.sqrt(np.mean(difference**2)):.1f} dB rms from the recorded fades, in rooms the fit did not use')


if __name__ == '__main__':
    main()
