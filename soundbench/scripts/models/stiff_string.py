"""Plucks and pickups on a stiff string.

A stiff string's partials stretch, so a high partial is longer than its
frequency suggests. Where the string is plucked and where a pickup sits are
places along it: they cancel the partials with a node there, whatever those
partials' frequencies are.
"""
import math
import numpy as np
from scipy.fft import irfft, next_fast_len, rfft

SR = 48000
APERTURE_SIGMA = .21233   # of a Gaussian whose half-width is the aperture's


def open_harmonic(f, open_hz, stiffness):
    """Which harmonic of the open string, as a real number, rings at each frequency.

    A stiff string's partials stretch as h*sqrt(1 + stiffness*h*h), so a wave of
    frequency f is longer than on a limp one. Half of the result is the number
    of its wavelengths along the open string, at every fret.
    """
    g = np.asarray(f)/open_hz*np.sqrt(1+stiffness)
    return g*np.sqrt(2/(1+np.sqrt(1+4*stiffness*g*g)))


def pluck_reach(lowest_open_hz):
    """Samples that hold a 512-sample pluck and its reflection on every string."""
    return 512+math.ceil(SR/lowest_open_hz/2)


def pluck(pulse, position, comb, open_hz, stiffness, reach):
    """A pluck and its reflection from the bridge, on a string whose high partials travel faster.

    comb is how completely the reflection cancels the partials with a node under
    the finger: 1 for a point that lets go at once, 0 for none of it.
    """
    size = pluck_reach(open_hz)
    f = np.fft.rfftfreq(4096, 1/SR)
    back = 1-comb*np.exp(-2j*np.pi*open_harmonic(f, open_hz, stiffness)*position)
    return np.pad(np.fft.irfft(np.fft.rfft(pulse, 4096)*back, 4096)[:size], (0, reach-size))


def pickups(y, p, open_hz, stiffness):
    """The pickups' sum of a stiff string's standing waves, each read at its own place."""
    n = next_fast_len(len(y)+4096, real=True)
    f = np.fft.rfftfreq(n, 1/SR)
    waves = np.pi*open_harmonic(f, open_hz, stiffness)
    heard = sum(weight*np.sin(waves*position)*np.exp(-.5*(2*np.pi*f*APERTURE_SIGMA*aperture/open_hz)**2)
                for position, aperture, weight in zip(p['position'], p['aperture'], p['weight']))
    lag = np.exp(-1j*np.pi*f*max(p['position'])/open_hz)
    return irfft(rfft(y, n)*2j*heard*lag, n)[:len(y)]
