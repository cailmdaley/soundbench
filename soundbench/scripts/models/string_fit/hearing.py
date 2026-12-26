"""How far a modeled note is from a recorded one, close to how an ear hears it.

`power` splits a note into 37 bands as wide as the ear's own and `loudness` turns
each into loudness over time. `blocks` keeps the mean and the standard deviation of
every band in five stretches of the note, from its first 40 ms to its tail, and
`distance` compares two notes by them, in percent of their loudness. A note's
exact waveform does not matter, only where its sound lies, when, and how it moves.

`likeness` hears what loudness cannot: whether a band repeats itself from one
cycle to the next, like a clean partial, or keeps changing, like a rattle.
"""
from functools import lru_cache
import numpy as np
from numba import njit
from scipy.fft import ifft, next_fast_len
from scipy.signal import butter, sosfiltfilt

SR = 48000
RATE = 200                                     # loudness values per second
SECONDS = 1.6
EDGES = np.array([0, 8, 30, 80, 180, 320])     # of the five stretches, in loudness values
ERBS = np.arange(1.6, 38)
CENTERS = (10**(ERBS/21.4)-1)/4.37e-3
_K = CENTERS/1000
THRESHOLD = 10**((3.64*_K**-.8-6.5*np.exp(-.6*(_K-3.3)**2)+1e-3*_K**4)/10)
LEVEL = 70                                     # dB SPL at which a note of level 0 is heard
GROUPS = ((0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 37))
OCTAVES = ((350, 700), (700, 1500), (1500, 3000), (3000, 6000))
STRETCHES = ((.02, .08), (.08, .18), (.18, .35), (.35, .7), (.7, 1.4))


@lru_cache(maxsize=4)
def _plan(n):
    size = next_fast_len(n+SR//4, real=True)
    size += -size % (SR//RATE)
    step = SR/size
    times = np.arange(n//(SR//RATE)+1)/RATE
    bands = []
    for center in CENTERS:
        width = 1.019*24.7*(4.37*center/1000+1)
        lo, hi = max(0, int((center-9*width)/step)), min(size//2, int((center+9*width)/step))
        m = next_fast_len(max(2*(hi-lo), size*4*RATE//SR))
        rate = m/(size/SR)
        reach = max(1, int(rate/RATE))
        window = np.hanning(2*reach+1)
        gain = (1+((np.arange(lo, hi)*step-center)/width)**2)**-2*(m*2/size)
        bands.append((lo, hi, gain, m, np.round(times*rate).astype(np.int64), window/window.sum(), reach))
    return size, bands, len(times)


@njit(cache=True, fastmath=True)
def _pool(z, at, window, reach, out):
    for i in range(len(at)):
        total = 0.
        for j in range(max(0, at[i]-reach), min(len(z), at[i]+reach+1)):
            total += (z[j].real**2+z[j].imag**2)*window[j-at[i]+reach]
        out[i] = total/2


def power(y, level=LEVEL):
    """(bands, values) of sound power, 1 at 0 dB SPL, with the note's loudest half second at `level`; and the gain that took."""
    size, bands, count = _plan(len(y))
    spectrum = np.fft.rfft(y, size)
    total = np.cumsum(np.r_[0, y*y])
    half = min(len(y), SR//2)
    gain = 10**(level/10)/max(np.max(total[half:]-total[:-half])/half, 1e-30)
    out = np.empty((len(CENTERS), count))
    for i, (lo, hi, weight, m, at, window, reach) in enumerate(bands):
        _pool(ifft((spectrum[lo:hi]*weight).astype(np.complex64), m), at, window, reach, out[i])
    return out*gain, gain


def loudness(p):
    """Specific loudness of the power in each band."""
    return (p+THRESHOLD[:, None])**.25-THRESHOLD[:, None]**.25


def hiss(notes, session=None):
    """(notes, bands) power of the noise that runs under each note, in the note's own units.

    It is what is left late in a note where a band is quietest. A band that still rings
    then is told by the other notes of the session: its noise is at most 10 dB above
    that of the quietest tenth of them, and a note too short to have such a stretch gets
    their median. session: which notes tell that, all by default.
    """
    floors = np.full((len(notes), len(CENTERS)), np.inf)
    for i, y in enumerate(notes):
        late = y[max(0, len(y)-round((SECONDS+.6)*SR)):len(y)-round(.6*SR)]     # files fade out at the end
        if len(late) == round(SECONDS*SR):
            p, gain = power(late)
            floors[i] = np.percentile(p[:, 20:300].reshape(len(p), -1, 10).mean(2), 10, axis=1)/gain
    long = np.isfinite(floors[:, 0]) & (True if session is None else np.array(session, bool))
    if not long.any():
        return np.zeros_like(floors)
    capped = np.minimum(floors, 10*np.percentile(floors[long], 10, axis=0))
    return np.where(np.isfinite(floors), capped, np.median(capped[long], 0))


def onset(y, before=.005):
    """The note from just before its onset on."""
    e = np.convolve(y*y, np.ones(96)/96, 'same')
    return y[max(0, np.flatnonzero(e > 3e-3*e.max())[0]-round(before*SR)):]


def level(y):
    """dB rms of a note's first second."""
    return 10*np.log10(np.mean(y[:SR]**2)+1e-24)


def blocks(y, db, noise=0.):
    """(stretches, 2, bands): mean and standard deviation of the loudness of a note `db` above the reference level.

    noise: power in each band of a recording's hiss, to be heard under a modeled note.
    """
    n = round(SECONDS*SR)
    x = loudness(power(np.pad(y[:n], (0, max(0, n-len(y)))), LEVEL+db)[0]+np.reshape(noise, (-1, 1)))
    return np.array([[x[:, a:b].mean(1), x[:, a:b].std(1)] for a, b in zip(EDGES, EDGES[1:])])


def distance(a, b):
    """Percent by which two notes' blocks differ."""
    return 200*np.abs(a-b).sum()/(a+b).sum()


def balance(model, recorded):
    """Percent error of loudness and movement by band and stretch, once summed over all notes of a group."""
    m, r = (np.array([np.sum(x, 0)[:, :, a:b].sum(-1) for a, b in GROUPS]) for x in (model, recorded))
    floor = .01*r.sum(0, keepdims=True)
    error = np.abs(np.log((m+floor)/(r+floor))).mean((0, 1))
    return 100*(error[0]+.5*error[1])/1.5


def likeness(y, hz):
    """(octaves, stretches) correlation of each band with itself one cycle later: 1 is clean ringing, 0 is noise."""
    period = SR/hz
    lags = np.arange(int(.94*period), int(1.03*period)+1)      # stiff strings' high partials come round early
    n = round(max(2*period, .02*SR))
    out = np.full((len(OCTAVES), len(STRETCHES)), np.nan)
    for i, octave in enumerate(OCTAVES):
        u = sosfiltfilt(butter(4, octave, 'band', fs=SR, output='sos'), y)
        for j, (start, stop) in enumerate(STRETCHES):
            best = []
            for at in range(round(start*SR), min(round(stop*SR), len(u)-lags[-1])-n, n):
                later = np.lib.stride_tricks.sliding_window_view(u[at+lags[0]:at+lags[-1]+n], n)
                best.append(np.max(later@u[at:at+n]/(np.sqrt((later**2).sum(1)*(u[at:at+n]**2).sum())+1e-20)))
            if best:
                out[i, j] = np.mean(best)
    return out
