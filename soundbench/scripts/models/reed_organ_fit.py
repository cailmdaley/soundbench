"""Fit the harmonium's reeds and chest to one recording that plays every key in turn.

    python -m soundbench.scripts.models.reed_organ_fit RECORDING --lowest 48 --keys 39 --out FIT.toml

The recorded instrument sounds two reeds on each key, one at written pitch (8')
and one an octave below (16'). The partials of the low reed fall on every
multiple of its pitch and those of the other on the even multiples, so the odd
multiples show the low reed alone. The reeds' harmonic law, their balance and
the resonances of the chest are shared by the whole compass and fitted together
to the levels of all partials; every fourth key is held out and scores the fit.
Tuning, the bellows' push on level and pitch, speech and release are read from
the low reed's own partials, and the scatter that remains is the voicing.
"""
import argparse
from pathlib import Path
import numpy as np
import soundfile as sf
import tomli_w
from scipy.optimize import least_squares
from scipy.signal import butter, sosfiltfilt

from soundbench.scripts.models.organ import _peaking_sos, SR

PARTIALS = 64
CLUSTER_CENTS = 22
FLOOR_DB = -48
SHARED = 9


def sounding(audio, sr, floor_db=-45, shortest_s=2.):
    """Start and end of each stretch of sound."""
    hop = sr//50
    power = np.add.reduceat((audio**2).mean(1), np.arange(0, len(audio), hop))/hop
    on = np.r_[False, 10*np.log10(power+1e-12) > floor_db, False]
    edges = np.flatnonzero(np.diff(on.astype(int)))
    return [(a*hop/sr, b*hop/sr) for a, b in edges.reshape(-1, 2) if (b-a)*hop/sr > shortest_s]


def tuning(audio, sr, f_low):
    """Cents of the low reed and the high reed, from odd and even partials."""
    n = 2**21
    spec = (np.abs(np.fft.rfft(audio*np.blackman(len(audio))[:, None], n, axis=0))**2).sum(1)
    def strongest(ratio, avoid=None):
        votes = []
        for h in ratio:
            f = f_low*h
            lo, hi = (int(f*2**(c/1200)*n/sr) for c in (-25, 25))
            band = spec[lo:hi].copy()
            cents = 1200*np.log2(np.arange(lo, hi)*sr/n/f)
            if avoid is not None:
                band[abs(cents-avoid) < 1.2] = 0
            votes.append((cents[np.argmax(band)], band.max()))
        votes = np.array(votes)
        return float(np.median(votes[:, 0]))
    low = strongest((1, 3, 5, 7))
    return low, strongest((2, 4, 6, 8, 12), low)


def partial_levels(audio, sr, f_low):
    n = 2**19
    window = np.hanning(len(audio))
    power = 4*(np.abs(np.fft.rfft(audio*window[:, None], n, axis=0))**2).mean(1)/(n*np.sum(window**2))
    f = np.arange(len(power))*sr/n
    out = np.full(PARTIALS, np.nan)
    for h in range(1, PARTIALS+1):
        c = f_low*h
        if c > .42*sr:
            break
        width = max(c*(2**(CLUSTER_CENTS/1200)-1), 1.2)
        near = abs(f-c) < width
        beside = (abs(f-c) > 2*width) & (abs(f-c) < min(5*width, .45*f_low))
        noise = np.median(power[beside]) if beside.any() else 0
        out[h-1] = max(power[near].sum()-near.sum()*noise*1.44, 1e-16)
    return 5*np.log10(out)*2


def measure(audio, sr, lowest, keys):
    found = sounding(audio, sr)[:keys]
    if len(found) != keys:
        raise SystemExit(f"expected {keys} keys, found {len(found)}")
    rows = []
    for i, (a, b) in enumerate(found):
        steady = audio[int((a+1.5)*sr):int((b-.7)*sr)]
        key = lowest+i
        low, high = tuning(steady, sr, 220*2**((key-69)/12))
        rows.append(dict(key=key, start=a, end=b, cents16=low, cents8=high,
                         levels=partial_levels(steady, sr, 220*2**((key-69+low/100)/12))))
    return rows


def chest_response(p, f):
    """Gain of the chest: its resonances, then the highpass and lowpass of the engine's cabinet."""
    z = np.exp(-2j*np.pi*f/SR)
    sections = [_peaking_sos(*peak, SR) for peak in p["chest"]]
    sections += [butter(3, p["lowpass"], "lowpass", fs=SR, output="sos"), butter(2, p["highpass"], "highpass", fs=SR, output="sos")]
    h = 1.
    for b0, b1, b2, a0, a1, a2 in np.vstack(sections):
        h = h*(b0+z*(b1+z*b2))/(a0+z*(a1+z*a2))
    return abs(h)


def unpack(x, resonances):
    chest = x[SHARED:].reshape(resonances, 3)
    return dict(gain=[1., float(np.exp(x[0]))], rolloff=[float(x[1]), float(x[2])], even=float(np.exp(x[3])),
                cutoff=[float(np.exp(x[4])), float(np.exp(x[5]))], key_tilt=float(x[6]), lowpass=float(np.exp(x[7])),
                highpass=float(np.exp(x[8])), chest=[(float(np.exp(c[0])), float(np.exp(c[1])), float(c[2])) for c in chest])


def predicted_keys(keys, p):
    """Levels of every key's partials in dB, one row per key."""
    keys = np.asarray(keys, float)[:, None]
    h = np.arange(1, PARTIALS+1)
    f = 220*2**((keys-69)/12)*h
    power = np.zeros(f.shape)
    for rank, step in enumerate((1, 2)):
        n = np.arange(1, PARTIALS//step+1)
        cutoff = np.clip(p["cutoff"][rank]*2**(p["key_tilt"]*(keys-60)/12), 260, 9000)
        a = n**-p["rolloff"][rank]/np.sqrt(1+(f[:, step-1::step]/cutoff)**4)*np.where(n % 2 == 0, p["even"], 1)
        power[:, step-1::step] += p["gain"][rank]**2*a**2/np.sum(a**2, 1, keepdims=True)
    return np.where(f < .42*SR, 10*np.log10(power)+20*np.log10(chest_response(p, f)+1e-9), np.nan)


def compare(rows, p):
    """Residual in dB and its weight, one key per row, each key at its own level."""
    seen = np.array([row["levels"] for row in rows])
    made = predicted_keys([row["key"] for row in rows], p)
    rel = seen-np.nanmax(seen, 1, keepdims=True)
    weight = np.where(np.isfinite(seen) & np.isfinite(made) & (rel > FLOOR_DB), np.clip(1+rel/60, .1, 1), 0)
    r = np.where(weight > 0, np.nan_to_num(seen)-np.nan_to_num(made), 0)
    # The key's level is the loudness of its strongest partials.
    return r-np.sum(weight**4*r, 1, keepdims=True)/np.sum(weight**4, 1, keepdims=True), weight


def fit(rows, resonances, starts=4, seed=1):
    rng = np.random.default_rng(seed)
    lo = np.r_[-2, .3, .3, -1.2, np.log(400), np.log(400), -.5, np.log(2500), np.log(20), np.tile([np.log(80), np.log(.6), -14], resonances)]
    hi = np.r_[2, 2.6, 2.6, .7, np.log(9000), np.log(9000), 1.2, np.log(12000), np.log(160), np.tile([np.log(6500), np.log(5), 16], resonances)]
    best = None
    def cost(x):
        r, w = compare(rows, unpack(x, resonances))
        # A resonance is no larger than the partials ask for.
        return np.r_[(r*w)[w > 0]/4, x[SHARED+2::3]/12]
    for s in range(starts):
        x = lo+(hi-lo)*rng.uniform(.3, .7, len(lo))
        x[SHARED::3] = np.sort(rng.uniform(np.log(120), np.log(5000), resonances)); x[SHARED+2::3] = rng.normal(0, 2, resonances)
        got = least_squares(cost, x, bounds=(lo, hi), loss="soft_l1", max_nfev=80)
        if best is None or got.cost < best.cost:
            best = got
    return unpack(best.x, resonances), best.cost


def rms(rows, p):
    r, w = compare(rows, p)
    return float(np.sqrt(np.sum(w*r**2)/np.sum(w)))


def scatter_db(rows, p):
    """Partial-to-partial voicing: what neighboring keys do not share."""
    r, w = compare(rows, p)
    r = np.where(w > 0, r, np.nan)
    left = []
    for i in range(len(r)):
        near = r[max(0, i-3):i+4]
        enough = np.isfinite(near).sum(0) >= 5
        left += list((r[i]-np.where(enough, np.nanmedian(np.where(enough, near, 0), 0), np.nan))[np.isfinite(r[i]) & enough])
    return float(1.4826*np.median(np.abs(left)))


def low_reed_envelopes(audio, sr, row, harmonics=(1, 3, 5, 7), before=.12, after=0.):
    """Amplitude and unwrapped phase of the low reed's odd partials, from just before the key to its release."""
    f = 220*2**((row["key"]-69+row["cents16"]/100)/12)
    x = audio[max(0, int((row["start"]-before)*sr)):int((row["end"]+after)*sr)]
    t = np.arange(len(x))/sr
    for h in harmonics:
        z = sosfiltfilt(butter(2, min(.3*f, 60), fs=sr, output="sos"), x*np.exp(-2j*np.pi*f*h*t)[:, None], axis=0)
        z = z[:, np.argmax((abs(z)**2).mean(0))]
        yield h, f, t, abs(z), np.unwrap(np.angle(z))


def speech(audio, sr, rows):
    """Exponential onset of the low reed: time constant at C4 in ms, its power of pitch, and the lag of the harmonics."""
    seen = {}
    for row in rows:
        for h, f, t, e, _ in low_reed_envelopes(audio, sr, row):
            t, e = t[::sr//500][:800], e[::sr//500][:800]
            steady = np.median(e[len(e)//2:])
            def off(p):
                rise = 1-np.exp(-np.clip((t-p[0])/max(p[1], 1e-3), 0, 50))
                return np.clip(p[2]*rise-e/steady, -.4, .4)
            got = least_squares(off, [.12, .05, 1], x_scale=[.01, .01, .1], loss="soft_l1", f_scale=.1)
            if .002 < got.x[1] < .5 and np.sqrt(np.mean(got.fun**2)) < .1:
                seen.setdefault(h, []).append((np.log(f/261.63), np.log(got.x[1])))
    first = np.array(seen[1])
    # Theil-Sen: a few onsets start under the tail of the key before.
    i, j = np.triu_indices(len(first), 1)
    far = abs(first[i, 0]-first[j, 0]) > .3
    power = np.median((first[i, 1]-first[j, 1])[far]/(first[i, 0]-first[j, 0])[far])
    at_c4 = np.exp(np.median(first[:, 1]-power*first[:, 0]))
    lags = [(np.exp(np.median(np.array(seen[h])[:, 1]-power*np.array(seen[h])[:, 0]))/at_c4-1)/np.sqrt(h-1) for h in (3, 5, 7)]
    return at_c4, -power, float(np.mean(lags))


def bellows(audio, sr, rows):
    """Rate and depth of the feeder's push, and the cents a reed moves per unit of pressure."""
    rates, depths, slopes = [], [], []
    for row in rows:
        level, cents = [], []
        for h, f, t, e, phase in low_reed_envelopes(audio, sr, row, (3, 5, 7)):
            keep = slice(int(1.3*sr), -int(.9*sr), sr//50)
            slow = sosfiltfilt(butter(2, 3, fs=sr, output="sos"), phase)[keep]
            level.append(e[keep]/np.median(e[keep])-1)
            cents.append(1200/np.log(2)*np.gradient(slow)*50/(2*np.pi*h*f))
        level, cents = np.mean(level, 0), np.mean(cents, 0)
        n = 2**14
        spectrum = abs(np.fft.rfft((level-level.mean())*np.hanning(len(level)), n))
        hz = np.fft.rfftfreq(n, 1/50)
        band = (hz > .25) & (hz < 1.5)
        rates.append(hz[band][np.argmax(spectrum[band])])
        depths.append(np.std(level)*np.sqrt(2))
        slopes.append(np.polyfit(level, cents, 1)[0])
    return float(np.median(rates)), float(np.median(depths)), float(np.median(slopes))


def release(audio, sr, rows):
    """Time constant of the fall when the key is let go, over its first 20 dB."""
    found = []
    for row in rows:
        x = audio[int((row["end"]-.6)*sr):int((row["end"]+.05)*sr)]
        width = sr//200
        level = 10*np.log10(np.convolve((x**2).mean(1), np.ones(width)/width, "same")+1e-14)
        level -= np.median(level[:len(level)//2])
        last = len(level)-1-np.argmax(level[::-1] > -4)
        fall = np.flatnonzero(level[last:] < -24)
        if len(fall):
            found.append(fall[0]/sr/(20/8.686))
    return float(np.median(found))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("recording", type=Path)
    a.add_argument("--lowest", type=int, required=True)
    a.add_argument("--keys", type=int, required=True)
    a.add_argument("--resonances", type=int, default=2)
    a.add_argument("--out", type=Path)
    args = a.parse_args()
    audio, sr = sf.read(args.recording, always_2d=True)
    rows = measure(audio, sr, args.lowest, args.keys)
    train = [r for i, r in enumerate(rows) if i % 4 != 3]
    held = [r for i, r in enumerate(rows) if i % 4 == 3]
    p, cost = fit(train, args.resonances)
    for name, sel in ("train", train), ("held out", held):
        print(f"{name}: {rms(sel, p):.2f} dB")
    low, high = (np.array([row[k] for row in rows]) for k in ("cents16", "cents8"))
    onset_s, onset_power, lag = speech(audio, sr, rows)
    rate, depth, slope = bellows(audio, sr, rows)
    ranks = [dict(semitones=-12., detune_cents=float(np.median(low-high)), gain=1.,
                  tuning_scatter_cents=float(np.std(low)), attack_mult=1/2**-onset_power, drawbar=0),
             dict(semitones=0., detune_cents=0., gain=p["gain"][1],
                  tuning_scatter_cents=float(np.std(high)), attack_mult=1., drawbar=2)]
    for rank, count in enumerate((PARTIALS, PARTIALS//2)):
        ranks[rank].update(rolloff=p["rolloff"][rank], even_scale=p["even"], cutoff_hz=p["cutoff"][rank], max_harmonics=count)
    voice = dict(attack_s=onset_s, attack_key_power=onset_power, harmonic_attack_lag=lag, release_s=release(audio, sr, rows),
                 bellows_hz=rate, bellows_depth=depth, pitch_sag_cents=slope, key_tilt=p["key_tilt"],
                 # The engine draws each harmonic's scatter with half this deviation.
                 ripple_db=2*scatter_db(rows, p), highpass_hz=p["highpass"], ranks=ranks)
    hz, q, db = (list(v) for v in zip(*sorted(p["chest"])))
    result = dict(voice=voice, cabinet=dict(chest_hz=hz, chest_q=q, chest_db=db, lowpass_hz=p["lowpass"]))
    text = tomli_w.dumps(result)
    if args.out:
        args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
