"""Fit the duct flute's `recorder` preset to a recorded soprano recorder (VCSL, CC0).

    git clone --depth 1 https://github.com/sgossner/VCSL references/audio/fit/vcsl
    uv run python -m soundbench.scripts.models.chamber_fit.recorder_fit \\
        "references/audio/fit/vcsl/Aerophones/Edge-blown Aerophones" --out build/recorder.toml

The jet and bore are fitted to harmonic levels averaged over the sustained and
staccato take of each pitch, rendered on the instrument's own kernel. Each
fingering of a recorder colors its note by some 5 dB either way; the model
follows the compass, not the single fingering, and three pitches held out of
the fit score it. Breath noise is matched between the harmonics in octave
bands, loudness along the compass as a smooth trend, unsteadiness on the
soprano's plain notes, and vibrato on an alto recorder, the only one recorded
with it.
"""
import argparse
from pathlib import Path
import re
import numpy as np
import soundfile as sf
import tomli_w
from numba import njit, prange
from scipy.optimize import differential_evolution, least_squares, minimize
from scipy.signal import butter, hilbert, sosfiltfilt, welch

from soundbench.scripts.models import mallorca_winds as mw
from soundbench.scripts.models.chamber_fit.features import note_features
from soundbench.scripts.paths import preset_path

SR = 48000
COUNT = 8
FLOOR = -58.
HELD = (78, 84, 90)
COMPASS = np.arange(72, 99)
VELOCITY = 90
BANDS = (500, 1000, 2000, 4000, 8000)
SEMITONES = {n: i for i, n in enumerate(("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"))}


def hertz(pitch):
    return 440*2**((np.asarray(pitch, float)-69)/12)


def recorded(folder, name, take):
    """Notes of one recorder; its files are named an octave below the sound."""
    notes = []
    for path in sorted(Path(folder, f"Baroque {name} Recorder", take).glob("*.wav")):
        key, octave = re.search(r"_([A-G]#?)(\d)_", path.name).groups()
        audio, sr = sf.read(path, always_2d=True)
        if sr != SR:
            raise ValueError(f"{path.name}: expected 48 kHz")
        notes.append((SEMITONES[key]+12*(int(octave)+2), audio))
    return notes


def render(config, pitch, seconds=3., vibrato=0):
    controls = [dict(time=0, control=1, value=vibrato)]
    return mw.render([dict(time=.1, off=.1+seconds, pitch=pitch, velocity=VELOCITY)], seconds+1, config,
                     "flabiol", controls)[:, None]


def spectrum(audio, pitch):
    f = note_features(audio.mean(1), SR, hertz(pitch), COUNT)
    return np.array(f["harmonics"]) if f else np.full(COUNT, FLOOR)


@njit(parallel=True)
def _notes(freq, pole, jet_ratio, breath, loud, noise, bore):
    n = len(breath)
    out = np.zeros((len(freq), n))
    for i in prange(len(freq)):
        out[i] = mw._flute(np.full(n, freq[i]), breath, np.full(n, loud), noise,
                           SR, pole, jet_ratio, bore)
    return out


def modeled(params, pitches, config, quick=False):
    """Harmonic levels, sounding frequency and restlessness (cents) of steady notes.

    A jet can settle into two competing notes or slide between them; restlessness
    is the farthest any stretch, soft or loud, blown under or over with turbulence
    in the jet, strays from the note. `quick` hears one plain blow, enough to tune by."""
    pole, jet_ratio, pressure, lowpass, tilt = params
    f = hertz(pitches)
    a, b = config["bore_correction"]
    bore = f/2**((a+b*f)/1200)
    windows = []
    breath = pressure*np.minimum(1, np.arange(28800)/SR/config["attack_s"])
    noise = np.random.default_rng(1).uniform(-1, 1, 28800)
    for velocity, blown, rough in ((VELOCITY, 1, 0), (20, .96, .05), (127, 1.04, .05))[:1 if quick else 3]:
        audio = _notes(bore, pole, jet_ratio, blown*breath, .35+.65*velocity/127, rough*noise, config["delay_scale"])
        windows += [audio[:, -9600:], audio[:, 7200:16800]]
    if not all(np.isfinite(w).all() for w in windows):
        return None
    size = 1 << 16
    beat = np.exp(-2j*np.pi*f[:, None]*np.arange(9600)/SR)
    turns = []
    for w in windows:
        phase = np.unwrap(np.angle((w*beat).reshape(len(f), 24, 400).mean(2)), axis=1)
        turns.append(f[:, None]+(phase[:, 3:]-phase[:, :-3])*SR/1200/2/np.pi)
    turns = 1200*np.log2(np.maximum(np.array(turns), 1)/f[:, None])
    restless = np.abs(turns-np.median(turns[0], 1)[:, None]).max(axis=(0, 2))
    spectra = np.abs(np.fft.rfft(windows[0]*np.hanning(9600), size))
    levels, sounding = [], []
    for s, hz in zip(spectra, f):
        lo, hi = (int(hz*r*size/SR) for r in (.9, 1.1))
        f0 = (lo+s[lo:hi].argmax())*SR/size
        bins = [round(k*f0*size/SR) for k in range(1, COUNT+1) if k*f0 < 10000]
        k = np.arange(1, len(bins)+1)*f0
        h = np.array([s[b-6:b+7].max() for b in bins])/np.sqrt((1+(k/lowpass)**6)*(1+(k/tilt)**2))
        levels.append(20*np.log10(h/np.sqrt((h**2).sum())+1e-9))
        sounding.append(f0 if h[0] > .5 else np.nan)
    return levels, np.array(sounding), restless


def tuned(params, config):
    """The bore's end correction, a straight line in frequency, that puts the compass in tune."""
    config = dict(config)
    for _ in range(2):
        result = modeled(params, COMPASS[::2], config, quick=True)
        if result is None or not np.isfinite(result[1]).all():
            return None
        slope, start = np.polyfit(hertz(COMPASS[::2]), 1200*np.log2(result[1]/hertz(COMPASS[::2])), 1)
        config["bore_correction"] = [config["bore_correction"][0]+float(start),
                                     config["bore_correction"][1]+float(slope)]
    return config


def tone_error(params, target, pitches, weight, config):
    config = tuned(params, config)
    result = config and modeled(params, COMPASS, config)
    if not result or not np.isfinite(result[1]).all():
        return 60.
    total = count = 0.
    for p in pitches:
        level = result[0][p-COMPASS[0]]
        n = min(len(level), len(target[p]))
        total += (weight[:n]*(np.maximum(level[:n], FLOOR)-np.maximum(target[p][:n], FLOOR))**2).sum()
        count += weight[:n].sum()
    # Every semitone must hold still and in tune: a dB for each cent astray past two.
    stray = np.abs(1200*np.log2(result[1]/hertz(COMPASS))).max()
    return float(np.sqrt(total/count))+max(0., stray-2)+.2*max(0., result[2].max()-12)


def speech(audio, pitch):
    """Rise of the tone from 10 to 80 % (s), and the breath in its first 40 ms over that of the held note (dB)."""
    x, hz = audio.mean(1), hertz(pitch)
    tone = sosfiltfilt(butter(2, [hz*.8, hz*1.2], "band", fs=SR, output="sos"), x)
    level = np.sqrt(np.convolve(tone**2, np.ones(240)/240, "same"))
    level /= np.median(level[level > level.max()*.4])
    start, full = np.flatnonzero(level > .1)[0], np.flatnonzero(level > .8)[0]
    f = np.fft.rfftfreq(1 << 15, 1/SR)
    between = (np.abs(f/hz-np.round(f/hz)) > .25) & (f > 1500) & (f < 9000) & (f > 1.3*hz)
    def hiss(at):
        w = x[max(0, at):max(0, at)+1920]
        return (np.abs(np.fft.rfft(w*np.hanning(len(w)), 1 << 15))**2)[between].sum()
    onset = max(hiss(start+k) for k in (-1440, -720, 0))
    return (full-start)/SR, 10*np.log10(onset/np.mean([hiss(start+k) for k in (7200, 9600, 12000)]))


def steady(audio):
    level = np.sqrt(np.convolve((audio**2).mean(1), np.ones(480)/480, "same"))
    on = np.flatnonzero(level > level.max()*.1)
    return audio[on[0]+SR//2:on[-1]-SR//4]


def breath(audio, pitch):
    """Noise between the harmonics in octave bands, dB re the note."""
    f, p = welch(steady(audio), SR, nperseg=16384, axis=0)
    p, h = p.mean(1), f/hertz(pitch)
    between = np.abs(h-np.round(h)) > .25
    # A median of a noise spectrum lies 1.6 dB under its mean.
    return np.array([10*np.log10(np.median(p[(f >= b) & (f < 2*b) & between])*((f >= b) & (f < 2*b)).sum()*1.44)
                     for b in BANDS])-10*np.log10(p[h > .5].sum())


def wavering(audio, pitch, low=.4, high=12.):
    """Pitch (cents) and level (dB) of the fundamental, 100 times a second, drift removed."""
    hz = hertz(pitch)
    tone = hilbert(sosfiltfilt(butter(2, [hz*.85, hz*1.15], "band", fs=SR, output="sos"), steady(audio).mean(1)))
    phase = np.unwrap(np.angle(tone))[SR//4:-SR//4:480]
    level = 20*np.log10(np.abs(tone)+1e-9)[SR//4:-SR//4:480]
    cents = 1200*np.log2(np.maximum(np.diff(phase)*100/2/np.pi, 1)/hz)
    band = butter(2, [low, high], "band", fs=100, output="sos")
    return [sosfiltfilt(band, x)[25:-25] for x in (cents, level[1:])]


def vibrato(audio, pitch):
    """Rate, depth in cents, and the swell of the level that moves with the pitch."""
    cents, level = wavering(audio, pitch, 3.5, 7.5)
    f = np.fft.rfftfreq(1 << 14, .01)
    rate = f[np.abs(np.fft.rfft(cents*np.hanning(len(cents)), 1 << 14)).argmax()]
    return rate, np.sqrt(2)*cents.std(), np.sqrt(2)*cents.std()*(cents@level)/(cents@cents)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", help="VCSL's `Edge-blown Aerophones` folder")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = mw.load_config("flabiol", preset_path("flabiol"))
    config.update(tuning_cents=[0.]*12, pitch_range=[72, 98], bore_correction=[0., 0.], delay_scale=1/3)

    sustained, staccato = (recorded(args.recordings, "Soprano", take) for take in ("Sustain", "Staccato"))
    alto = recorded(args.recordings, "Alto", "SusVib")
    takes = {}
    for pitch, audio in sustained+staccato:
        takes.setdefault(pitch, []).append(spectrum(audio, pitch))
    target = {p: np.mean([t[:min(map(len, ts))] for t in ts], 0) for p, ts in takes.items()}
    training = [p for p in target if p not in HELD]
    mean = np.array([np.mean([target[p][k] for p in training if len(target[p]) > k]) for k in range(COUNT)])
    weight = np.clip((mean-FLOOR)/30, .05, 1)
    fit = differential_evolution(tone_error, [(.05, .94), (.8, 2.2), (.7, 1.3), (2500, 20000), (200, 12000)],
                                 args=(target, training, weight, config), popsize=8, maxiter=25, seed=1, polish=False)
    held = [p for p in HELD if p in target]
    print(f"harmonics, training / held out: {fit.fun:.1f} / {tone_error(fit.x, target, held, weight, config):.1f} dB rms")
    config.update(zip(("loss_pole", "jet_ratio", "pressure", "lowpass_hz", "tilt_hz"), map(float, fit.x)))

    config = tuned(fit.x, config)
    off = 1200*np.log2(modeled(fit.x, COMPASS, config)[1]/hertz(COMPASS))
    print(f"tuning: within {np.abs(off).max():.1f} cents over the compass")

    # Loudness along the compass: a smooth trend through both takes, level with the model's own at its mean.
    points = np.array([(p, spectrum_level(x, p)) for p, x in sustained+staccato])
    knots = np.array([72, 80, 88, 96])
    trend = least_squares(lambda y: np.r_[np.interp(points[:, 0], knots, y)-points[:, 1], .5*np.diff(y, 2)],
                          np.full(4, -30.), loss="soft_l1", f_scale=4).x
    own = np.array([spectrum_level(render(config, int(p), 1.), p) for p in knots])
    curve = trend-own
    curve -= curve[1:3].mean()
    config["register_db"] = [[int(p), round(float(v), 1)] for p, v in zip(knots, curve)]
    print("loudness along the compass:", config["register_db"])

    seen = sorted(target)
    noise = np.array([breath(x, p) for p, x in sustained if p < 94])
    names = ("noise", "breath_noise", "air_low_hz", "air_high_hz")
    trial = [int(p) for p in (74, 82, 88)]
    wanted = np.array([np.median([n for (p, _), n in zip(sustained, noise) if abs(p-t) <= 4], 0) for t in trial])
    def noisy(z):
        config.update(zip(names, (float(np.clip(np.exp(v), lo, hi)) for v, (lo, hi) in
                                  zip(z, ((1e-5, .3), (1e-6, .1), (100, 4000), (4100, 18000))))))
        return np.array([breath(render(config, p, 2.), p) for p in trial])
    fit = minimize(lambda z: ((noisy(z)-wanted)**2).mean(), np.log([.004, .002, 1000, 9000]), method="Nelder-Mead",
                   options=dict(maxfev=90, initial_simplex=np.log([.004, .002, 1000, 9000])+np.vstack([np.zeros(4), np.eye(4)*.8])))
    print(f"breath in octave bands from 500 Hz: {np.sqrt(fit.fun):.1f} dB rms")
    print(np.round(wanted).astype(int).tolist(), np.round(noisy(fit.x)).astype(int).tolist())

    want = np.mean([np.median([speech(x, p) for p, x in take], 0) for take in (sustained, staccato)], 0)
    def spoken(z):
        config.update(speak_s=float(np.clip(z[0], .001, .1)), chiff_noise=float(np.clip(np.exp(z[1]), 1e-4, .1)))
        return np.median([speech(render(config, p, .6), p) for p in seen[::2]], 0)
    fit = minimize(lambda z: (((spoken(z)-want)/(.005, 1))**2).sum(), (.015, np.log(.02)), method="Nelder-Mead",
                   options=dict(maxfev=40, initial_simplex=[(.015, -3.9), (.03, -3.9), (.015, -3.)]))
    got = spoken(fit.x)
    print(f"speech: {want[0]*1e3:.0f} ms and {want[1]:.0f} dB of puff recorded, {got[0]*1e3:.0f} ms and {got[1]:.0f} dB modeled")

    plain = np.median([[w.std() for w in wavering(x, p)] for p, x in sustained], 0)
    config.update(tremor_cents=1., tremor_db=1.)
    unit = np.median([[w.std() for w in wavering(render(config, p, 9.), p)] for p in (76, 84, 91)], 0)
    config.update(tremor_cents=float(plain[0]/unit[0]), tremor_db=float(plain[1]/unit[1]))
    swing = np.median([vibrato(x, p) for p, x in alto], 0)
    config.update(vibrato_hz=float(swing[0]), vibrato_cents=float(swing[1]), vibrato_db=float(max(0, swing[2])))
    print(f"plain notes waver {plain[0]:.1f} cents, {plain[1]:.1f} dB rms; vibrato {swing[0]:.1f} Hz,"
          f" {swing[1]:.1f} cents, {swing[2]:.1f} dB")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    keep = ("delay_scale", "loss_pole", "jet_ratio", "pressure", "lowpass_hz", "tilt_hz", "bore_correction", *names, "register_db", "speak_s", "chiff_noise",
            "tremor_cents", "tremor_db", "vibrato_hz", "vibrato_cents", "vibrato_db")
    args.out.write_text(tomli_w.dumps({k: config[k] for k in keep}))


def spectrum_level(audio, pitch):
    f = note_features(audio.mean(1), SR, hertz(pitch), COUNT)
    return f["rms_db"]


if __name__ == "__main__":
    main()
