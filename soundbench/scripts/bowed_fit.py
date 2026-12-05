"""Fit a bowed-string preset (viola, cello, fiddle) to isolated recorded notes.

The bowed string isn't differentiable through its stick-slip, so each part of
the preset is identified from the measurement that exposes it, against model
renders measured the same way:

- string loss (`decay_t60`) from the partial decay rates of plucked notes;
- the radiation envelope from bowed partials minus the engine's own bridge
  partials (a smooth log-frequency curve, a free level per note);
- the finger's pluck from the spectral slope of plucked attacks;
- vibrato rate and depth from pitch tracks of long bowed notes;
- the bow's attack from envelope rise times;
- rosin noise (`roughness`) from the harmonic-to-noise ratio.

The change in spectral tilt between soft and loud notes of the same pitch is
measured, real against model, and reported.

A notes JSON lists recordings: `path`, `pitch`, `kind` (arco or pizz),
`dynamic` (pp p mp mf f ff), `heldout` (true for validation only). Every
stage fits on the training notes; the report compares real and model on the
held-out ones. The player's force calibration (`bowed_calibrate`) depends on
the string loss, so a full fit runs: `--stage loss`, calibrate, then `--stage rest`.

    uv run python -m soundbench.scripts.bowed_fit viola --notes notes.json --out build/fit/viola --stage loss
"""
from __future__ import annotations
import argparse
import copy
import json
import math
import re
from multiprocessing import Pool
from pathlib import Path
import tomllib

import numpy as np
from scipy.signal import butter, hilbert, periodogram, sosfiltfilt, stft
import soundfile as sf

from soundbench.scripts.models import fiddle
from soundbench.scripts.paths import preset_path

SR = 48000
DYNAMICS = {'pp': .3, 'p': .45, 'mp': .6, 'mf': .7, 'f': .85, 'ff': 1.}


def hz(pitch):
    return 440*2**((pitch-69)/12)


def load(path):
    y, rate = sf.read(path, always_2d=True)
    if rate != SR:
        raise ValueError(f'{path}: expected {SR} Hz')
    return y.mean(axis=1)


def envelope(y, window=.005, hop=.001):
    n, h = round(window*SR), round(hop*SR)
    frames = np.lib.stride_tricks.sliding_window_view(y**2, n)[::h]
    return np.sqrt(frames.mean(axis=1)), h/SR


def onset(y):
    """The first sample whose 5 ms RMS reaches 3% of the note's peak RMS."""
    env, hop = envelope(y)
    return int(np.argmax(env > .03*env.max())*hop*SR)


def harmonic_levels(y, f0, fmax=12000):
    """Partial power in dB, integrated over +/-1.2% (vibrato-wide) bands."""
    f, power = periodogram(y*np.hanning(len(y)), SR, nfft=1 << 18)
    harmonics = np.arange(1, int(fmax/f0)+1)
    levels = [power[abs(f-h*f0) < max(6, .012*h*f0)].sum() for h in harmonics]
    return harmonics*f0, 10*np.log10(np.array(levels)+1e-30)


def hnr(y, f0, band=(1000, 8000)):
    """Harmonic over between-harmonic power (per Hz) in a band, in dB."""
    f, power = periodogram(y*np.hanning(len(y)), SR, nfft=1 << 18)
    phase = f/f0 % 1
    inside = (f > band[0]) & (f < band[1])
    harmonic = inside & ((phase < .1) | (phase > .9))
    between = inside & (phase > .3) & (phase < .7)
    return float(10*np.log10(power[harmonic].mean()/power[between].mean()))


def pitch_track(y, f0, hop=.01, window=.046):
    """Cents from the nominal pitch every `hop`, from the strongest of the first three partials."""
    n, h = round(window*SR), round(hop*SR)
    f, power = periodogram(y, SR, nfft=1 << 16)
    strongest = 1+int(np.argmax([power[abs(f-k*f0) < .03*k*f0].sum() for k in (1, 2, 3)]))
    target = strongest*f0
    times, cents = [], []
    for start in range(0, len(y)-n, h):
        frame = y[start:start+n]*np.hanning(n)
        spectrum = np.abs(np.fft.rfft(frame, 1 << 15))
        freqs = np.fft.rfftfreq(1 << 15, 1/SR)
        mask = abs(freqs-target) < .04*target
        k = np.flatnonzero(mask)[np.argmax(spectrum[mask])]
        a, b, c = np.log(spectrum[k-1:k+2]+1e-30)
        peak = (k+.5*(a-c)/(a-2*b+c))*SR/(1 << 15)
        times.append((start+n/2)/SR)
        cents.append(1200*np.log2(peak/target) if peak > 0 else np.nan)
    return np.array(times), np.array(cents)


def vibrato(times, cents):
    """Rate (Hz), depth (cents, peak), delay and ramp (s) of a pitch track's vibrato."""
    rate = 1/(times[1]-times[0])
    bad = np.isnan(cents)
    cents = np.interp(times, times[~bad], cents[~bad])
    band = sosfiltfilt(butter(2, (3, 9), 'bandpass', fs=rate, output='sos'), cents-np.median(cents))
    strength = np.abs(hilbert(band))
    settled = np.median(strength[len(strength)//2:])
    f, power = periodogram(band[len(band)//3:], rate, nfft=4096)
    smooth = np.convolve(strength, np.ones(9)/9, mode='same')
    if settled < 2:
        return dict(rate=float('nan'), depth=float(settled), delay=float('nan'), ramp=float('nan'))
    t10 = times[np.argmax(smooth > .1*settled)]
    t90 = times[np.argmax(smooth > .9*settled)]
    return dict(rate=float(f[np.argmax(power*((f > 3) & (f < 9)))]), depth=float(settled),
                delay=float(t10), ramp=float(max(.01, t90-t10)))


def attack_time(y):
    """10-90% rise of the 5 ms RMS against its level 0.3-0.6 s in."""
    env, hop = envelope(y)
    steady = np.median(env[round(.3/hop):round(.6/hop)])
    return float((np.argmax(env > .9*steady)-np.argmax(env > .1*steady))*hop)


def decays(y, f0, fmax=8000):
    """(frequency, T60) of each partial of a plucked note that falls at least 15 dB cleanly."""
    f, t, z = stft(y, SR, nperseg=4096, noverlap=4096-480)
    power = np.abs(z)**2
    tracks = [10*np.log10(power[abs(f-h*f0) < max(8, .015*h*f0)].sum(axis=0)+1e-30) for h in range(1, int(fmax/f0)+1)]
    strongest = max(level.max() for level in tracks)
    out = []
    for h, level in enumerate(tracks, 1):
        top = int(np.argmax(level))
        if level[top] < strongest-50:
            continue
        start = top+round(.03*SR/480)
        floor = np.median(np.sort(level)[:len(level)//10])
        stop = start+np.argmax(level[start:] < max(level[top]-40, floor+10)) if np.any(level[start:] < max(level[top]-40, floor+10)) else len(level)
        stop = min(stop, start+round(1.5*SR/480))
        if stop-start < 10 or level[start]-level[stop-1] < 15:
            continue
        slope = np.polyfit(t[start:stop], level[start:stop], 1)[0]
        if slope < 0:
            out.append((h*f0, -60/slope))
    return out


def tilt(frequency, levels, fmax=6000):
    """Spectral slope of the partials up to `fmax`, dB per octave, from the strongest down 50 dB."""
    ok = (frequency < fmax) & (levels > levels.max()-50)
    return float(np.polyfit(np.log2(frequency[ok]), levels[ok], 1)[0])


def measure(y, pitch, kind):
    """Everything the fit compares, for one note (onset-aligned)."""
    y = y[onset(y):]
    f0 = hz(pitch)
    if kind == 'pizz':
        frequency, levels = harmonic_levels(y[:round(.06*SR)], f0)
        return dict(decays=decays(y, f0), frequency=frequency, attack_levels=levels)
    # The held part: from 0.25 s until the level falls under half its early value.
    env, hop = envelope(y)
    early = np.median(env[round(.25/hop):round(.5/hop)])
    end = (len(env)-np.argmax(env[::-1] > .5*early))*hop
    steady = y[round(.25*SR):max(round(.55*SR), round((end-.1)*SR))]
    frequency, levels = harmonic_levels(steady, f0)
    times, cents = pitch_track(y[:round(end*SR)], f0)
    return dict(frequency=frequency, levels=levels, hnr=hnr(steady, f0), attack=attack_time(y),
                vibrato=vibrato(times, cents) if times[-1] > 1.2 else None, pitch=(times, cents))


# Model renders, measured the same way.

def model_row(note, config):
    seconds = note['seconds']
    row = dict(time=0, off=seconds, pitch=note['pitch'], velocity=90, dynamics=DYNAMICS[note['dynamic']])
    if note['kind'] == 'pizz':
        # The finger stays down for as long as the recording rings.
        row = dict(row, pizz=True)
    return row, seconds+config['engine']['tail_seconds']


def render_note(job):
    note, config, flat = job
    row, seconds = model_row(note, config)
    if flat:
        config = copy.deepcopy(config)
        config['body']['envelope_db'] = [0.]*len(config['body']['envelope_hz'])
        config['body']['tilt_db_per_octave'] = 0.
        config['body']['ripple_modes'] = 0
    y = fiddle.render([row], seconds, config=config, channels=1)[0]
    return y


def render_all(notes, config, flat=False, processes=8):
    with Pool(processes) as pool:
        return pool.map(render_note, [(n, config, flat) for n in notes])


# Stage fits.

def fit_loss(train, config, real):
    """decay_t60 at the preset's knots: a robust line through log T60 against log frequency, per knot interval."""
    points = np.array([p for n in train for p in real[n['key']]['decays']])
    knots = np.array(config['strings']['decay_hz'], float)
    x, y = np.log(points[:, 0]), np.log(points[:, 1])
    basis = np.zeros((len(x), len(knots)))
    k = np.log(knots)
    i = np.clip(np.searchsorted(k, x)-1, 0, len(k)-2)
    t = np.clip((x-k[i])/(k[i+1]-k[i]), 0, 1)
    basis[np.arange(len(x)), i] = 1-t
    basis[np.arange(len(x)), i+1] = t
    curvature = np.zeros((len(k)-2, len(k)))
    for j in range(len(k)-2):
        curvature[j, j:j+3] = [1, -2, 1]
    # Above the highest well-supported pizzicato partial, viscoelastic and air
    # damping roll T60 off roughly as 1/f rather than holding flat to Nyquist.
    hf_rows, hf_rhs = [], []
    for j in range(1, len(k)):
        near = int(np.sum(np.abs(x - k[j]) < .7))
        if near < 6 and knots[j] > 2500:
            row = np.zeros(len(k))
            row[j - 1], row[j] = -1., 1.
            hf_rows.append(3. * row)
            hf_rhs.append(-3. * 1.15 * (k[j] - k[j - 1]))
    hf_a = np.vstack(hf_rows) if hf_rows else np.zeros((0, len(k)))
    hf_b = np.array(hf_rhs) if hf_rhs else np.zeros(0)
    weights = np.ones(len(x))
    for _ in range(6):
        a = np.vstack([basis*np.sqrt(weights)[:, None], 1.5*curvature, hf_a])
        b = np.concatenate([y*np.sqrt(weights), np.zeros(len(k)-2), hf_b])
        solution = np.linalg.lstsq(a, b, rcond=None)[0]
        residual = y-basis@solution
        scale = 1.4826*np.median(abs(residual))
        weights = np.minimum(1, 1.5*scale/np.maximum(abs(residual), 1e-9))
    # Higher partials never ring longer than lower ones: beyond the data the curve holds or falls.
    return np.minimum.accumulate(np.clip(np.exp(solution), .03, 12))


def decay_error(notes, real, model):
    """Median |log T60 ratio| per note, model against real, matched by partial frequency."""
    out = {}
    for n in notes:
        r, m = dict((round(f), t) for f, t in real[n['key']]['decays']), dict((round(f), t) for f, t in model[n['key']]['decays'])
        common = sorted(set(r) & set(m))
        out[n['key']] = float(np.median([abs(math.log(m[f]/r[f])) for f in common])) if common else float('nan')
    return out


KNOTS_PER_OCTAVE = 6


def basis(frequency, knots):
    x, k = np.log(frequency), np.log(knots)
    i = np.clip(np.searchsorted(k, x)-1, 0, len(k)-2)
    t = np.clip((x-k[i])/(k[i+1]-k[i]), 0, 1)
    b = np.zeros((len(frequency), len(k)))
    b[np.arange(len(frequency)), i] = 1-t
    b[np.arange(len(frequency)), i+1] = t
    return b


def usable(reference, model, frequency, low):
    return (reference > reference.max()-42) & (model > model.max()-42) & (frequency >= low)


def fit_envelope(pairs, knots, smoothing=6.):
    """Robust smooth envelope plus one level per note; gauge: 1 kHz = 0 dB."""
    rows, target, owner = [], [], []
    for j, (frequency, reference, model) in enumerate(pairs):
        ok = usable(reference, model, frequency, knots[0])
        rows.append(basis(frequency[ok], knots))
        target.extend(reference[ok]-model[ok])
        owner.extend([j]*int(ok.sum()))
    b, target, owner = np.vstack(rows), np.array(target), np.array(owner)
    k = len(knots)
    levels = np.zeros((len(target), len(pairs)))
    levels[np.arange(len(target)), owner] = 1
    x = np.hstack([b, levels])
    curvature = np.zeros((k-2, k+len(pairs)))
    for i in range(k-2):
        curvature[i, i:i+3] = [1, -2, 1]
    gauge = np.zeros((1, k+len(pairs)))
    gauge[0, :k] = basis(np.array([1000.]), knots)[0]
    weights = np.ones(len(target))
    for _ in range(5):
        a = np.vstack([x*np.sqrt(weights)[:, None], smoothing*curvature, 100*gauge])
        y = np.concatenate([target*np.sqrt(weights), np.zeros(k-2), [0]])
        solution = np.linalg.lstsq(a, y, rcond=None)[0]
        residual = target-x@solution
        scale = 1.4826*np.median(abs(residual))
        weights = np.minimum(1, 1.5*scale/np.maximum(abs(residual), 1e-9))
    env = solution[:k].copy()
    # Above the bridge hill (>5 kHz), sparse high partials near the recording
    # noise floor cannot turn a wooden body's radiation back upward.
    for i in range(1, k):
        if knots[i] > 5000:
            env[i] = min(env[i], env[i-1])
    return env


def envelope_error(frequency, reference, model, low):
    """RMS dB difference of partial levels with the note's level removed."""
    ok = usable(reference, model, frequency, low)
    error = reference[ok]-model[ok]
    error -= np.median(error)
    return float(np.sqrt(np.mean(error**2)))


def write_preset(base, path, changes):
    """The base preset's text with `changes` ({section: {key: value}}) written in."""
    text = Path(base).read_text()
    for section, values in changes.items():
        for key, value in values.items():
            literal = json.dumps(value) if not isinstance(value, float) else f'{value:.5g}'
            if isinstance(value, list):
                literal = '['+', '.join(f'{v:.5g}' if isinstance(v, float) else json.dumps(v) for v in value)+']'
            block = re.search(rf'(?ms)^\[{section}\]\n.*?(?=^\[|\Z)', text)
            if block is None:
                text = text.rstrip('\n')+f'\n\n[{section}]\n{key} = {literal}\n'
                continue
            body = block.group(0)
            pattern = rf'(?m)^{key} = .*$'
            body = re.sub(pattern, f'{key} = {literal}', body) if re.search(pattern, body) else body.rstrip('\n')+f'\n{key} = {literal}\n\n'
            text = text[:block.start()]+body+text[block.end():]
    tomllib.loads(text)
    Path(path).write_text(text)


def load_notes(path):
    notes = json.loads(Path(path).read_text())
    base = Path(path).parent
    for n in notes:
        n['key'] = Path(n['path']).stem
        n['audio'] = load(base/n['path'])
        y = n['audio'][onset(n['audio']):]
        if n['kind'] == 'arco' and len(y) > round(.6*SR):
            env, hop = envelope(y)
            early = np.median(env[round(.25/hop):round(.5/hop)])
            end = (len(env)-np.argmax(env[::-1] > .3*early))*hop if early > 0 else len(y)/SR
            n['seconds'] = round(float(np.clip(end, .4, 4.)), 2)
        else:
            n['seconds'] = round(min(len(y)/SR, 4.), 2)
    return notes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('instrument')
    ap.add_argument('--notes', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--preset', help='the preset fits start from (default: the instrument default)')
    ap.add_argument('--stage', choices=('loss', 'rest'), required=True)
    ap.add_argument('--processes', type=int, default=8)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == 'rest':
        write_preset(args.out/'preset.toml', args.out/'preset.toml', {'player': {'calibration': args.instrument}})
    from soundbench.scripts import bowed_report
    start = preset_path(args.instrument, args.preset)
    strings = fiddle.load_config(start)['strings']
    compass = range(min(strings['open_midi']), max(strings['open_midi'])+strings['max_semitones']+1)
    notes = [n for n in load_notes(args.notes) if n['pitch'] in compass]
    real = {n['key']: measure(n['audio'], n['pitch'], n['kind']) for n in notes}
    train = [n for n in notes if not n['heldout']]
    held = [n for n in notes if n['heldout']]
    pizz = [n for n in notes if n['kind'] == 'pizz' and n['dynamic'] in ('f', 'mf', 'ff')]
    metrics_path = args.out/'metrics.json'
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() and args.stage == 'rest' else {}
    work = args.out/'preset.toml'
    if args.stage == 'loss':
        config = fiddle.load_config(start)
        before = dict(zip([n['key'] for n in pizz], render_all(pizz, config, processes=args.processes)))
        t60 = fit_loss([n for n in pizz if not n['heldout']], config, real)
        write_preset(start, work, {'strings': {'decay_t60': [float(x) for x in t60]}})
        # One correction for what the waveguide's coupling and loop filter do to the design.
        config = fiddle.load_config(work)
        model = {n['key']: measure(y, n['pitch'], 'pizz') for n, y in zip(pizz, render_all(pizz, config, processes=args.processes))}
        ratios = [math.log(r/m) for n in pizz if not n['heldout']
                  for f, r in real[n['key']]['decays'] for g, m in model[n['key']]['decays'] if abs(f-g) < 1]
        knots = np.array(config['strings']['decay_hz'])
        correction = []
        for j, k in enumerate(knots):
            near = [math.log(r/m) for n in pizz if not n['heldout'] for f, r in real[n['key']]['decays']
                    for g, m in model[n['key']]['decays'] if abs(f-g) < 1 and abs(math.log(f/k)) < .7]
            if len(near) > 5:
                correction.append(math.exp(np.median(near)))
            elif k > 3500:
                correction.append(1.)
            else:
                correction.append(math.exp(np.median(ratios)))
        t60 = np.minimum.accumulate(np.clip(t60*np.array(correction), .03, 12))
        write_preset(start, work, {'strings': {'decay_t60': [float(x) for x in t60]}})
        config = fiddle.load_config(work)
        after = {n['key']: measure(y, n['pitch'], 'pizz') for n, y in zip(pizz, render_all(pizz, config, processes=args.processes))}
        first = {k: measure(y, n['pitch'], 'pizz') for n, (k, y) in zip(pizz, before.items())}
        metrics['loss'] = dict(decay_hz=[float(k) for k in knots], decay_t60=[float(x) for x in t60],
                               heldout_before=decay_error([n for n in pizz if n['heldout']], real, first),
                               heldout_after=decay_error([n for n in pizz if n['heldout']], real, after),
                               train_after=decay_error([n for n in pizz if not n['heldout']], real, after))
        metrics_path.write_text(json.dumps(metrics, indent=1)+'\n')
        print(json.dumps(metrics['loss'], indent=1))
        return
    # The rest starts from the loss-fitted preset with its calibrated player.
    config = fiddle.load_config(work)
    arco = [n for n in notes if n['kind'] == 'arco']
    loud = [n for n in arco if n['dynamic'] in ('f', 'ff')]
    before = {n['key']: y for n, y in zip(loud, render_all(loud, fiddle.load_config(start), processes=args.processes))}
    flat = {n['key']: y for n, y in zip(loud, render_all(loud, config, flat=True, processes=args.processes))}
    flat_levels = {k: measure(y, n['pitch'], 'arco') for n, (k, y) in zip(loud, flat.items())}
    low = .9*hz(min(config['strings']['open_midi']))
    knots = np.geomspace(max(60, low), 12000, round(math.log2(12000/max(60, low))*KNOTS_PER_OCTAVE)+1)
    pairs = lambda group: [(real[n['key']]['frequency'], real[n['key']]['levels'], flat_levels[n['key']]['levels']) for n in group]
    trained = fit_envelope(pairs([n for n in loud if not n['heldout']]), knots)
    changes = {'body': {'envelope_hz': [float(round(k)) for k in knots], 'envelope_db': [round(float(v), 2) for v in trained],
                        'tilt_db_per_octave': 0.}}
    # Vibrato rate and depth: medians over the training notes that show them. The orchestral
    # recordings vibrate from the first instant, so delay and ramp stay the preset's playing habit.
    shown = [real[n['key']]['vibrato'] for n in arco if not n['heldout'] and real[n['key']]['vibrato'] and not math.isnan(real[n['key']]['vibrato']['rate'])]
    if shown:
        changes['player'] = dict(vibrato_rate=float(np.clip(np.median([v['rate'] for v in shown]), 4, 8)),
                                 vibrato_cents=float(np.clip(np.median([v['depth'] for v in shown]), 0, 35)))
    write_preset(work, work, changes)
    config = fiddle.load_config(work)
    # Attack, rosin noise and the pluck are single knobs: choose each on a grid.
    def scan(name, values, group, setter, score):
        results = []
        for value in values:
            c = copy.deepcopy(config)
            setter(c, value)
            ys = render_all(group, c, processes=args.processes)
            results.append(float(np.median([score(n, y) for n, y in zip(group, ys)])))
        best = values[int(np.argmin(results))]
        metrics.setdefault('scans', {})[name] = dict(values=list(values), scores=results, chosen=best)
        return best
    train_loud = [n for n in loud if not n['heldout']]
    attack = scan('attack_seconds', (.035, .05, .07, .1), train_loud, lambda c, v: c['bow'].__setitem__('attack_seconds', v),
                  lambda n, y: abs(math.log(max(attack_time(y[onset(y):]), 1e-3)/max(real[n['key']]['attack'], 1e-3))))
    roughness = scan('roughness', (.005, .01, .02, .04, .08), train_loud, lambda c, v: c['bow'].__setitem__('roughness', v),
                     lambda n, y: abs(measure(y, n['pitch'], 'arco')['hnr']-real[n['key']]['hnr']))
    train_pizz = [n for n in pizz if not n['heldout']]
    def pluck_score(n, y):
        m = measure(y, n['pitch'], 'pizz')
        r = real[n['key']]
        ok = (r['attack_levels'] > r['attack_levels'].max()-50) & (r['frequency'] < 6000)
        return abs(tilt(m['frequency'][ok], m['attack_levels'][ok])-tilt(r['frequency'][ok], r['attack_levels'][ok]))
    pluck = scan('pluck_seconds', (.001, .002, .004, .007, .012), train_pizz, lambda c, v: c['player'].__setitem__('pluck_seconds', v), pluck_score)
    # Soft against loud at the same pitch: the change in spectral tilt, real and
    # model at the preset's dynamics_position. Measured, not fitted: across the
    # Philharmonia notes the real shift is within the model's seed-to-seed scatter.
    soft = {(n['pitch'], n['heldout']): n for n in arco if n['dynamic'] in ('pp', 'p')}
    pairs_dyn = [(soft[(n['pitch'], n['heldout'])], n) for n in loud if (n['pitch'], n['heldout']) in soft and not n['heldout']]
    if pairs_dyn:
        shift = lambda a, b: tilt(b['frequency'], b['levels'])-tilt(a['frequency'], a['levels'])
        ys = render_all([p for pair in pairs_dyn for p in pair], config, processes=args.processes)
        model_shifts = [shift(measure(ya, a['pitch'], 'arco'), measure(yb, b['pitch'], 'arco')) for (a, b), ya, yb in zip(pairs_dyn, ys[::2], ys[1::2])]
        real_shifts = [shift(real[a['key']], real[b['key']]) for a, b in pairs_dyn]
        metrics['dynamics'] = dict(position=config['player']['dynamics_position'], real_tilt_shift_db_per_octave=float(np.median(real_shifts)),
                                   model_tilt_shift_db_per_octave=float(np.median(model_shifts)), model_iqr=np.percentile(model_shifts, [25, 75]).tolist())
    write_preset(work, work, {'bow': {'attack_seconds': attack, 'roughness': roughness},
                              'player': {'pluck_seconds': pluck}})
    config = fiddle.load_config(work)
    after = {n['key']: y for n, y in zip(arco+pizz, render_all(arco+pizz, config, processes=args.processes))}
    # The body's seeded fine-structure modes are character, not fitted: their cost on held-out notes.
    smooth = copy.deepcopy(config)
    smooth['body']['ripple_modes'] = 0
    held_loud = [n for n in loud if n['heldout']]
    smooth_levels = {n['key']: measure(y, n['pitch'], 'arco')['levels'] for n, y in zip(held_loud, render_all(held_loud, smooth, processes=args.processes))}
    model = {n['key']: measure(after[n['key']], n['pitch'], n['kind']) for n in arco+pizz}
    first = {n['key']: measure(before[n['key']], n['pitch'], 'arco') for n in loud}
    metrics['envelope'] = dict(knots_hz=knots.tolist(), trained_db=trained.tolist(),
        heldout=dict(before={n['key']: envelope_error(real[n['key']]['frequency'], real[n['key']]['levels'], first[n['key']]['levels'], knots[0]) for n in loud if n['heldout']},
                     flat_body={n['key']: envelope_error(real[n['key']]['frequency'], real[n['key']]['levels'], flat_levels[n['key']]['levels'], knots[0]) for n in loud if n['heldout']},
                     no_ripple={n['key']: envelope_error(real[n['key']]['frequency'], real[n['key']]['levels'], smooth_levels[n['key']], knots[0]) for n in held_loud},
                     after={n['key']: envelope_error(real[n['key']]['frequency'], real[n['key']]['levels'], model[n['key']]['levels'], knots[0]) for n in loud if n['heldout']}))
    metrics['notes'] = {n['key']: dict(pitch=n['pitch'], kind=n['kind'], dynamic=n['dynamic'], heldout=n['heldout'],
                                       real=bowed_report.summary(real[n['key']]), model=bowed_report.summary(model[n['key']]))
                        for n in arco+pizz}
    metrics['preset'] = dict(instrument=args.instrument, vibrato_delay=config['player']['vibrato_delay'],
                             vibrato_ramp=config['player']['vibrato_ramp'], friction=config['bow'].get('friction', 'gaussian'),
                             bite_seconds=config['bow'].get('bite_seconds'), ripple_gain=config['body']['ripple_gain'])
    metrics_path.write_text(json.dumps(metrics, indent=1)+'\n')
    bowed_report.write(args.out, args.instrument, notes, real, model, after, metrics)
    print(json.dumps({k: v for k, v in metrics.items() if k not in ('notes',)}, indent=1, default=float)[:6000])


if __name__ == '__main__':
    main()
