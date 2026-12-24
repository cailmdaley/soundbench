#!/usr/bin/env python3
"""Measure the electric piano's keys from a recorded Rhodes.

    git clone https://github.com/sfzinstruments/jlearman.jRhodes3d
    python -m soundbench.scripts.models.electric_piano_fit jlearman.jRhodes3d

For every sampled key it fits one pickup offset, loss and drag, plus one swing
per velocity layer, to the first twelve harmonics at six times through the
decay. The recording's tone control is one smooth curve shared by every note.
Each layer's playback level is free, because the library evens its samples.

It prints the `[keys]` tables, the errors, and the held-out error of each key
predicted from its neighbors. `--write PRESET` replaces the preset's
tables, `db_per_velocity` and `voicing_db`.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import resample_poly
import soundfile as sf

from .keys_common import SR

TIMES = (.08, .3, .7, 1.5, 3., 6.)
HARMONICS = np.arange(1, 13)
FLOOR_DB = 42.
VOICING_HZ = (40, 80, 160, 320, 640, 1280, 2560, 5120, 10240)
# Velocity at which each of the library's layers sounds alone, hardest first.
LAYER_VELOCITY = {1: 121, 2: 103, 3: 84, 4: 60, 5: 25}
PHASE = np.sin(2*np.pi*np.arange(256)/256)
KNOTS = np.log2(VOICING_HZ)


def hertz(pitch):
    return 440*2**((pitch-69)/12)


def window(hz):
    return max(.1, 10/hz)


def harmonic_levels(y, hz, times=TIMES):
    """dB of the first harmonics in a short window at each time; NaN above 11 kHz."""
    n = int(window(hz)*SR); size = 1 << 18; rows = []
    for t in times:
        s = y[int(t*SR):][:n]
        if len(s) < n: break
        spectrum = np.abs(np.fft.rfft(s*np.hanning(n), size))/(n/4)
        row = []
        for h in HARMONICS:
            k = h*hz*size/SR; w = max(3, int(.012*k)+int(2*size/n))
            row.append(20*np.log10(spectrum[max(0, int(k)-w):int(k)+w].max(initial=0)+1e-9) if h*hz < 11000 else np.nan)
        rows.append(row)
    return np.array(rows)


def read_note(path):
    y, sr = sf.read(path)
    if y.ndim > 1: y = y.mean(1)
    if sr != SR: y = resample_poly(y, SR//100, sr//100)
    return y[np.argmax(np.abs(y) > .02*np.abs(y).max()):]


def recordings(root):
    """[(pitch, layer, levels)] from the library's mono samples."""
    notes = []
    for path in sorted(Path(root).glob('jRhodes3d-mono/A_*.flac')):
        match = re.fullmatch(r'A_(\d+)__\w#?\d_(\d)', path.stem)
        if not match: continue
        pitch, layer = map(int, match.groups())
        if pitch <= 86: notes.append((pitch, layer, harmonic_levels(read_note(path), hertz(pitch))))
    return notes


def swing_at(swing, loss, drag, t):
    fade = np.exp(-loss*t)
    return swing*fade/(1+drag*swing/loss*(1-fade))


def pickup_harmonics(swing, offset):
    flux = 1/np.sqrt(1+(offset-np.asarray(swing)[..., None]*PHASE)**2)
    return 20*np.log10(np.abs(np.fft.rfft(flux))[..., 1:len(HARMONICS)+1]/128*HARMONICS+1e-9)


def soft_floor(level, top):
    return 10*np.log10(10**(level/10)+10**((top-FLOOR_DB)/10))


def _residual(levels, model, usable):
    levels, model = levels[:, usable], model[:, usable]
    top = levels.max(1, keepdims=True)
    return soft_floor(model, top)-soft_floor(levels, top)


def fit_key(task):
    pitch, notes, voicing, starts = task
    hz = hertz(pitch); usable = HARMONICS*hz < 11000
    tone = np.interp(np.log2(HARMONICS*hz), KNOTS, voicing)
    times = [np.array(TIMES[:len(v)])+window(hz)/2 for _, v in notes]

    def models(u):
        offset, loss, drag = u[0], np.exp(u[1]), np.exp(u[2])
        return [pickup_harmonics(swing_at(np.exp(u[3+2*i]), loss, drag, t), offset)+u[4+2*i]+tone for i, t in enumerate(times)]

    def errors(u):
        parts = [_residual(v, m, usable).ravel() for (_, v), m in zip(notes, models(u))]
        return 10*np.tanh(np.concatenate(parts)/10)

    # Weak priors settle what a key's quietest layers leave open.
    cost = lambda u: np.r_[errors(u), .5*(u[2]+1), .3*(u[0]-.8)]
    n = len(notes); bounds = (np.r_[0, -4, -5, np.tile([-5, -60], n)], np.r_[4, 2, 2, np.tile([4, 60], n)])
    best = min((least_squares(cost, s, bounds=bounds, x_scale=np.r_[.2, .3, .5, np.tile([.2, 3], n)], max_nfev=60) for s in starts), key=lambda r: r.cost)
    points = []
    for (_, v), m in zip(notes, models(best.x)):
        floor = v[:, usable].max(1, keepdims=True)-FLOOR_DB+6
        keep = (v[:, usable] > floor) & (m[:, usable] > floor)
        row = np.broadcast_to(np.log2(HARMONICS[usable]*hz), keep.shape)
        points += list(zip(row[keep], (v-m)[:, usable][keep]))
    return best.x, float(np.sqrt(np.mean(errors(best.x)**2))), points


def fit(notes, rounds=5, workers=4):
    pitches = sorted({n[0] for n in notes}); voicing = np.zeros(len(KNOTS)); keys = {}
    grouped = {p: [(layer, v) for q, layer, v in notes if q == p] for p in pitches}
    starts = {}
    for p in pitches:
        loud = min(5, max(.3, 2*2**(-(p-62)/12*.7)))
        starts[p] = [np.r_[offset, -1.2, -.7, np.ravel([[np.log(scale*loud*(1, .62, .4, .25, .14)[layer-1]), 0] for layer, _ in grouped[p]])]
                     for offset in (.4, .9, 1.6) for scale in (.7, 1.4)]
    with ProcessPoolExecutor(workers) as pool:
        for step in range(rounds):
            results = list(pool.map(fit_key, [(p, grouped[p], voicing, starts[p]) for p in pitches]))
            points = np.array([x for r in results for x in r[2]])
            basis = np.array([np.interp(points[:, 0], KNOTS, row) for row in np.eye(len(KNOTS))]).T
            weight = 1/(1+(points[:, 1]/4)**2); bend = 4*np.diff(np.eye(len(KNOTS)), 2, axis=0)
            step_db = np.linalg.lstsq(np.r_[basis*weight[:, None], bend], np.r_[points[:, 1]*weight, -bend@voicing], rcond=None)[0]
            voicing = voicing+step_db; voicing -= voicing[VOICING_HZ.index(320)]
            # Later rounds refine the found pickup and also retry the spread of starts once.
            starts = {p: [r[0]]+(starts[p] if step == 0 else []) for p, r in zip(pitches, results)}
    for p, (u, rms, _) in zip(pitches, results):
        keys[p] = dict(offset=u[0], loss=np.exp(u[1]), drag=np.exp(u[2]), rms=rms,
                       swing={layer: float(np.exp(u[3+2*i])) for i, (layer, _) in enumerate(grouped[p])})
    return keys, voicing, grouped


def tables(keys):
    """One dB-per-velocity slope for the instrument and each key's swing at velocity 100."""
    rows = [(p, LAYER_VELOCITY[layer]-100, 20*np.log10(s)) for p, k in keys.items() for layer, s in k['swing'].items() if p <= 71]
    pitches = sorted({r[0] for r in rows}); A = np.zeros((len(rows), len(pitches)+1)); b = np.array([r[2] for r in rows])
    for i, (p, dv, _) in enumerate(rows): A[i, pitches.index(p)] = 1; A[i, -1] = dv
    slope = float(np.linalg.lstsq(A, b, rcond=None)[0][-1])
    swing = {p: float(np.exp(np.mean([np.log(s)-slope*(LAYER_VELOCITY[layer]-100)*np.log(10)/20 for layer, s in k['swing'].items()]))) for p, k in keys.items()}
    return slope, swing


def predicted_error(keys, slope, swing, voicing, grouped, held=None):
    """rms dB of each key's harmonics from the tables; `held` keys use their neighbors only."""
    errors = {}
    for p in keys:
        known = [q for q in keys if q != p or not held]
        at = lambda get: float(np.interp(p, known, [get(q) for q in known]))
        offset, loss, drag = at(lambda q: keys[q]['offset']), at(lambda q: keys[q]['loss']), at(lambda q: keys[q]['drag'])
        base = np.exp(at(lambda q: np.log(swing[q]))); hz = hertz(p); usable = HARMONICS*hz < 11000
        tone = np.interp(np.log2(HARMONICS*hz), KNOTS, voicing); parts = []
        for layer, v in grouped[p]:
            t = np.array(TIMES[:len(v)])+window(hz)/2
            peak = base*10**(slope*(LAYER_VELOCITY[layer]-100)/20)
            m = pickup_harmonics(swing_at(peak, loss, drag, t), offset)+tone
            levels = np.arange(-60, 61, .5)
            fits = [_residual(v, m+g, usable) for g in levels]
            parts.append(min(fits, key=lambda r: np.mean(np.abs(r))).ravel())
        errors[p] = float(np.sqrt(np.mean(np.concatenate(parts)**2)))
    return errors


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('recordings'); ap.add_argument('--write', type=Path)
    args = ap.parse_args()
    notes = recordings(args.recordings)
    if not notes: ap.error('no jRhodes3d mono samples found')
    keys, voicing, grouped = fit(notes); slope, swing = tables(keys)
    own = predicted_error(keys, slope, swing, voicing, grouped); held = predicted_error(keys, slope, swing, voicing, grouped, held=True)
    inner = sorted(keys)[1:-1]
    for p, k in keys.items():
        print(f"{p}: fit {k['rms']:.1f} dB, from tables {own[p]:.1f}, from neighbors {held[p]:.1f}  offset {k['offset']:.2f} swing {swing[p]:.2f} "+' '.join(f'{s:.2f}' for s in k['swing'].values()))
    rms = lambda d, ps: np.sqrt(np.mean([d[p]**2 for p in ps]))
    print(f"rms: fit {rms({p: k['rms'] for p, k in keys.items()}, keys):.2f} dB, tables {rms(own, keys):.2f}, held-out keys {rms(held, inner):.2f}")
    rows = lambda get: '['+', '.join(f'{get(p):.4g}' for p in keys)+']'
    block = '\n'.join(['[keys]', f'pitch = {list(keys)}', f'swing = {rows(swing.get)}', f"offset = {rows(lambda p: keys[p]['offset'])}",
                       f"loss = {rows(lambda p: keys[p]['loss'])}", f"drag = {rows(lambda p: keys[p]['drag'])}"])
    shared = {'db_per_velocity': f'{slope:.4g}', 'voicing_db': [[hz, round(float(db), 2)] for hz, db in zip(VOICING_HZ, voicing)]}
    print(block, *(f'{k} = {v}' for k, v in shared.items()), sep='\n')
    if args.write:
        text = args.write.read_text(); head, rest = text.split('[keys]\n', 1)
        text = head+block+'\n'+('\n['+rest.split('\n[', 1)[1] if '\n[' in rest else '')
        for k, v in shared.items():
            text = re.sub(rf'(?m)^{k} = .*$', f'{k} = {v}', text)
        args.write.write_text(text)


if __name__ == '__main__':
    main()
