"""Find each pitch's Helmholtz corridor and centre the player's force in it.

For every pitch on its natural string, a sweep of force ratios renders shaped
long notes (straight and with 15-cent vibrato) and checks the bow contact in
three settled windows, with the house rosin grain and bow wobble. A ratio
passes when the median window slips once per period (within 0.1), no window
strays past 0.5 slip from it, and every window is stuck at least 55% of the
time. The deployed ratio is the geometric centre of the longest passing run.
Above a ratio of 15 the bow crushes the string into long sticks with a second
slip; that regime is never deployed. At the deployed ratio the bow flattens
the pitch slightly, as on a real string; the measured offset is stored so the
player can place the finger to correct it. This is the engine's own Schelleng
corridor at position 0.12 and 0.12 m/s, not a measured instrument's boundary.

    uv run python -m soundbench.scripts.bowed_calibrate viola --out soundbench/presets/viola/data/player.json
"""
import argparse
import copy
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from soundbench.scripts.fiddle_check import estimate_pitch
from soundbench.scripts.models import fiddle, fiddle_player as player
from soundbench.scripts.paths import preset_path

WINDOWS = [(.4, .75), (1., 1.35), (1.7, 2.05)]
RATIOS = np.geomspace(1.2, 15., 25)
CRUSHED = 15.


def constant(config, ratio, cents=0.):
    c = copy.deepcopy(config)
    c['player']['table'] = dict(pitches=np.array([0., 200.]), ratios=np.array([ratio, ratio]),
                                cents=np.array([cents, cents]), widths=np.zeros(2))
    return c


def passing(checks):
    deviation = [abs(q['slips']-1) for q in checks]
    return bool(np.median(deviation) <= .1 and max(deviation) <= .5 and all(q['stuck'] > .55 for q in checks))


def sweep(job):
    preset, pitch = job
    config = fiddle.load_config(preset)
    s = fiddle.assign_string(pitch, config)
    results = []
    for ratio in RATIOS:
        c = constant(config, ratio)
        checks = []
        for vibrato in (0, 15):
            _, d = fiddle.render([dict(time=0, off=2.2, pitch=pitch, velocity=90, string=s+1, vibrato=vibrato, phrase_end=False)],
                                 2.3, config=c, feedback=False, diagnostics=True)
            checks += [player.helmholtz(d['stick'][s, round(a*48000):round(b*48000)], d['pitch'][s, round(a*48000):round(b*48000)])
                       for a, b in WINDOWS]
        results.append((passing(checks) and ratio <= CRUSHED, checks))
    ok = np.array([r[0] for r in results])
    best, start = (0, 0), None
    for i, good in enumerate(np.r_[ok, False]):
        if good and start is None:
            start = i
        elif not good and start is not None:
            best = max(best, (i-start, start))
            start = None
    length, first = best
    if length:
        ratio = float(np.sqrt(RATIOS[first]*RATIOS[first+length-1]))
    else:
        # No clean corridor: the ratio whose worst window is closest to it.
        score = [player.helmholtz_score(r[1]) if x <= CRUSHED else -np.inf for x, r in zip(RATIOS, results)]
        ratio = float(RATIOS[int(np.argmax(score))])
    y = fiddle.render([dict(time=0, off=2.2, pitch=pitch, velocity=90, string=s+1, vibrato=0, phrase_end=False)],
                      2.3, config=constant(config, ratio), feedback=False)[0, round(.4*48000):round(2.05*48000), 0]
    target = 440*2**((pitch-69)/12)
    cents = float(1200*np.log2(estimate_pitch(y, target)/target))
    # Beyond about 20 cents the estimate has locked to another partial or
    # regime; the player then doesn't correct.
    cents = cents if abs(cents) <= 20 else 0.
    corridor = [float(RATIOS[first]), float(RATIOS[first+length-1])] if length else None
    print(pitch, s+1, round(ratio, 2), round(cents, 1), corridor, flush=True)
    return dict(pitch=pitch, string=s+1, ratio=ratio, cents=cents, corridor=corridor,
                sweep=[dict(ratio=float(r), ok=bool(k), checks=q) for r, (k, q) in zip(RATIOS, results)])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('instrument')
    ap.add_argument('--preset', help='a preset name or file (default: the instrument default)')
    ap.add_argument('--out', type=Path, required=True, help='the compact player.json')
    ap.add_argument('--evidence', type=Path, help='the full sweep, for inspection')
    ap.add_argument('--processes', type=int, default=8)
    args = ap.parse_args()
    preset = preset_path(args.instrument, args.preset)
    config = fiddle.load_config(preset)
    opens = config['strings']['open_midi']
    pitches = range(min(opens), max(opens)+config['strings']['max_semitones']+1)
    with Pool(args.processes) as pool:
        notes = pool.map(sweep, [(preset, p) for p in pitches])
    pos, spd = float(config['bow']['position']), float(config['bow']['speed'])
    if args.evidence:
        args.evidence.write_text(json.dumps(dict(position=pos, speed=spd, window_seconds=WINDOWS, vibrato_cents=[0, 15],
                                                 ratio_definition='normal_force / (2 * string_impedance * bow_speed)', notes=notes), indent=1)+'\n')
    compact = dict(position=pos, speed=spd, notes=[dict(pitch=n['pitch'], ratio=round(n['ratio'], 3), cents=round(n['cents'], 2),
                                                       corridor=[round(x, 3) for x in n['corridor']] if n['corridor'] else None) for n in notes])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(compact, indent=2)+'\n')


if __name__ == '__main__':
    main()
