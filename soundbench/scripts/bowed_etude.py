"""A diagnostic étude for the bowed strings: every gesture once, on any four-string tuning.

`rows(open_midi)` writes the étude for strings tuned high to low. Run as a
module, it renders the étude for each named instrument preset, through the
model and through MIDI, and prints each render's SHA-256, so a change to the
engine can show which presets still render byte for byte.

    uv run python -m soundbench.scripts.bowed_etude fiddle/default fiddle/modern fiddle/default:ADAE
"""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

SECONDS = 17.


def rows(open_midi):
    """Open tone, détaché, slur, long vibrato, double stop, slide, chop, manual crescendo, grit, crunch."""
    e, a, d, g = open_midi
    out = [dict(time=0., off=3., pitch=g, velocity=70, string=4, vibrato=0)]
    for k, step in enumerate((0, 2, 4, 5)):
        out.append(dict(time=3.2+.35*k, off=3.2+.35*(k+1), pitch=d+step, velocity=85, string=3))
    out += [dict(time=4.8, off=5.2, pitch=a+2, velocity=90, string=2),
            dict(time=5.2, off=5.6, pitch=a+4, velocity=90, string=2, slur=True),
            dict(time=5.8, off=8.3, pitch=a+7, velocity=80, string=2),
            dict(time=8.5, off=10., pitch=d+4, velocity=80, string=3),
            dict(time=8.5, off=10., pitch=a, velocity=70, string=2),
            dict(time=10.2, off=10.9, pitch=a+5, velocity=90, string=2, slide=-1, slide_seconds=.15),
            dict(time=11., off=11.1, pitch=a+3, velocity=90, string=2, chop=True),
            dict(time=11.3, off=13.3, pitch=e+2, velocity=80, string=1, vibrato=0,
                 controls=[(0., 'force', .05), (.5, 'force', .1), (1., 'force', .15), (1.5, 'force', .2)]),
            dict(time=13.5, off=14.3, pitch=d+7, velocity=95, string=3, grit=.9),
            dict(time=14.5, off=15., pitch=g+3, velocity=95, string=4, bow_style='crunch')]
    return out


def midi(open_midi, path):
    """The étude's first phrase as MIDI with the controllers a score sends."""
    import mido
    e, a, d, g = open_midi
    m = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    m.tracks.append(track)
    track.append(mido.MetaMessage('set_tempo', tempo=500000))
    tick = lambda seconds: round(seconds*960)
    events = []
    for t0, t1, pitch, cc in ((0., 1.5, a+2, {1: 0, 68: 0}), (1.5, 2., a+4, {68: 127}),
                              (2., 4.5, a+7, {68: 0, 1: 54, 27: 80}), (4.6, 5.4, d+4, {2: 25, 27: 32})):
        for number, value in cc.items():
            events.append((tick(t0), 0, mido.Message('control_change', control=number, value=value)))
        events.append((tick(t0), 1, mido.Message('note_on', note=pitch, velocity=88)))
        events.append((tick(t1), -1, mido.Message('note_off', note=pitch)))
    last = 0
    for t, _, message in sorted(events, key=lambda x: (x[0], x[1])):
        track.append(message.copy(time=t-last))
        last = t
    m.save(path)


def digest(audio):
    return hashlib.sha256(np.ascontiguousarray(audio, dtype=np.float64).tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('presets', nargs='+', help='instrument/preset[:tuning]')
    ap.add_argument('--out', type=Path, help='directory for the WAV renders')
    args = ap.parse_args()
    import soundfile as sf
    from soundbench import render as api_render
    from soundbench.scripts.models import fiddle
    from soundbench.scripts.paths import preset_path
    for name in args.presets:
        spec, _, tuning = name.partition(':')
        instrument, _, preset = spec.partition('/')
        config = fiddle.load_config(preset_path(instrument, preset or None), tuning or 'standard')
        audio = fiddle.render(rows(config['strings']['open_midi']), SECONDS, config=config)
        line = f'{name} model {digest(audio)}'
        if not tuning:
            path = Path(f'/tmp/bowed-etude-{instrument}.mid') if args.out is None else args.out/f'{instrument}.mid'
            path.parent.mkdir(parents=True, exist_ok=True)
            midi(config['strings']['open_midi'], path)
            played, _ = api_render(instrument, midi=path, preset=preset or None)
            line += f' midi {digest(played)}'
        print(line, flush=True)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            sf.write(args.out/f'{name.replace("/", "-").replace(":", "-")}.wav', audio[0], 48000, subtype='FLOAT')


if __name__ == '__main__':
    sys.exit(main())
