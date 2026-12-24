"""Fit the steel-string acoustic guitar to notes of GuitarSet (CC BY 4.0).

    # audio_mono-mic.zip and annotation.zip from https://zenodo.org/records/3371780
    uv run python -m soundbench.scripts.models.string_fit.acoustic \\
        --audio references/audio/fit/guitarset/mic --annotations references/audio/fit/guitarset/ann \\
        --out build/string-fit/acoustic

Six players improvised solos and accompaniments on one guitar in front of one
microphone, and every note is annotated with its string. The notes that sound
alone for half a second are measured. The strings' stiffness and damping are
read from the partials. The guitar's body, the pick and each string's
brightness are then fitted together to the partials' levels. How hard and how
far from the bridge each note was picked is not recorded, so both are found
for each note as part of the fit. Whole pitches and one whole player are held out.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt
from soundbench.scripts.models.string_fit import body, fit
from soundbench.scripts.models.string_fit.partials import SR, measure

HELD_PITCHES, HELD_PLAYER = (47, 52, 57, 61, 66, 71), "03"
ALONE = .5            # seconds a note has to sound alone
KIND = body.Picked(open_midi=[64, 59, 55, 50, 45, 40], space={"position": (.05, .45, False)}, pickups=0, dynamics=1, held=HELD_PITCHES,
                   knots=[80.0, 140.0, 200.0, 320.0, 640.0, 1200.0, 2400.0, 5000.0, 8000.0, 24000.0],
                   slow_share=.2, slow_rate=.65, longest=12, every=2,
                   cents=(.5,)*6)     # the recorded partials waver this much as they decay


def alone(path):
    """(time, seconds alone, pitch, string) of the notes that start after silence and sound alone for a while."""
    played = []
    for part in json.loads(path.read_text())["annotations"]:
        if part["namespace"] == "note_midi":
            string = 5-int(part["annotation_metadata"]["data_source"])
            played += [(n["time"], n["duration"], n["value"], string) for n in part["data"]]
    played.sort()
    out, ringing = [], -1.
    for i, (t, length, pitch, string) in enumerate(played):
        following = played[i+1][0] if i+1 < len(played) else math.inf
        clean = min(following-t, length)
        if ringing < t+.02 and clean >= ALONE:
            out.append((t, clean, pitch, string))
        ringing = max(ringing, t+length)
    return out


def take(paths):
    audio, annotation = paths
    x, sr = sf.read(audio)
    g = math.gcd(sr, SR)
    x = resample_poly(x, SR//g, sr//g)
    high = np.sqrt(np.convolve(sosfilt(butter(2, 800, "high", fs=SR, output="sos"), x)**2, np.ones(144)/144, "same"))
    out = []
    for t, clean, midi, string in alone(annotation):
        a, b = int((t-.05)*SR), int((t+.06)*SR)
        if a < 480:
            continue
        onset = a+int(np.argmax(high[a:b]-high[a-240:b-240]))-120
        y = x[max(0, onset-240):int((t+clean-.03)*SR)]
        if len(y) < .4*SR or np.sqrt(np.mean(y[:SR//3]**2)) < .012:
            continue
        r = measure(y, fit.hertz(midi), seconds=min(len(y)/SR, 4.))
        if len(r["freqs"]) >= 8:
            out.append(dict(r, seconds=len(y)/SR, pitch=round(midi), string=string, force=0, player=audio.name[:2], path=audio.name, time=onset/SR))
    return out


def recorded(audio, annotations):
    pairs = [(p, next(Path(annotations).rglob(p.name.replace("_mic.wav", ".jams")))) for p in sorted(Path(audio).rglob("*_mic.wav"))]
    with ProcessPoolExecutor() as pool:
        return sum(pool.map(take, pairs, chunksize=8), [])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", type=Path, required=True)
    ap.add_argument("--annotations", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    notes = recorded(args.audio, args.annotations)
    kept = lambda r: r["pitch"] not in HELD_PITCHES and r["player"] != HELD_PLAYER
    train = [r for r in notes if kept(r)]
    sets = {"pitches": [r for r in notes if r["pitch"] in HELD_PITCHES], "player": [r for r in notes if r["player"] == HELD_PLAYER]}
    preset, p, report = body.fit_all(train, sets, KIND, args.seeds)
    fit.save(args.out, preset, {k: np.asarray(v).tolist() for k, v in p.items()}, report)


if __name__ == "__main__":
    main()
