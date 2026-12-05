"""Download the Iowa MIS anechoic chromatic runs, cut them into notes and write a manifest.

    uv run python -m soundbench.scripts.models.chamber_fit.fetch [trumpet clarinet flute harmon]

`harmon` fetches VSCO 2 CE's harmon-muted trumpet sustains (CC0) instead,
into references/audio/fit/vsco/harmon/.

Writes references/audio/fit/iowa/<instrument>/<instrument>-<pitch>-<dynamic>.wav
(48 kHz mono float) and notes.json beside them. A run is cut where its level
falls below a threshold chosen so the number of notes matches the run's name;
each note's pitch is then measured and must lie within 50 cents of its name.
"""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from soundbench.scripts.models.chamber_fit.features import note_features

ROOT = Path(__file__).resolve().parents[4]
BASE = "https://theremin.music.uiowa.edu/sound%20files/MIS/"
RUNS = {
    "trumpet": [f"Brass/Bbtrumpet/Trumpet.novib.{d}.{r}.aiff" for d, rs in
                (("pp", "E3B3 C4B4 C5B5 C6Eb6"), ("mf", "E3B3 C4B4 C5B5 C6D6"), ("ff", "E3B3 C4B4 C5B5 C6Eb6"))
                for r in rs.split()],
    "clarinet": [f"Woodwinds/Bbclarinet/BbClar.{d}.{r}.aiff" for d in ("pp", "mf", "ff")
                 for r in "D3B3 C4B4 C5B5 C6B6".split()],
    "flute": [f"Woodwinds/flute/Flute.nonvib.{d}.{r}.aiff" for d, rs in
              (("pp", "B3B4 B4Bb5 C6Bb6"), ("mf", "B3B4 C5B5 C6B6 C7"), ("ff", "B3B4 C5B5 C6B6 C7Db7"))
              for r in rs.split()],
}
COMPASS = {"trumpet": (52, 84), "clarinet": (50, 84), "flute": (60, 96)}
NAMES = {"C": 0, "Db": 1, "D": 2, "Eb": 3, "E": 4, "F": 5, "Gb": 6, "G": 7, "Ab": 8, "A": 9, "Bb": 10, "B": 11}


def midi(name):
    note, octave = re.fullmatch(r"([A-G]b?)(\d)", name).groups()
    return 12*(int(octave)+1) + NAMES[note]


def run_pitches(path):
    span = path.split(".")[-2]
    names = re.findall(r"[A-G]b?\d", span)
    low, high = midi(names[0]), midi(names[-1])
    return list(range(low, high+1))


def segments(x, sr, count):
    """Note boundaries: the threshold (dB under the loud frames) that yields `count` notes."""
    hop = sr//100
    frames = np.sqrt(np.convolve(x**2, np.ones(hop)/hop, "same")[::hop] + 1e-20)
    db = 20*np.log10(frames)
    top = np.percentile(db, 99.5)
    for drop in np.arange(15, 60, 1.0):
        on = db > top - drop
        # Bridge gaps shorter than 60 ms; drop blips shorter than 150 ms.
        edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
        spans = [[a, b] for a, b in zip(edges[::2], edges[1::2])]
        merged = []
        for a, b in spans:
            if merged and a - merged[-1][1] < 6:
                merged[-1][1] = b
            else:
                merged.append([a, b])
        merged = [(a*hop, b*hop) for a, b in merged if b-a >= 15]
        if len(merged) == count:
            return merged, drop
    return None, None


VSCO = "https://raw.githubusercontent.com/sgossner/VSCO-2-CE/master/Brass/Trumpet/harmonM-sus/"
# VSCO names octaves with C3 = MIDI 60; v1 is the soft layer, v3 the loud.
HARMON = {f"Sum_SHTrumpet_harmonM-sus_{n}_{v}_rr1.wav": (p, d) for n, p in
          (("A#2", 58), ("C3", 60), ("D#3", 63), ("G#3", 68), ("A#3", 70), ("D4", 74), ("F4", 77), ("A4", 81))
          for v, d in (("v1", "pp"), ("v3", "ff"))}


def harmon():
    """Single harmon-muted trumpet sustains from VSCO 2 CE (CC0), trimmed to the note."""
    out = ROOT/"references/audio/fit/vsco/harmon"
    out.mkdir(parents=True, exist_ok=True)
    notes = []
    for name, (pitch, dynamic) in HARMON.items():
        local = ROOT/"references/audio/fit/vsco-runs"/name
        local.parent.mkdir(parents=True, exist_ok=True)
        if not local.exists():
            subprocess.run(["curl", "--fail", "-sSL", "-o", str(local), VSCO+name.replace("#", "%23")], check=True)
        x, sr = sf.read(local, always_2d=True)
        x = resample_poly(x.mean(1), 160, 147) if sr == 44100 else x.mean(1)
        feats = note_features(x, 48000, 440*2**((pitch-69)/12))
        if feats is None or abs(feats["cents"]) > 50:
            print(f"{name}: measured {feats and round(feats['cents'])} cents from MIDI {pitch}; skipped", flush=True)
            continue
        wav = out/f"harmon-{pitch}-{dynamic}.wav"
        sf.write(wav, x.astype(np.float32), 48000, subtype="FLOAT")
        notes.append(dict(path=wav.name, instrument="trumpet", pitch=pitch, dynamic=dynamic, source_url=VSCO+name,
                          source_sha256=hashlib.sha256(local.read_bytes()).hexdigest(), **feats))
    (out/"notes.json").write_text(json.dumps(notes, indent=1)+"\n")
    print(f"harmon: {len(notes)} notes -> {out/'notes.json'}", flush=True)


def main(instruments):
    for name in instruments:
        if name == "harmon":
            harmon()
            continue
        out = ROOT/"references/audio/fit/iowa"/name
        out.mkdir(parents=True, exist_ok=True)
        notes, taken = [], set()
        for path in RUNS[name]:
            local = ROOT/"references/audio/fit/iowa-runs"/Path(path).name
            local.parent.mkdir(exist_ok=True)
            if not local.exists():
                subprocess.run(["curl", "--fail", "-sSL", "-o", str(local), BASE+path], check=True)
            digest = hashlib.sha256(local.read_bytes()).hexdigest()
            x, sr = sf.read(local, always_2d=True)
            x = resample_poly(x.mean(1), 160, 147) if sr == 44100 else x.mean(1)
            pitches = run_pitches(path)
            spans, drop = segments(x, 48000, len(pitches))
            if spans is None:
                print(f"{path}: could not cut into {len(pitches)} notes; skipped", flush=True)
                continue
            dynamic = path.split(".")[-3]
            # Widen each cut into the silence around it (up to 0.4 s), so soft attacks and releases survive.
            bounds = [0] + [(b+a2)//2 for (_, b), (a2, _) in zip(spans, spans[1:])] + [len(x)]
            for k, (pitch, (a, b)) in enumerate(zip(pitches, spans)):
                # Adjacent runs share their boundary note; the first run's take stands.
                if not COMPASS[name][0] <= pitch <= COMPASS[name][1] or (pitch, dynamic) in taken:
                    continue
                note = x[max(bounds[k], a-19200):min(bounds[k+1], b+19200)]
                feats = note_features(note, 48000, 440*2**((pitch-69)/12))
                if feats is None or abs(feats["cents"]) > 50:
                    print(f"{path} MIDI {pitch}: measured {feats and round(feats['cents'])} cents; skipped", flush=True)
                    continue
                wav = out/f"{name}-{pitch}-{dynamic}.wav"
                sf.write(wav, note.astype(np.float32), 48000, subtype="FLOAT")
                notes.append(dict(path=wav.name, instrument=name, pitch=pitch, dynamic=dynamic,
                                  source_url=BASE+path, source_sha256=digest, start_s=a/48000,
                                  end_s=b/48000, threshold_db=-drop, **feats))
                taken.add((pitch, dynamic))
            print(f"{path}: {len(pitches)} notes at -{drop:.0f} dB", flush=True)
        (out/"notes.json").write_text(json.dumps(notes, indent=1)+"\n")
        print(f"{name}: {len(notes)} notes -> {out/'notes.json'}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or [*RUNS, "harmon"])
